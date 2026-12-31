"""AI player adapter, checks, deterministic call seeding, and JSONL logging."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import difflib
import hashlib
import json
from pathlib import Path
import re
import statistics
from typing import Any

from engine.models import Event, PlayerView, Role
from memory.manager import MemoryContext, MemoryManager

from .client import ChatClient, ChatResponse, DEFAULT_TEMPERATURE
from .personalities import Personality
from .prompts import (
    AI_FALLBACK_SPEECH_LINES,
    DEFAULT_RECENT_CHAT_LIMIT,
    PASS_TURN_TEXT,
    build_night_prompt,
    build_speech_prompt,
    build_vote_prompt,
    compute_legal_targets,
)

REPEAT_SIMILARITY_THRESHOLD = 0.85
MAX_SPEECH_ATTEMPTS = 3
SPEECH_RETRY_TEMP_STEP = 0.25
MAX_SPEECH_RETRY_TEMP = 1.15
_IGNORED_SPEECH_TEXTS: frozenset[str] = frozenset(
    (PASS_TURN_TEXT, *AI_FALLBACK_SPEECH_LINES)
)
_THINK_TAG_RE = re.compile(r"</?think\b[^>]*>", re.IGNORECASE)
_NORMALIZE_RE = re.compile(r"[^a-z0-9]+")


def derive_call_seed(
    game_seed: int,
    player_id: str,
    day: int,
    phase: str,
    action: str,
    attempt: int,
) -> int:
    """Derive a deterministic 31-bit seed from game seed, player, turn, and attempt."""
    material = f"{game_seed}:{player_id}:{day}:{phase}:{action}:{attempt}".encode(
        "utf-8"
    )
    digest = hashlib.sha256(material).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def _normalize_text(text: str) -> str:
    return _NORMALIZE_RE.sub(" ", text.lower()).strip()


def choose_fallback_speech(
    prior_speeches: list[str] | tuple[str, ...], call_seed: int
) -> str:
    """Pick a deterministic, natural fallback line not already used in recent chat."""
    used = {text.strip() for text in prior_speeches}
    start = call_seed % len(AI_FALLBACK_SPEECH_LINES)
    for offset in range(len(AI_FALLBACK_SPEECH_LINES)):
        candidate = AI_FALLBACK_SPEECH_LINES[(start + offset) % len(AI_FALLBACK_SPEECH_LINES)]
        if candidate not in used:
            return candidate
    return AI_FALLBACK_SPEECH_LINES[start]


def is_repeating_speech(
    candidate: str,
    prior_speeches: list[str] | tuple[str, ...],
    threshold: float = REPEAT_SIMILARITY_THRESHOLD,
) -> bool:
    """Return True if `candidate` matches or closely repeats any prior speech."""
    norm_candidate = _normalize_text(candidate)
    if not norm_candidate or candidate.strip() in _IGNORED_SPEECH_TEXTS:
        return False
    for prior in prior_speeches:
        if prior.strip() in _IGNORED_SPEECH_TEXTS:
            continue
        norm_prior = _normalize_text(prior)
        if not norm_prior:
            continue
        if norm_candidate == norm_prior:
            return True
        if difflib.SequenceMatcher(None, norm_candidate, norm_prior).ratio() >= threshold:
            return True
    return False


def has_third_person_self_reference(text: str, player_id: str) -> bool:
    """Return True if `text` refers to `player_id` outside allowed first-person intros.

    Allowed examples: "I am P3", "I'm P3", "my name is P3", "this is P3".
    """
    escaped = re.escape(player_id)
    allowed_intro = re.compile(
        rf"\b(?:i\s+am|i['’]m|my\s+name\s+is|this\s+is)\s+(?:player\s+)?{escaped}\b",
        re.IGNORECASE,
    )
    masked = allowed_intro.sub(" ", text)
    return bool(re.search(rf"\b{escaped}\b", masked, re.IGNORECASE))


_IDENTITY_CLAIM_RE = re.compile(
    r"\b(?:i\s+am|i['’]m|my\s+name\s+is|this\s+is|speaking\s+as)(?:\s+playing\s+as)?\s+(?:player\s+)?(P\d+)\b",
    re.IGNORECASE,
)


def claims_other_player_identity(text: str, player_id: str) -> str | None:
    """Return the impersonated player ID if `text` claims to be someone other than `player_id`."""
    own = player_id.upper()
    for match in _IDENTITY_CLAIM_RE.finditer(text):
        claimed = match.group(1).upper()
        if claimed != own:
            return claimed
    return None


def is_cut_off(response: ChatResponse, num_predict: int) -> bool:
    if response.done_reason == "length":
        return True
    if (
        response.eval_count is not None
        and response.eval_count >= num_predict
        and response.done_reason != "stop"
    ):
        return True
    return False


def has_thinking_text(response: ChatResponse) -> bool:
    return bool(response.thinking.strip()) or bool(_THINK_TAG_RE.search(response.content))


def event_involves_target(event: Event, target: str) -> bool:
    """Check whether `event` involves `target` as actor, target, or named player."""
    if event.actor == target or event.target == target:
        return True
    if event.text and re.search(rf"\b{re.escape(target)}\b", event.text, re.IGNORECASE):
        return True
    return False


@dataclass(frozen=True)
class ParsedVote:
    json_valid: bool
    target: str
    reason: str
    evidence: int | None
    target_legal: bool
    evidence_valid: bool
    error_reasons: tuple[str, ...]


def validate_vote_reply(
    content: str,
    legal_targets: tuple[str, ...],
    event_map: dict[int, Event],
) -> ParsedVote:
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return ParsedVote(False, "", "", None, False, False, ("invalid JSON",))

    if not isinstance(parsed, dict):
        return ParsedVote(False, "", "", None, False, False, ("JSON must be an object",))

    target = parsed.get("target")
    reason = parsed.get("reason")
    evidence = parsed.get("evidence")
    errors: list[str] = []

    if not isinstance(target, str) or not target.strip():
        errors.append("missing or blank target")
        target_str = ""
    else:
        target_str = target.strip()

    if not isinstance(reason, str) or not reason.strip():
        errors.append("missing or blank reason")
        reason_str = ""
    else:
        reason_str = reason.strip()

    evidence_val: int | None = None
    evidence_type_ok = True
    if evidence is None:
        evidence_val = None
    elif isinstance(evidence, int) and not isinstance(evidence, bool):
        evidence_val = evidence
    else:
        evidence_type_ok = False
        errors.append("evidence must be an integer event number or null")

    if errors:
        return ParsedVote(
            json_valid=False,
            target=target_str,
            reason=reason_str,
            evidence=evidence_val,
            target_legal=False,
            evidence_valid=False,
            error_reasons=tuple(errors),
        )

    target_legal = target_str in legal_targets
    if not target_legal:
        errors.append(f"illegal target {target_str!r}")

    evidence_valid = True
    if evidence_val is not None:
        event = event_map.get(evidence_val)
        if event is None:
            evidence_valid = False
            errors.append(f"event {evidence_val} does not exist")
        elif target_legal and not event_involves_target(event, target_str):
            evidence_valid = False
            errors.append(f"event {evidence_val} does not involve {target_str}")

    return ParsedVote(
        json_valid=evidence_type_ok,
        target=target_str,
        reason=reason_str,
        evidence=evidence_val,
        target_legal=target_legal,
        evidence_valid=evidence_valid,
        error_reasons=tuple(errors),
    )


@dataclass(frozen=True)
class ParsedNightAction:
    json_valid: bool
    target: str
    reason: str
    target_legal: bool
    error_reasons: tuple[str, ...]


def validate_night_reply(
    content: str, legal_targets: tuple[str, ...]
) -> ParsedNightAction:
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return ParsedNightAction(False, "", "", False, ("invalid JSON",))

    if not isinstance(parsed, dict):
        return ParsedNightAction(False, "", "", False, ("JSON must be an object",))

    target = parsed.get("target")
    reason = parsed.get("reason")
    errors: list[str] = []

    if not isinstance(target, str) or not target.strip():
        errors.append("missing or blank target")
        target_str = ""
    else:
        target_str = target.strip()

    if not isinstance(reason, str) or not reason.strip():
        errors.append("missing or blank reason")
        reason_str = ""
    else:
        reason_str = reason.strip()

    if errors:
        return ParsedNightAction(False, target_str, reason_str, False, tuple(errors))

    target_legal = target_str in legal_targets
    if not target_legal:
        errors.append(f"illegal target {target_str!r}")

    return ParsedNightAction(True, target_str, reason_str, target_legal, tuple(errors))


@dataclass
class CheckStats:
    """Counts every check, retry, fallback, and reply duration across a game."""

    speech_calls: int = 0
    speech_retries: int = 0
    speech_empty: int = 0
    speech_cutoff: int = 0
    speech_thinking: int = 0
    speech_repeat: int = 0
    speech_impersonation: int = 0
    speech_self_id_slip: int = 0
    speech_self_id_kept: int = 0
    speech_passed: int = 0

    vote_calls: int = 0
    vote_retries: int = 0
    vote_invalid_json: int = 0
    vote_illegal_target: int = 0
    vote_bad_evidence: int = 0
    vote_bad_evidence_kept: int = 0
    vote_teammate_retry: int = 0
    vote_engine_fallback: int = 0

    night_calls: int = 0
    night_retries: int = 0
    night_invalid_json: int = 0
    night_illegal_target: int = 0
    night_engine_fallback: int = 0

    error_calls: int = 0
    reply_times: list[float] = field(default_factory=list)

    @property
    def total_retries(self) -> int:
        return self.speech_retries + self.vote_retries + self.night_retries

    @property
    def total_fallbacks(self) -> int:
        return (
            self.speech_passed
            + self.vote_engine_fallback
            + self.night_engine_fallback
        )

    @property
    def median_reply_seconds(self) -> float | None:
        return statistics.median(self.reply_times) if self.reply_times else None


class JsonlTurnLogger:
    """Appends one JSONL record per model call attempt (including retries)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


class AIPlayer:
    """LLM-backed player conforming to `engine.Player`."""

    def __init__(
        self,
        *,
        player_id: str,
        game_seed: int,
        personality: Personality,
        client: ChatClient,
        stats: CheckStats,
        logger: JsonlTurnLogger | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        recent_chat_limit: int = DEFAULT_RECENT_CHAT_LIMIT,
        memory_manager: MemoryManager | None = None,
    ) -> None:
        self.player_id = player_id
        self.game_seed = game_seed
        self.personality = personality
        self._client = client
        self._stats = stats
        self._logger = logger
        self._temperature = temperature
        self._recent_chat_limit = recent_chat_limit
        self._memory_manager = memory_manager
        self._own_past_speeches: list[str] = []

    def _prepare_memory(self, view: PlayerView) -> MemoryContext | None:
        if self._memory_manager is None:
            return None
        return self._memory_manager.prepare_context(view)

    def _recent_other_speeches(self, view: PlayerView) -> list[str]:
        speeches = [
            e.text
            for e in view.events
            if e.action == "speak" and e.actor != self.player_id
        ]
        if self._recent_chat_limit <= 0:
            return []
        return speeches[-self._recent_chat_limit :]

    def _call_model(
        self,
        *,
        view: PlayerView,
        action: str,
        attempt: int,
        system: str,
        user: str,
        json_schema: dict[str, Any] | None,
        temperature: float | None = None,
    ) -> tuple[int, ChatResponse]:
        call_seed = derive_call_seed(
            self.game_seed,
            self.player_id,
            view.day,
            view.phase.value,
            action,
            attempt,
        )
        effective_temp = self._temperature if temperature is None else temperature
        response = self._client.chat(
            system=system,
            user=user,
            seed=call_seed,
            temperature=effective_temp,
            json_schema=json_schema,
        )
        self._stats.reply_times.append(response.elapsed_seconds)
        if response.error:
            self._stats.error_calls += 1
        return (call_seed, response)

    def _log_attempt(
        self,
        *,
        view: PlayerView,
        action: str,
        attempt: int,
        call_seed: int,
        system: str,
        user: str,
        dropped_chat_count: int,
        response: ChatResponse,
        checks_triggered: list[str],
        outcome: str,
        parsed_target: str | None = None,
        parsed_reason: str | None = None,
        parsed_evidence: int | None = None,
        memory_context: MemoryContext | None = None,
    ) -> None:
        if self._logger is None:
            return
        self._logger.log(
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "game_seed": self.game_seed,
                "player_id": self.player_id,
                "role": view.role.value,
                "personality": self.personality.key,
                "memory_mode": memory_context.mode if memory_context is not None else "recent",
                "retrieved_count": (
                    len(memory_context.retrieved_chat_events)
                    if memory_context is not None
                    else 0
                ),
                "day": view.day,
                "phase": view.phase.value,
                "action": action,
                "attempt": attempt,
                "is_retry": attempt > 0,
                "call_seed": call_seed,
                "system_prompt": system,
                "user_prompt": user,
                "dropped_chat_count": dropped_chat_count,
                "raw_reply": response.content,
                "thinking": response.thinking,
                "done_reason": response.done_reason,
                "prompt_eval_count": response.prompt_eval_count,
                "eval_count": response.eval_count,
                "reply_seconds": round(response.elapsed_seconds, 4),
                "checks_triggered": checks_triggered,
                "outcome": outcome,
                "parsed_target": parsed_target,
                "parsed_reason": parsed_reason,
                "parsed_evidence": parsed_evidence,
                "error": response.error,
            }
        )

    def _inspect_speech(
        self,
        response: ChatResponse,
        prior_speeches: list[str],
    ) -> tuple[list[str], list[str]]:
        hard_issues: list[str] = []
        soft_issues: list[str] = []
        text = response.content.strip()

        if response.error:
            hard_issues.append("client_error")
        if not text:
            hard_issues.append("empty")
            self._stats.speech_empty += 1
        if has_thinking_text(response):
            hard_issues.append("thinking")
            self._stats.speech_thinking += 1
        if is_cut_off(response, self._client.num_predict):
            hard_issues.append("cutoff")
            self._stats.speech_cutoff += 1
        if text and is_repeating_speech(text, prior_speeches):
            hard_issues.append("repeat")
            self._stats.speech_repeat += 1
        if text and claims_other_player_identity(text, self.player_id) is not None:
            hard_issues.append("impersonation")
            self._stats.speech_impersonation += 1
        if text and has_third_person_self_reference(text, self.player_id):
            soft_issues.append("self_id_slip")
            self._stats.speech_self_id_slip += 1

        return (hard_issues, soft_issues)

    def speak(self, view: PlayerView) -> str:
        self._stats.speech_calls += 1
        memory_context = self._prepare_memory(view)
        prior_speeches = [
            *self._own_past_speeches,
            *self._recent_other_speeches(view),
        ]
        retry_hint: str | None = None
        last_seed = 0

        for attempt in range(MAX_SPEECH_ATTEMPTS):
            prompt = build_speech_prompt(
                view,
                self.personality,
                tuple(self._own_past_speeches),
                recent_chat_limit=self._recent_chat_limit,
                num_ctx=self._client.num_ctx,
                num_predict=self._client.num_predict,
                retry_hint=retry_hint,
                memory_context=memory_context,
            )
            call_temp = (
                self._temperature
                if attempt == 0
                else min(
                    MAX_SPEECH_RETRY_TEMP,
                    round(self._temperature + SPEECH_RETRY_TEMP_STEP * attempt, 2),
                )
            )
            call_seed, response = self._call_model(
                view=view,
                action="speak",
                attempt=attempt,
                system=prompt.system,
                user=prompt.user,
                json_schema=None,
                temperature=call_temp,
            )
            last_seed = call_seed
            hard_issues, soft_issues = self._inspect_speech(response, prior_speeches)
            all_issues = [*hard_issues, *soft_issues]

            if not all_issues:
                final_text = response.content.strip()
                self._own_past_speeches.append(final_text)
                self._log_attempt(
                    view=view,
                    action="speak",
                    attempt=attempt,
                    call_seed=call_seed,
                    system=prompt.system,
                    user=prompt.user,
                    dropped_chat_count=prompt.dropped_chat_count,
                    response=response,
                    checks_triggered=[],
                    outcome="accepted",
                    memory_context=memory_context,
                )
                return final_text

            if attempt < MAX_SPEECH_ATTEMPTS - 1:
                self._stats.speech_retries += 1
                hints: list[str] = []
                if "empty" in hard_issues or "client_error" in hard_issues:
                    hints.append("Your last reply was empty or failed. Write 1 to 2 short sentences.")
                if "cutoff" in hard_issues:
                    hints.append("Your last reply was cut off. Keep it shorter (1 to 2 complete sentences).")
                if "thinking" in hard_issues:
                    hints.append("Do not include thinking tags or internal reasoning.")
                if "repeat" in hard_issues:
                    if attempt == 0:
                        hints.append(
                            "Your last reply repeated an earlier statement. Say something "
                            "completely different in your own words—question a different living "
                            "player, mention a vote, or comment on an elimination."
                        )
                    else:
                        hints.append(
                            "Still too similar to earlier chat. Write one short, original "
                            "sentence focused on a specific living player or vote instead of "
                            "reusing phrasing from above."
                        )
                if "impersonation" in hard_issues:
                    hints.append(
                        f"Your last reply claimed to be another player. You are {self.player_id}; never claim to be someone else."
                    )
                if "self_id_slip" in soft_issues:
                    hints.append(
                        f"Do not refer to yourself ({self.player_id}) in the third person; speak as 'I'."
                    )
                retry_hint = " ".join(hints)
                self._log_attempt(
                    view=view,
                    action="speak",
                    attempt=attempt,
                    call_seed=call_seed,
                    system=prompt.system,
                    user=prompt.user,
                    dropped_chat_count=prompt.dropped_chat_count,
                    response=response,
                    checks_triggered=all_issues,
                    outcome="retry",
                    memory_context=memory_context,
                )
                continue

            # Final attempt failed.
            if not hard_issues and "self_id_slip" in soft_issues:
                # Keep non-repeating complete speech with self-ID slip and flag it.
                final_text = response.content.strip()
                self._own_past_speeches.append(final_text)
                self._stats.speech_self_id_kept += 1
                self._log_attempt(
                    view=view,
                    action="speak",
                    attempt=attempt,
                    call_seed=call_seed,
                    system=prompt.system,
                    user=prompt.user,
                    dropped_chat_count=prompt.dropped_chat_count,
                    response=response,
                    checks_triggered=all_issues,
                    outcome="kept_self_id_slip",
                    memory_context=memory_context,
                )
                return final_text

            self._stats.speech_passed += 1
            fallback_text = choose_fallback_speech(prior_speeches, call_seed)
            self._log_attempt(
                view=view,
                action="speak",
                attempt=attempt,
                call_seed=call_seed,
                system=prompt.system,
                user=prompt.user,
                dropped_chat_count=prompt.dropped_chat_count,
                response=response,
                checks_triggered=all_issues,
                outcome="fallback_speech",
                memory_context=memory_context,
            )
            return fallback_text

        return choose_fallback_speech(prior_speeches, last_seed)  # pragma: no cover

    def vote(self, view: PlayerView) -> str:
        self._stats.vote_calls += 1
        memory_context = self._prepare_memory(view)
        retry_hint: str | None = None

        for attempt in (0, 1):
            prompt = build_vote_prompt(
                view,
                self.personality,
                tuple(self._own_past_speeches),
                recent_chat_limit=self._recent_chat_limit,
                num_ctx=self._client.num_ctx,
                num_predict=self._client.num_predict,
                retry_hint=retry_hint,
                memory_context=memory_context,
            )
            call_seed, response = self._call_model(
                view=view,
                action="vote",
                attempt=attempt,
                system=prompt.system,
                user=prompt.user,
                json_schema=prompt.json_schema,
            )
            parsed = validate_vote_reply(
                response.content, prompt.legal_targets, prompt.event_map
            )
            checks: list[str] = []
            if response.error:
                checks.append("client_error")
            if not parsed.json_valid:
                checks.append("invalid_json")
                self._stats.vote_invalid_json += 1
            elif not parsed.target_legal:
                checks.append("illegal_target")
                self._stats.vote_illegal_target += 1
            if parsed.json_valid and not parsed.evidence_valid:
                checks.append("bad_evidence")
                self._stats.vote_bad_evidence += 1

            non_mafia_targets = (
                tuple(pid for pid in prompt.legal_targets if pid not in view.mafia_teammates)
                if view.role == Role.MAFIA
                else ()
            )
            teammate_vote = (
                attempt == 0
                and view.role == Role.MAFIA
                and parsed.json_valid
                and parsed.target_legal
                and parsed.target in view.mafia_teammates
                and bool(non_mafia_targets)
            )
            if teammate_vote:
                checks.append("mafia_teammate_vote")
                self._stats.vote_teammate_retry += 1

            if not checks:
                self._log_attempt(
                    view=view,
                    action="vote",
                    attempt=attempt,
                    call_seed=call_seed,
                    system=prompt.system,
                    user=prompt.user,
                    dropped_chat_count=prompt.dropped_chat_count,
                    response=response,
                    checks_triggered=[],
                    outcome="accepted",
                    parsed_target=parsed.target,
                    parsed_reason=parsed.reason,
                    parsed_evidence=parsed.evidence,
                    memory_context=memory_context,
                )
                return parsed.target

            if attempt == 0:
                self._stats.vote_retries += 1
                reasons: list[str] = []
                if not parsed.json_valid:
                    reasons.append("the JSON or required fields were invalid")
                elif not parsed.target_legal:
                    reasons.append("the chosen target was not a legal living player")
                if parsed.json_valid and not parsed.evidence_valid:
                    reasons.append(
                        "the evidence number did not exist or did not involve the target"
                    )
                if teammate_vote:
                    reasons.append(
                        "that player is on your mafia team—your team wants non-mafia players "
                        f"eliminated ({', '.join(non_mafia_targets)})"
                    )
                detail = "; ".join(reasons) or "the request failed"
                target_choices = non_mafia_targets if teammate_vote else prompt.legal_targets
                retry_hint = (
                    f"Your previous vote reply was rejected because {detail}. "
                    f"Pick one target from {', '.join(target_choices)}, provide a "
                    "non-empty reason, and set evidence to a matching Event number or null."
                )
                self._log_attempt(
                    view=view,
                    action="vote",
                    attempt=attempt,
                    call_seed=call_seed,
                    system=prompt.system,
                    user=prompt.user,
                    dropped_chat_count=prompt.dropped_chat_count,
                    response=response,
                    checks_triggered=checks,
                    outcome="retry",
                    parsed_target=parsed.target,
                    parsed_reason=parsed.reason,
                    parsed_evidence=parsed.evidence,
                    memory_context=memory_context,
                )
                continue

            if parsed.json_valid and parsed.target_legal:
                # Bad evidence after retry: keep legal vote and flag it.
                self._stats.vote_bad_evidence_kept += 1
                self._log_attempt(
                    view=view,
                    action="vote",
                    attempt=attempt,
                    call_seed=call_seed,
                    system=prompt.system,
                    user=prompt.user,
                    dropped_chat_count=prompt.dropped_chat_count,
                    response=response,
                    checks_triggered=checks,
                    outcome="kept_bad_evidence",
                    parsed_target=parsed.target,
                    parsed_reason=parsed.reason,
                    parsed_evidence=parsed.evidence,
                    memory_context=memory_context,
                )
                return parsed.target

            # Invalid JSON or illegal target after retry: let the engine reject & replace.
            self._stats.vote_engine_fallback += 1
            self._log_attempt(
                view=view,
                action="vote",
                attempt=attempt,
                call_seed=call_seed,
                system=prompt.system,
                user=prompt.user,
                dropped_chat_count=prompt.dropped_chat_count,
                response=response,
                checks_triggered=checks,
                outcome="engine_fallback",
                parsed_target=parsed.target,
                parsed_reason=parsed.reason,
                parsed_evidence=parsed.evidence,
                memory_context=memory_context,
            )
            return parsed.target

        return ""  # pragma: no cover

    def night_action(self, view: PlayerView) -> str:
        self._stats.night_calls += 1
        memory_context = self._prepare_memory(view)
        legal_targets = compute_legal_targets(view, "night_action")
        retry_hint: str | None = None

        for attempt in (0, 1):
            prompt = build_night_prompt(
                view,
                self.personality,
                tuple(self._own_past_speeches),
                recent_chat_limit=self._recent_chat_limit,
                num_ctx=self._client.num_ctx,
                num_predict=self._client.num_predict,
                retry_hint=retry_hint,
                memory_context=memory_context,
            )
            call_seed, response = self._call_model(
                view=view,
                action="night_action",
                attempt=attempt,
                system=prompt.system,
                user=prompt.user,
                json_schema=prompt.json_schema,
            )
            parsed = validate_night_reply(response.content, legal_targets)
            checks: list[str] = []
            if response.error:
                checks.append("client_error")
            if not parsed.json_valid:
                checks.append("invalid_json")
                self._stats.night_invalid_json += 1
            elif not parsed.target_legal:
                checks.append("illegal_target")
                self._stats.night_illegal_target += 1

            if not checks:
                self._log_attempt(
                    view=view,
                    action="night_action",
                    attempt=attempt,
                    call_seed=call_seed,
                    system=prompt.system,
                    user=prompt.user,
                    dropped_chat_count=prompt.dropped_chat_count,
                    response=response,
                    checks_triggered=[],
                    outcome="accepted",
                    parsed_target=parsed.target,
                    parsed_reason=parsed.reason,
                    memory_context=memory_context,
                )
                return parsed.target

            if attempt == 0:
                self._stats.night_retries += 1
                reasons: list[str] = []
                if not parsed.json_valid:
                    reasons.append("the JSON or required fields were invalid")
                elif not parsed.target_legal:
                    reasons.append("the chosen target was not a legal target")
                detail = "; ".join(reasons) or "the request failed"
                retry_hint = (
                    f"Your previous night reply was rejected because {detail}. "
                    f"Pick one target from {', '.join(legal_targets)} and give a non-empty reason."
                )
                self._log_attempt(
                    view=view,
                    action="night_action",
                    attempt=attempt,
                    call_seed=call_seed,
                    system=prompt.system,
                    user=prompt.user,
                    dropped_chat_count=prompt.dropped_chat_count,
                    response=response,
                    checks_triggered=checks,
                    outcome="retry",
                    parsed_target=parsed.target,
                    parsed_reason=parsed.reason,
                    memory_context=memory_context,
                )
                continue

            self._stats.night_engine_fallback += 1
            self._log_attempt(
                view=view,
                action="night_action",
                attempt=attempt,
                call_seed=call_seed,
                system=prompt.system,
                user=prompt.user,
                dropped_chat_count=prompt.dropped_chat_count,
                response=response,
                checks_triggered=checks,
                outcome="engine_fallback",
                parsed_target=parsed.target,
                parsed_reason=parsed.reason,
                memory_context=memory_context,
            )
            return parsed.target

        return ""  # pragma: no cover
