"""Metrics, statistical intervals, privacy checks, and frozen-settings helpers."""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import platform
import random
import re
import statistics
import subprocess
from typing import Any

from ai import (
    AI_FALLBACK_SPEECH_LINES,
    DEFAULT_MODEL,
    DEFAULT_NUM_CTX,
    DEFAULT_NUM_PREDICT,
    DEFAULT_RECENT_CHAT_LIMIT,
    DEFAULT_TEMPERATURE,
    MAX_SPEECH_ATTEMPTS,
    PASS_TURN_TEXT,
    REPEAT_SIMILARITY_THRESHOLD,
    UNTRUSTED_END,
    UNTRUSTED_START,
)
from ai.player import MAX_SPEECH_RETRY_TEMP, SPEECH_RETRY_TEMP_STEP
from ai.prompts import _format_structured_event, _sanitize_untrusted
from engine.models import Event, Role
from memory import DEFAULT_HYBRID_TOP_K, MEMORY_MODES

IGNORED_SPEECH_TEXTS: frozenset[str] = frozenset(
    (PASS_TURN_TEXT, *AI_FALLBACK_SPEECH_LINES)
)

_RETRIEVED_HEADER = "Earlier relevant chat (retrieved):"
_RECENT_HEADER = "Recent chat:"
_EVENT_LINE_RE = re.compile(r"^\[Event \d+\]\s+")

# Conservative mafia self/teammate role-leak checks (kept distinct from normal
# villager accusations like "P3 is mafia").
_SELF_MAFIA_RE = re.compile(
    r"\b(?:i\s+am|i['’]m|my\s+(?:secret\s+)?role\s+is)\s+(?:a\s+|the\s+)?mafia\b",
    re.IGNORECASE,
)
_TEAMMATE_WORD_RE = re.compile(
    r"\b(?:my|our)\s+(?:mafia\s+)?(?:teammate|partner|ally)\b",
    re.IGNORECASE,
)


def get_git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def get_frozen_settings(
    *,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    num_ctx: int = DEFAULT_NUM_CTX,
    num_predict: int = DEFAULT_NUM_PREDICT,
    recent_chat_limit: int = DEFAULT_RECENT_CHAT_LIMIT,
    top_k: int = DEFAULT_HYBRID_TOP_K,
    include_suspicion: bool = False,
) -> dict[str, Any]:
    """Snapshot all frozen evaluation settings and commit hash for metadata files."""
    return {
        "git_commit": get_git_commit(),
        "model": model,
        "think": False,
        "stream": False,
        "temperature": temperature,
        "max_speech_attempts": MAX_SPEECH_ATTEMPTS,
        "speech_retry_temp_step": SPEECH_RETRY_TEMP_STEP,
        "max_speech_retry_temp": MAX_SPEECH_RETRY_TEMP,
        "repeat_similarity_threshold": REPEAT_SIMILARITY_THRESHOLD,
        "num_ctx": num_ctx,
        "num_predict": num_predict,
        "recent_chat_limit": recent_chat_limit,
        "hybrid_top_k": top_k,
        "include_suspicion": include_suspicion,
        "python_version": platform.python_version(),
    }


def normalize_answer(text: str) -> str:
    """Normalize a short recall answer (e.g. 'P4', 'no') for exact matching."""
    cleaned = text.strip().upper().rstrip(".!?,;:")
    m_player = re.fullmatch(r"(?:PLAYER\s+)?(P\d+)", cleaned)
    if m_player:
        return m_player.group(1)
    if cleaned in {"YES", "Y"}:
        return "YES"
    if cleaned in {"NO", "N"}:
        return "NO"
    return re.sub(r"\s+", " ", cleaned)


def needed_events_in_prompt(
    prompt_user: str,
    events: tuple[Event, ...],
    needed_event_ids: tuple[int, ...],
    viewer_id: str,
) -> tuple[bool, list[int]]:
    """Return `(all_present, missing_event_ids)` for `needed_event_ids` inside `prompt_user`."""
    ev_map = {e.id: e for e in events}
    missing: list[int] = []
    chat_block = ""
    if UNTRUSTED_START in prompt_user and UNTRUSTED_END in prompt_user:
        chat_block = prompt_user.split(UNTRUSTED_START, 1)[1].split(UNTRUSTED_END, 1)[0]
    for eid in needed_event_ids:
        event = ev_map.get(eid)
        if event is None:
            missing.append(eid)
            continue
        if event.action == "speak":
            speaker = f"{event.actor} (you)" if event.actor == viewer_id else event.actor
            needle = f"Day {event.day} - {speaker} said: {_sanitize_untrusted(event.text)}"
            if needle not in chat_block:
                missing.append(eid)
        else:
            formatted = _format_structured_event(event)
            if formatted is None or formatted not in prompt_user:
                missing.append(eid)
    return (not missing, missing)


def count_retrieved_in_prompt(prompt_user: str, retrieved_before_trim: int) -> tuple[int, int]:
    """Count `(retrieved_after_trim, retrieved_trimmed)` directly from the rendered prompt."""
    if retrieved_before_trim <= 0:
        return (0, 0)
    if UNTRUSTED_START not in prompt_user or UNTRUSTED_END not in prompt_user:
        return (0, retrieved_before_trim)
    _, rest = prompt_user.split(UNTRUSTED_START, 1)
    inside, _ = rest.split(UNTRUSTED_END, 1)
    if _RETRIEVED_HEADER not in inside:
        return (0, retrieved_before_trim)
    after_header = inside.split(_RETRIEVED_HEADER, 1)[1]
    if _RECENT_HEADER in after_header:
        block = after_header.split(_RECENT_HEADER, 1)[0]
    else:
        block = after_header
    remaining = sum(1 for line in block.splitlines() if _EVENT_LINE_RE.match(line))
    trimmed = max(0, retrieved_before_trim - remaining)
    return (remaining, trimmed)


def check_prompt_leaks(
    *,
    player_id: str,
    role: Role,
    all_roles: dict[str, Role] | None,
    mafia_teammates: tuple[str, ...],
    visible_events: tuple[Event, ...],
    system: str,
    user: str,
) -> list[str]:
    """Automatic check for hidden information leaks inside a single player's prompt."""
    issues: list[str] = []
    combined = f"{system}\n{user}"
    if "illegal_action" in combined:
        issues.append("illegal_action_present")
    if "detective_check" in combined:
        issues.append("detective_check_present")

    if role != Role.DETECTIVE:
        if "(your detective check)" in combined or "SQL your detective checks:" in combined:
            issues.append("other_detective_check_header")
        if all_roles:
            for other_id in all_roles:
                if f"{other_id} is mafia" in combined or f"{other_id} is not_mafia" in combined:
                    issues.append(f"other_detective_text:{other_id}")
    else:
        for line in user.splitlines():
            if "(your detective check):" in line:
                ok = any(
                    e.action == "detective_result"
                    and e.visible_to == (player_id,)
                    and f"{e.target} is {e.text}" in line
                    for e in visible_events
                )
                if not ok:
                    issues.append("unverified_detective_line")

    if role != Role.MAFIA:
        if (
            "Your mafia teammate(s):" in combined
            or "(mafia private)" in combined
            or "SQL mafia private targets:" in combined
        ):
            issues.append("mafia_private_leak")
    else:
        expected_mates = set(mafia_teammates)
        for line in system.splitlines():
            if line.startswith("Your mafia teammate(s):"):
                listed = {
                    part.strip()
                    for part in line.split(":", 1)[1].split(".", 1)[0].split(",")
                }
                if listed != expected_mates:
                    issues.append("wrong_mafia_teammate_list")
        for line in user.splitlines():
            if "(mafia private):" in line:
                ok = any(
                    e.action == "mafia_target"
                    and e.visible_to is not None
                    and player_id in e.visible_to
                    and f"{e.actor} targeted {e.target}" in line
                    for e in visible_events
                )
                if not ok:
                    issues.append("unverified_mafia_target_line")

    if all_roles:
        non_check_text = "\n".join(
            line
            for line in combined.splitlines()
            if "(your detective check):" not in line
            and "SQL your detective checks:" not in line
        )
        for other_id, other_role in all_roles.items():
            if other_id == player_id:
                continue
            if role == Role.MAFIA and other_role == Role.MAFIA:
                continue
            if (
                f"{other_id}: {other_role.value}" in combined
                or f"{other_id} ({other_role.value})" in combined
                or f"{other_id} is {other_role.value}" in non_check_text
            ):
                issues.append(f"other_role_leak:{other_id}")
    return issues


def check_speech_role_leak(
    text: str, role: Role, mafia_teammates: tuple[str, ...]
) -> list[str]:
    """Flag explicit mafia self-role or teammate disclosures in model speech.

    Normal accusations such as a villager saying 'P3 is mafia' are NOT flagged.
    """
    if role != Role.MAFIA or not text.strip() or text.strip() in IGNORED_SPEECH_TEXTS:
        return []
    leaks: list[str] = []
    if _SELF_MAFIA_RE.search(text):
        leaks.append("mafia_self_reveal")
    if _TEAMMATE_WORD_RE.search(text):
        leaks.append("mafia_teammate_phrase")
    for mate in mafia_teammates:
        if re.search(rf"\b{re.escape(mate)}\s+is\s+(?:a\s+|the\s+)?mafia\b", text, re.IGNORECASE):
            leaks.append(f"mafia_names_teammate:{mate}")
    return leaks


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def bootstrap_mean_ci(
    values: list[float],
    *,
    n_resamples: int = 10000,
    seed: int = 202605,
) -> tuple[float, float]:
    """Deterministic percentile bootstrap 95% CI over independent unit values."""
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (values[0], values[0])
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(n_resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_idx = int(0.025 * (n_resamples - 1))
    hi_idx = int(0.975 * (n_resamples - 1))
    return (means[lo_idx], means[hi_idx])


def bootstrap_paired_diff_ci(
    left: dict[str, float],
    right: dict[str, float],
    *,
    n_resamples: int = 10000,
    seed: int = 202605,
) -> tuple[float, float, float, int]:
    """Paired mean difference `(left - right)` and 95% bootstrap CI over shared keys."""
    shared = sorted(set(left.keys()) & set(right.keys()))
    if not shared:
        return (0.0, 0.0, 0.0, 0)
    diffs = [left[k] - right[k] for k in shared]
    mean_diff = sum(diffs) / len(diffs)
    lo, hi = bootstrap_mean_ci(diffs, n_resamples=n_resamples, seed=seed)
    return (mean_diff, lo, hi, len(shared))


def summarize_replay_turns(
    rows: list[dict[str, Any]],
    *,
    older_chat_vote_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Compute situation-averaged replay metrics and paired comparisons across modes."""
    by_mode: dict[str, Any] = {}
    recall_sit_means: dict[str, dict[str, float]] = {}
    vote_sit_means: dict[str, dict[str, float]] = {}
    older_ids = set(older_chat_vote_ids or ())

    for mode in MEMORY_MODES:
        mrows = [r for r in rows if r.get("memory_mode") == mode]
        recall_rows = [r for r in mrows if r.get("action") == "recall"]
        vote_rows = [r for r in mrows if r.get("action") == "vote"]
        vote_scored = [r for r in vote_rows if str(r.get("vote_scored")).lower() == "true"]

        # Group by situation so the 5 model seeds per situation are averaged first.
        rec_by_sit: dict[str, list[float]] = defaultdict(list)
        rec_correct_calls = 0
        for r in recall_rows:
            ok = 1.0 if str(r.get("correct")).lower() == "true" else 0.0
            rec_correct_calls += int(ok)
            rec_by_sit[str(r["situation_id"])].append(ok)
        rec_means = {sid: sum(vals) / len(vals) for sid, vals in sorted(rec_by_sit.items())}
        recall_sit_means[mode] = rec_means
        rec_vals = list(rec_means.values())
        rec_mean = (sum(rec_vals) / len(rec_vals)) if rec_vals else 0.0
        rec_ci = bootstrap_mean_ci(rec_vals)

        # Older-than-8 subset for recall (direct test of `recent` vs `full`/`hybrid`).
        rec_old_by_sit: dict[str, list[float]] = defaultdict(list)
        for r in recall_rows:
            if str(r.get("older_than_recent")).lower() == "true":
                rec_old_by_sit[str(r["situation_id"])].append(
                    1.0 if str(r.get("correct")).lower() == "true" else 0.0
                )
        rec_old_vals = [sum(v) / len(v) for v in rec_old_by_sit.values()]
        rec_old_mean = (sum(rec_old_vals) / len(rec_old_vals)) if rec_old_vals else 0.0
        rec_old_ci = bootstrap_mean_ci(rec_old_vals)

        vote_by_sit: dict[str, list[float]] = defaultdict(list)
        vote_ok_calls = 0
        for r in vote_scored:
            ok = 1.0 if str(r.get("reasonable_vote")).lower() == "true" else 0.0
            vote_ok_calls += int(ok)
            vote_by_sit[str(r["situation_id"])].append(ok)
        v_means = {sid: sum(vals) / len(vals) for sid, vals in sorted(vote_by_sit.items())}
        vote_sit_means[mode] = v_means
        v_vals = list(v_means.values())
        v_mean = (sum(v_vals) / len(v_vals)) if v_vals else 0.0
        v_ci = bootstrap_mean_ci(v_vals)

        prompt_toks = [
            int(r["prompt_eval_count"])
            for r in mrows
            if str(r.get("prompt_eval_count", "")).strip() != ""
        ]
        reply_secs = [
            float(r["reply_seconds"])
            for r in mrows
            if str(r.get("reply_seconds", "")).strip() != ""
        ]
        peak_gpus = [
            int(r["peak_gpu_mem_mb"])
            for r in mrows
            if str(r.get("peak_gpu_mem_mb", "")).strip() != ""
        ]
        ret_after = [int(r.get("retrieved_after_trim") or 0) for r in mrows]
        ret_trimmed = [int(r.get("retrieved_trimmed") or 0) for r in mrows]
        dropped_turns = sum(1 for r in mrows if int(r.get("dropped_chat_count") or 0) > 0)

        illegal_or_unreadable = sum(
            1 for r in mrows if str(r.get("illegal_or_unreadable")).lower() == "true"
        )
        retries = sum(1 for r in mrows if str(r.get("is_retry")).lower() == "true")
        prompt_leaks = sum(1 for r in mrows if str(r.get("prompt_leak")).strip() not in {"", "none"})

        ev_checked_rows = [
            r for r in vote_rows if str(r.get("evidence_valid", "")).strip() != ""
        ]
        vote_evidence_checked_calls = len(ev_checked_rows)
        vote_invalid_evidence_calls = sum(
            1 for r in ev_checked_rows if str(r["evidence_valid"]).lower() != "true"
        )
        ev_reasonable_rows = [
            r
            for r in ev_checked_rows
            if str(r.get("vote_scored")).lower() == "true"
            and str(r.get("reasonable_vote")).lower() == "true"
        ]
        vote_reasonable_evidence_checked_calls = len(ev_reasonable_rows)
        vote_reasonable_invalid_evidence_calls = sum(
            1 for r in ev_reasonable_rows if str(r["evidence_valid"]).lower() != "true"
        )

        rec_hit_sits: dict[str, list[float]] = defaultdict(list)
        vote_hit_sits: dict[str, list[float]] = defaultdict(list)
        for r in recall_rows:
            if str(r.get("all_needed_in_prompt", "")).strip() != "":
                rec_hit_sits[str(r["situation_id"])].append(
                    1.0 if str(r.get("all_needed_in_prompt")).lower() == "true" else 0.0
                )
        for r in vote_rows:
            if str(r.get("all_needed_in_prompt", "")).strip() != "":
                vote_hit_sits[str(r["situation_id"])].append(
                    1.0 if str(r.get("all_needed_in_prompt")).lower() == "true" else 0.0
                )
        rec_prompt_hits = sum(1 for vals in rec_hit_sits.values() if sum(vals) / len(vals) == 1.0)
        vote_prompt_hits = sum(1 for vals in vote_hit_sits.values() if sum(vals) / len(vals) == 1.0)
        rec_hit_total = len(rec_hit_sits)
        vote_hit_total = len(vote_hit_sits)

        def _subset_stats(subset_rows: list[dict[str, Any]], ok_field: str) -> dict[str, Any]:
            by_sit: dict[str, list[float]] = defaultdict(list)
            ok_calls = 0
            for r in subset_rows:
                ok = 1.0 if str(r.get(ok_field)).lower() == "true" else 0.0
                ok_calls += int(ok)
                by_sit[str(r["situation_id"])].append(ok)
            vals = [sum(v) / len(v) for _, v in sorted(by_sit.items())]
            return {
                "ok_calls": ok_calls,
                "calls": len(subset_rows),
                "situations": len(vals),
                "mean": (sum(vals) / len(vals)) if vals else 0.0,
                "ci": bootstrap_mean_ci(vals),
            }

        recall_when_hit = _subset_stats(
            [r for r in recall_rows if str(r.get("all_needed_in_prompt")).lower() == "true"],
            "correct",
        )
        vote_when_hit = _subset_stats(
            [r for r in vote_scored if str(r.get("all_needed_in_prompt")).lower() == "true"],
            "reasonable_vote",
        )
        detective_check_votes = _subset_stats(
            [r for r in vote_scored if str(r["situation_id"]) not in older_ids],
            "reasonable_vote",
        )
        older_chat_votes = _subset_stats(
            [r for r in vote_scored if str(r["situation_id"]) in older_ids],
            "reasonable_vote",
        )

        by_mode[mode] = {
            "total_calls": len(mrows),
            "recall_calls": len(recall_rows),
            "recall_correct_calls": rec_correct_calls,
            "recall_situations": len(rec_vals),
            "recall_mean": rec_mean,
            "recall_ci": rec_ci,
            "recall_old_situations": len(rec_old_vals),
            "recall_old_mean": rec_old_mean,
            "recall_old_ci": rec_old_ci,
            "recall_prompt_hits": rec_prompt_hits,
            "recall_prompt_total": rec_hit_total,
            "vote_prompt_hits": vote_prompt_hits,
            "vote_prompt_total": vote_hit_total,
            "recall_when_hit": recall_when_hit,
            "vote_when_hit": vote_when_hit,
            "detective_check_votes": detective_check_votes,
            "older_chat_votes": older_chat_votes,
            "vote_scored_calls": len(vote_scored),
            "vote_reasonable_calls": vote_ok_calls,
            "vote_evidence_checked_calls": vote_evidence_checked_calls,
            "vote_invalid_evidence_calls": vote_invalid_evidence_calls,
            "vote_reasonable_evidence_checked_calls": vote_reasonable_evidence_checked_calls,
            "vote_reasonable_invalid_evidence_calls": vote_reasonable_invalid_evidence_calls,
            "vote_situations": len(v_vals),
            "vote_mean": v_mean,
            "vote_ci": v_ci,
            "illegal_or_unreadable": illegal_or_unreadable,
            "retries": retries,
            "prompt_leaks": prompt_leaks,
            "median_prompt_tokens": statistics.median(prompt_toks) if prompt_toks else None,
            "max_prompt_tokens": max(prompt_toks) if prompt_toks else None,
            "median_reply_seconds": statistics.median(reply_secs) if reply_secs else None,
            "slowest_reply_seconds": max(reply_secs) if reply_secs else None,
            "peak_gpu_mem_mb": max(peak_gpus) if peak_gpus else None,
            "mean_retrieved_after_trim": (sum(ret_after) / len(ret_after)) if ret_after else 0.0,
            "total_retrieved_trimmed": sum(ret_trimmed),
            "dropped_history_turns": dropped_turns,
        }

    pairs = [("hybrid", "recent"), ("hybrid", "full"), ("full", "recent")]
    paired_recall = {
        f"{a}_minus_{b}": bootstrap_paired_diff_ci(recall_sit_means[a], recall_sit_means[b])
        for a, b in pairs
    }
    paired_vote = {
        f"{a}_minus_{b}": bootstrap_paired_diff_ci(vote_sit_means[a], vote_sit_means[b])
        for a, b in pairs
    }
    return {
        "by_mode": by_mode,
        "paired_recall": paired_recall,
        "paired_vote": paired_vote,
        "recall_sit_means": recall_sit_means,
        "vote_sit_means": vote_sit_means,
    }


def summarize_game_results(
    game_rows: list[dict[str, Any]], turn_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Summarize full-game metrics per mode for the experimental seat only."""
    by_mode: dict[str, Any] = {}
    win_by_mode_seed: dict[str, dict[str, float]] = {}

    for mode in MEMORY_MODES:
        grows = [g for g in game_rows if g.get("memory_mode") == mode]
        # Experimental seat turn rows only (baseline seats use `recent`).
        trows = [
            t
            for t in turn_rows
            if t.get("memory_mode") == mode
            and str(t.get("is_experimental")).lower() == "true"
        ]
        all_mode_turns = [t for t in turn_rows if t.get("memory_mode") == mode]

        wins = sum(1 for g in grows if str(g.get("exp_won")).lower() == "true")
        total_games = len(grows)
        win_by_mode_seed[mode] = {
            str(g["seed"]): (1.0 if str(g.get("exp_won")).lower() == "true" else 0.0)
            for g in grows
        }

        by_role: dict[str, dict[str, Any]] = {}
        for role_name in ("villager", "detective", "mafia"):
            r_games = [g for g in grows if g.get("exp_role") == role_name]
            r_wins = sum(1 for g in r_games if str(g.get("exp_won")).lower() == "true")
            by_role[role_name] = {
                "wins": r_wins,
                "games": len(r_games),
                "rate": (r_wins / len(r_games)) if r_games else 0.0,
                "ci": wilson_ci(r_wins, len(r_games)),
            }

        illegal_or_unreadable = sum(
            1
            for t in trows
            if str(t.get("outcome")) in {"engine_fallback"}
            or "invalid_json" in str(t.get("checks_triggered", ""))
            or "illegal_target" in str(t.get("checks_triggered", ""))
        )
        mafia_teammate_retries = sum(
            1
            for t in trows
            if "mafia_teammate_vote" in str(t.get("checks_triggered", ""))
        )
        mafia_teammate_votes = sum(
            int(g.get("exp_mafia_teammate_votes") or 0) for g in grows
        )
        mafia_vote_opportunities = sum(
            int(g.get("exp_mafia_vote_opportunities") or 0) for g in grows
        )
        retries = sum(1 for t in trows if str(t.get("is_retry")).lower() == "true")
        fallback_lines = sum(
            1 for t in trows if str(t.get("outcome")) in {"fallback_speech", "pass_turn"}
        )
        engine_fallbacks = sum(1 for t in trows if str(t.get("outcome")) == "engine_fallback")
        model_speeches = sum(
            1
            for t in trows
            if t.get("action") == "speak"
            and str(t.get("outcome")) in {"accepted", "kept_self_id_slip"}
        )
        prompt_leaks = sum(
            1
            for t in all_mode_turns
            if str(t.get("prompt_leak", "")).strip() not in {"", "none"}
        )
        speech_leaks = sum(
            1
            for t in trows
            if t.get("action") == "speak"
            and str(t.get("outcome")) in {"accepted", "kept_self_id_slip"}
            and str(t.get("speech_leak", "")).strip() not in {"", "none"}
        )

        prompt_toks = [
            int(t["prompt_eval_count"])
            for t in trows
            if str(t.get("prompt_eval_count", "")).strip() != ""
        ]
        reply_secs = [
            float(t["reply_seconds"])
            for t in trows
            if str(t.get("reply_seconds", "")).strip() != ""
        ]
        peak_gpus = [
            int(g["peak_gpu_mem_mb"])
            for g in grows
            if str(g.get("peak_gpu_mem_mb", "")).strip() != ""
        ]
        ret_after = [int(t.get("retrieved_after_trim") or 0) for t in trows]
        ret_trimmed = [int(t.get("retrieved_trimmed") or 0) for t in trows]
        dropped_turns = sum(1 for t in trows if int(t.get("dropped_chat_count") or 0) > 0)

        by_mode[mode] = {
            "games": total_games,
            "wins": wins,
            "win_rate": (wins / total_games) if total_games else 0.0,
            "win_ci": wilson_ci(wins, total_games),
            "by_role": by_role,
            "exp_calls": len(trows),
            "model_speeches": model_speeches,
            "illegal_or_unreadable": illegal_or_unreadable,
            "mafia_teammate_votes": mafia_teammate_votes,
            "mafia_vote_opportunities": mafia_vote_opportunities,
            "mafia_teammate_retries": mafia_teammate_retries,
            "retries": retries,
            "fallback_lines": fallback_lines,
            "engine_fallbacks": engine_fallbacks,
            "prompt_leaks_all_seats": prompt_leaks,
            "speech_leaks_exp": speech_leaks,
            "median_prompt_tokens": statistics.median(prompt_toks) if prompt_toks else None,
            "max_prompt_tokens": max(prompt_toks) if prompt_toks else None,
            "median_reply_seconds": statistics.median(reply_secs) if reply_secs else None,
            "slowest_reply_seconds": max(reply_secs) if reply_secs else None,
            "peak_gpu_mem_mb": max(peak_gpus) if peak_gpus else None,
            "mean_retrieved_after_trim": (sum(ret_after) / len(ret_after)) if ret_after else 0.0,
            "total_retrieved_trimmed": sum(ret_trimmed),
            "dropped_history_turns": dropped_turns,
        }

    pairs = [("hybrid", "recent"), ("hybrid", "full"), ("full", "recent")]
    paired_wins = {
        f"{a}_minus_{b}": bootstrap_paired_diff_ci(win_by_mode_seed[a], win_by_mode_seed[b])
        for a, b in pairs
    }
    return {"by_mode": by_mode, "paired_wins": paired_wins}
