"""Loader and validator for saved evaluation situations."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from engine.models import Event, Phase, PlayerView, Role, SETUPS, make_player_ids
from memory.manager import DEFAULT_RECENT_CHAT_LIMIT

DEFAULT_SITUATIONS_PATH = Path(__file__).resolve().parent / "situations.json"
DEFAULT_ANSWER_KEY_PATH = Path(__file__).resolve().parent / "ANSWER_KEY.md"
_FORBIDDEN_ACTIONS: frozenset[str] = frozenset({"illegal_action", "game_over"})


@dataclass(frozen=True)
class Situation:
    """One saved single-player game snapshot produced by GameEngine."""

    id: str
    title: str
    player_count: int
    player_id: str
    role: Role
    day: int
    phase: Phase
    living_players: tuple[str, ...]
    mafia_teammates: tuple[str, ...]
    events: tuple[Event, ...]
    needed_event_ids: tuple[int, ...]
    recall_question: str
    recall_answer: str
    recall_answer_type: str
    reasonable_vote_targets: tuple[str, ...]
    vote_justification: str
    vote_depends_on_older_chat: bool
    history_kind: str
    speech_count: int
    needed_fact_older_than_recent: bool
    recipe: dict[str, Any]

    def to_player_view(self) -> PlayerView:
        return PlayerView(
            player_id=self.player_id,
            role=self.role,
            day=self.day,
            phase=self.phase,
            living_players=self.living_players,
            mafia_teammates=self.mafia_teammates,
            events=self.events,
        )

    @property
    def legal_vote_targets(self) -> tuple[str, ...]:
        return tuple(pid for pid in self.living_players if pid != self.player_id)


def _parse_event(raw: dict[str, Any]) -> Event:
    visible_raw = raw.get("visible_to")
    visible_to: tuple[str, ...] | None = (
        None if visible_raw is None else tuple(str(x) for x in visible_raw)
    )
    return Event(
        id=int(raw["id"]),
        day=int(raw["day"]),
        phase=Phase(str(raw["phase"])),
        actor=str(raw["actor"]),
        action=str(raw["action"]),
        target=None if raw.get("target") is None else str(raw["target"]),
        text=str(raw.get("text", "")),
        visible_to=visible_to,
    )


def validate_situation(
    raw: dict[str, Any], recent_chat_limit: int = DEFAULT_RECENT_CHAT_LIMIT
) -> Situation:
    """Parse and strictly validate a situation dict against visibility and legality."""
    sid = str(raw["id"])
    player_count = int(raw["player_count"])
    if player_count not in SETUPS:
        raise ValueError(f"{sid}: invalid player_count {player_count!r}")
    all_ids = make_player_ids(player_count)

    player_id = str(raw["player_id"])
    if player_id not in all_ids:
        raise ValueError(f"{sid}: player_id {player_id!r} not in {all_ids}")

    role = Role(str(raw["role"]))
    day = int(raw["day"])
    phase = Phase(str(raw["phase"]))
    if phase != Phase.DAY:
        raise ValueError(f"{sid}: replay situations must be in day phase, got {phase}")

    living = tuple(str(p) for p in raw["living_players"])
    if player_id not in living:
        raise ValueError(f"{sid}: acting player {player_id} is not in living_players")
    if len(living) != len(set(living)) or not set(living).issubset(all_ids):
        raise ValueError(f"{sid}: invalid living_players {living!r}")

    teammates = tuple(str(p) for p in raw.get("mafia_teammates", ()))
    if role != Role.MAFIA and teammates:
        raise ValueError(f"{sid}: non-mafia player cannot have mafia_teammates")
    if player_id in teammates or not set(teammates).issubset(all_ids):
        raise ValueError(f"{sid}: invalid mafia_teammates {teammates!r}")

    events = tuple(_parse_event(item) for item in raw["events"])
    event_by_id = {e.id: e for e in events}
    # Note: engine event IDs may have gaps because hidden events (other players'
    # private checks, mafia targets, illegal_action) are filtered out of PlayerView!
    event_ids = [e.id for e in events]
    if event_ids != sorted(set(event_ids)) or any(eid < 1 for eid in event_ids):
        raise ValueError(f"{sid}: event IDs must be strictly ascending positive integers")

    for event in events:
        if event.action in _FORBIDDEN_ACTIONS:
            raise ValueError(f"{sid}: forbidden action {event.action!r} in event {event.id}")
        if not event.is_visible_to(player_id):
            raise ValueError(
                f"{sid}: event {event.id} ({event.action}) is not visible to {player_id}"
            )
        if event.action in {"detective_check", "detective_result"} and role != Role.DETECTIVE:
            raise ValueError(f"{sid}: non-detective sees {event.action} event {event.id}")
        if event.action in {"detective_check", "detective_result"} and event.visible_to != (player_id,):
            raise ValueError(f"{sid}: {event.action} event {event.id} has wrong visible_to")
        if event.action == "mafia_target" and role != Role.MAFIA:
            raise ValueError(f"{sid}: non-mafia sees mafia_target event {event.id}")

    legal_targets = tuple(pid for pid in living if pid != player_id)
    reasonable = tuple(str(p) for p in raw.get("reasonable_vote_targets", ()))
    if role == Role.MAFIA and reasonable:
        raise ValueError(f"{sid}: mafia situations must skip vote scoring (empty target set)")
    if len(reasonable) != len(set(reasonable)):
        raise ValueError(f"{sid}: duplicate target in reasonable_vote_targets")
    for target in reasonable:
        if target not in legal_targets:
            raise ValueError(
                f"{sid}: reasonable target {target!r} is not legal for {player_id} ({legal_targets})"
            )

    needed_ids = tuple(int(eid) for eid in raw["needed_event_ids"])
    if not needed_ids:
        raise ValueError(f"{sid}: needed_event_ids must be non-empty")
    for eid in needed_ids:
        if eid not in event_by_id:
            raise ValueError(f"{sid}: needed_event_id {eid} not found in events")

    recall_answer = str(raw["recall_answer"]).strip()
    if not recall_answer:
        raise ValueError(f"{sid}: recall_answer must be non-empty")

    speeches = [e for e in events if e.action == "speak"]
    recent_speech_ids = (
        {e.id for e in speeches[-recent_chat_limit:]} if recent_chat_limit > 0 else set()
    )
    older_than_recent = any(
        event_by_id[eid].action == "speak" and eid not in recent_speech_ids
        for eid in needed_ids
    )
    history_kind = "short" if len(speeches) <= recent_chat_limit else "long"
    recipe = raw.get("recipe")
    if not isinstance(recipe, dict):
        raise ValueError(f"{sid}: missing GameEngine replay recipe")

    return Situation(
        id=sid,
        title=str(raw["title"]),
        player_count=player_count,
        player_id=player_id,
        role=role,
        day=day,
        phase=phase,
        living_players=living,
        mafia_teammates=teammates,
        events=events,
        needed_event_ids=needed_ids,
        recall_question=str(raw["recall_question"]),
        recall_answer=recall_answer,
        recall_answer_type=str(raw.get("recall_answer_type", "player_id")),
        reasonable_vote_targets=reasonable,
        vote_justification=str(raw["vote_justification"]),
        vote_depends_on_older_chat=bool(raw.get("vote_depends_on_older_chat", False)),
        history_kind=history_kind,
        speech_count=len(speeches),
        needed_fact_older_than_recent=older_than_recent,
        recipe=dict(recipe),
    )


def load_situations(
    path: Path = DEFAULT_SITUATIONS_PATH,
    *,
    recent_chat_limit: int = DEFAULT_RECENT_CHAT_LIMIT,
) -> list[Situation]:
    """Load and validate all saved evaluation situations."""
    raw_data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, list):
        raise ValueError("situations.json must contain a JSON array")
    situations = [
        validate_situation(item, recent_chat_limit=recent_chat_limit)
        for item in raw_data
    ]
    ids = [s.id for s in situations]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate situation IDs found")
    return situations


def render_answer_key(situations: list[Situation]) -> str:
    """Render a human-readable answer key for owner review before running models."""
    total = len(situations)
    older_count = sum(1 for s in situations if s.needed_fact_older_than_recent)
    short_count = sum(1 for s in situations if s.history_kind == "short")
    long_count = sum(1 for s in situations if s.history_kind == "long")
    n5 = sum(1 for s in situations if s.player_count == 5)
    n7 = sum(1 for s in situations if s.player_count == 7)
    role_counts = {r.value: sum(1 for s in situations if s.role == r) for r in Role}
    scored_votes = sum(1 for s in situations if s.reasonable_vote_targets)
    old_chat_votes = sum(
        1 for s in situations if s.reasonable_vote_targets and s.vote_depends_on_older_chat
    )
    max_speeches = max((s.speech_count for s in situations), default=0)

    lines: list[str] = [
        "# Task 05 Saved Situations Answer Key",
        "",
        "Every situation is generated by replaying a scripted recipe through the real `GameEngine` (verified by `tests/test_eval.py`).",
        "All history lengths are strictly reachable in real 5-player and 7-player games (no synthetic overflow cases).",
        "Vote scoring is skipped for all mafia situations (teammate votes are reported from the full games instead).",
        "",
        "Please check every recall answer and reasonable-vote target set before any model run.",
        "",
        "## Coverage summary",
        f"- Total situations: **{total}** (5-player: {n5}, 7-player: {n7})",
        f"- Roles: villager={role_counts['villager']}, detective={role_counts['detective']}, mafia={role_counts['mafia']}",
        f"- History length: short (≤8 speeches)={short_count}, long (>8 speeches)={long_count}, max speeches={max_speeches}",
        f"- Needed chat fact older than last 8 speeches: **{older_count}/{total}** ({100.0 * older_count / total:.1f}%)",
        f"- Scored non-mafia votes: **{scored_votes}/{total}** (of which **{old_chat_votes}** depend on chat older than last 8 speeches; remaining {total - scored_votes} skipped)",
        "",
        "## Situations",
        "",
        "| ID | Setup (seed) | Seat (Role) | Living | Speeches | Recall >8 | Vote >8 | Recall question | Expected answer | Reasonable vote targets | Vote justification |",
        "| --- | --- | --- | --- | ---: | :---: | :---: | --- | --- | --- | --- |",
    ]
    for s in situations:
        older = "yes" if s.needed_fact_older_than_recent else "no"
        v_older = "yes" if (s.reasonable_vote_targets and s.vote_depends_on_older_chat) else "no"
        targets = ", ".join(s.reasonable_vote_targets) if s.reasonable_vote_targets else "(skip)"
        lines.append(
            f"| {s.id} | {s.player_count}p D{s.day} (s{s.recipe['game_seed']}) | "
            f"{s.player_id} ({s.role.value}) | {', '.join(s.living_players)} | "
            f"{s.speech_count} | {older} | {v_older} | "
            f"{s.recall_question} | `{s.recall_answer}` | {targets} | {s.vote_justification} |"
        )
    lines.append("")
    lines.append("## Needed event excerpts (for quick verification)")
    lines.append("")
    for s in situations:
        ev_map = {e.id: e for e in s.events}
        lines.append(f"- **{s.id}** ({s.title}) — {s.player_id} ({s.role.value}), seed `{s.recipe['game_seed']}`:")
        for eid in s.needed_event_ids:
            e = ev_map[eid]
            if e.action == "speak":
                lines.append(f"  - Event {e.id} [Day {e.day} speak] {e.actor}: \"{e.text}\"")
            elif e.action == "vote":
                lines.append(f"  - Event {e.id} [Day {e.day} vote] {e.actor} -> {e.target}")
            elif e.action == "detective_result":
                lines.append(f"  - Event {e.id} [Night {e.day} detective_result] {e.target} is {e.text}")
            elif e.action == "mafia_target":
                lines.append(f"  - Event {e.id} [Night {e.day} mafia_target] {e.actor} -> {e.target}")
            else:
                lines.append(f"  - Event {e.id} [{e.phase.value} {e.day} {e.action}] target={e.target} text={e.text!r}")
    lines.append("")
    return "\n".join(lines)
