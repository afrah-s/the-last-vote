"""JSON serialization for finished games.

WARNING: Saved game files contain hidden information (all role assignments,
private events, and engine-only events). They are strictly for evaluation and
replay and must never be passed to a player.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

from .models import (
    Event,
    GameResult,
    Phase,
    Role,
    SETUPS,
    VALID_WINNERS,
    make_player_ids,
)

_REQUIRED_RESULT_KEYS = {
    "seed",
    "player_count",
    "roles",
    "winner",
    "days_played",
    "living_players",
    "events",
}
_REQUIRED_EVENT_KEYS = {
    "id",
    "day",
    "phase",
    "actor",
    "action",
    "target",
    "text",
    "visible_to",
}


def game_result_to_dict(result: GameResult) -> dict[str, Any]:
    """Convert a finished GameResult into a JSON-serializable dict.

    Contains hidden information; for evaluation and replay only.
    """
    return {
        "seed": result.seed,
        "player_count": result.player_count,
        "roles": {pid: result.roles[pid].value for pid in result.roles},
        "winner": result.winner,
        "days_played": result.days_played,
        "living_players": list(result.living_players),
        "events": [
            {
                "id": event.id,
                "day": event.day,
                "phase": event.phase.value,
                "actor": event.actor,
                "action": event.action,
                "target": event.target,
                "text": event.text,
                "visible_to": (
                    None if event.visible_to is None else list(event.visible_to)
                ),
            }
            for event in result.events
        ],
    }


def _require_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Field {field!r} must be an integer, got {value!r}.")
    return value


def _require_str(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Field {field!r} must be a string, got {value!r}.")
    return value


def game_result_from_dict(data: Mapping[str, Any]) -> GameResult:
    """Validate and reconstruct a GameResult from a decoded JSON mapping."""
    if not isinstance(data, Mapping):
        raise ValueError("Saved game JSON must be an object.")
    missing = _REQUIRED_RESULT_KEYS - set(data.keys())
    if missing:
        raise ValueError(f"Saved game missing required keys: {sorted(missing)}.")

    seed = _require_int(data["seed"], "seed")
    player_count = _require_int(data["player_count"], "player_count")
    expected_ids = make_player_ids(player_count)

    raw_roles = data["roles"]
    if not isinstance(raw_roles, Mapping):
        raise ValueError("Field 'roles' must be an object.")
    if set(raw_roles.keys()) != set(expected_ids):
        raise ValueError(
            f"Field 'roles' keys must match {list(expected_ids)!r}."
        )
    roles = {
        pid: Role(_require_str(raw_roles[pid], f"roles.{pid}"))
        for pid in expected_ids
    }
    if Counter(roles.values()) != Counter(SETUPS[player_count]):
        raise ValueError(
            f"Role counts do not match the {player_count}-player setup."
        )

    winner = _require_str(data["winner"], "winner")
    if winner not in VALID_WINNERS:
        raise ValueError(
            f"Field 'winner' must be one of {VALID_WINNERS!r}, got {winner!r}."
        )

    days_played = _require_int(data["days_played"], "days_played")
    if days_played < 1:
        raise ValueError(f"Field 'days_played' must be >= 1, got {days_played!r}.")

    raw_living = data["living_players"]
    if not isinstance(raw_living, list):
        raise ValueError("Field 'living_players' must be a list.")
    living_players = tuple(
        _require_str(pid, "living_players[]") for pid in raw_living
    )
    if any(pid not in roles for pid in living_players) or len(set(living_players)) != len(
        living_players
    ):
        raise ValueError("Field 'living_players' contains invalid or duplicate IDs.")

    raw_events = data["events"]
    if not isinstance(raw_events, list):
        raise ValueError("Field 'events' must be a list.")
    events: list[Event] = []
    for index, raw_event in enumerate(raw_events):
        if not isinstance(raw_event, Mapping):
            raise ValueError(f"Event {index} must be an object.")
        event_missing = _REQUIRED_EVENT_KEYS - set(raw_event.keys())
        if event_missing:
            raise ValueError(
                f"Event {index} missing required keys: {sorted(event_missing)}."
            )
        raw_target = raw_event["target"]
        if raw_target is not None and not isinstance(raw_target, str):
            raise ValueError(f"Event {index} field 'target' must be str or null.")
        raw_visible_to = raw_event["visible_to"]
        if raw_visible_to is None:
            visible_to: tuple[str, ...] | None = None
        elif isinstance(raw_visible_to, list):
            visible_to = tuple(
                _require_str(pid, f"events[{index}].visible_to[]")
                for pid in raw_visible_to
            )
        else:
            raise ValueError(
                f"Event {index} field 'visible_to' must be a list of strings or null."
            )
        events.append(
            Event(
                id=_require_int(raw_event["id"], f"events[{index}].id"),
                day=_require_int(raw_event["day"], f"events[{index}].day"),
                phase=Phase(_require_str(raw_event["phase"], f"events[{index}].phase")),
                actor=_require_str(raw_event["actor"], f"events[{index}].actor"),
                action=_require_str(raw_event["action"], f"events[{index}].action"),
                target=raw_target,
                text=_require_str(raw_event["text"], f"events[{index}].text"),
                visible_to=visible_to,
            )
        )

    return GameResult(
        seed=seed,
        player_count=player_count,
        roles=roles,
        events=tuple(events),
        winner=winner,
        days_played=days_played,
        living_players=living_players,
    )


def save_game(result: GameResult, path: str | Path) -> Path:
    """Save a finished game (including hidden info) as UTF-8 JSON.

    For evaluation and replay only; never pass the saved file to a player.
    """
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    payload = game_result_to_dict(result)
    target_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target_path


def load_game(path: str | Path) -> GameResult:
    """Load a finished game saved with `save_game`.

    Contains hidden information; for evaluation and replay only.
    """
    source_path = Path(path)
    data = json.loads(source_path.read_text(encoding="utf-8"))
    return game_result_from_dict(data)
