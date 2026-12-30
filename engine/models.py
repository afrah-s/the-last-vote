"""Core data types and setup helpers for The Last Vote game engine."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import random


class Role(StrEnum):
    MAFIA = "mafia"
    DETECTIVE = "detective"
    VILLAGER = "villager"


class Phase(StrEnum):
    DAY = "day"
    NIGHT = "night"


VALID_WINNERS: tuple[str, ...] = ("village", "mafia", "draw")

SETUPS: dict[int, tuple[Role, ...]] = {
    5: (
        Role.MAFIA,
        Role.DETECTIVE,
        Role.VILLAGER,
        Role.VILLAGER,
        Role.VILLAGER,
    ),
    7: (
        Role.MAFIA,
        Role.MAFIA,
        Role.DETECTIVE,
        Role.VILLAGER,
        Role.VILLAGER,
        Role.VILLAGER,
        Role.VILLAGER,
    ),
}


@dataclass(frozen=True)
class Event:
    """Single logged game event.

    `visible_to` semantics:
    - `None`: public event visible to all players.
    - `()`: engine-only event visible to no player (audit/debug only).
    - `(player_id, ...)`: private event visible only to those players.
    """

    id: int
    day: int
    phase: Phase
    actor: str
    action: str
    target: str | None
    text: str
    visible_to: tuple[str, ...] | None

    def is_visible_to(self, player_id: str) -> bool:
        return self.visible_to is None or player_id in self.visible_to


@dataclass(frozen=True)
class PlayerView:
    """Immutable view passed to a player when requesting an action."""

    player_id: str
    role: Role
    day: int
    phase: Phase
    living_players: tuple[str, ...]
    mafia_teammates: tuple[str, ...]
    events: tuple[Event, ...]


@dataclass(frozen=True)
class GameResult:
    """Complete record of a finished game.

    Contains hidden information (all roles and private/engine-only events).
    For evaluation and replay only; never pass to a player.
    """

    seed: int
    player_count: int
    roles: dict[str, Role]
    events: tuple[Event, ...]
    winner: str
    days_played: int
    living_players: tuple[str, ...]


def make_player_ids(player_count: int) -> tuple[str, ...]:
    """Return deterministic player IDs for a supported player count."""
    if player_count not in SETUPS or isinstance(player_count, bool):
        supported = ", ".join(str(count) for count in sorted(SETUPS))
        raise ValueError(
            f"Unsupported player count {player_count!r}; expected one of: {supported}."
        )
    return tuple(f"P{index}" for index in range(1, player_count + 1))


def assign_roles(player_count: int, seed: int) -> dict[str, Role]:
    """Deterministically assign roles for a setup using an isolated seeded RNG."""
    player_ids = make_player_ids(player_count)
    rng = random.Random(seed)
    shuffled = list(SETUPS[player_count])
    rng.shuffle(shuffled)
    return dict(zip(player_ids, shuffled, strict=True))
