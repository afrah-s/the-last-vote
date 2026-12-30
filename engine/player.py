"""Player interface and random baseline player."""

from __future__ import annotations

import random
from typing import Protocol

from .models import PlayerView, Role

FALLBACK_SPEECH_LINES: tuple[str, ...] = (
    "I am paying close attention to how everyone votes.",
    "Let's hear from everyone before jumping to conclusions.",
    "Something feels off, but I am not sure who yet.",
    "I am trying to figure out who we can trust.",
    "Watch who defends whom today.",
)


class Player(Protocol):
    """Uniform player interface so models can replace RandomPlayer later."""

    def speak(self, view: PlayerView) -> str:
        ...

    def vote(self, view: PlayerView) -> str:
        ...

    def night_action(self, view: PlayerView) -> str:
        ...


class RandomPlayer:
    """Fake player that chooses legal actions uniformly using a seeded RNG."""

    def __init__(self, rng: random.Random) -> None:
        self._rng = rng

    def speak(self, view: PlayerView) -> str:
        return self._rng.choice(FALLBACK_SPEECH_LINES)

    def vote(self, view: PlayerView) -> str:
        legal_targets = tuple(
            pid for pid in view.living_players if pid != view.player_id
        )
        return self._rng.choice(legal_targets)

    def night_action(self, view: PlayerView) -> str:
        if view.role == Role.MAFIA:
            excluded = {view.player_id, *view.mafia_teammates}
            legal_targets = tuple(
                pid for pid in view.living_players if pid not in excluded
            )
            return self._rng.choice(legal_targets)
        if view.role == Role.DETECTIVE:
            legal_targets = tuple(
                pid for pid in view.living_players if pid != view.player_id
            )
            return self._rng.choice(legal_targets)
        raise ValueError(f"Role {view.role!r} has no night action.")
