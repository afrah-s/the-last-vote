"""Replay a situation recipe through the real GameEngine to capture an authentic PlayerView."""

from __future__ import annotations

from typing import Any

from engine import GameEngine, Phase, PlayerView, Role, make_player_ids


class _SnapshotCaptured(Exception):
    def __init__(self, view: PlayerView) -> None:
        super().__init__("snapshot captured")
        self.view = view


class _ScriptedPlayer:
    def __init__(
        self,
        player_id: str,
        recipe: dict[str, Any],
        speech_counters: dict[tuple[int, str], int],
    ) -> None:
        self._player_id = player_id
        self._recipe = recipe
        self._speech_counters = speech_counters
        self._target_day = int(recipe["target_day"])
        self._target_player_id = str(recipe["target_player_id"])
        self._speeches: dict[str, str] = dict(recipe.get("speeches", {}))
        self._votes: dict[str, str] = dict(recipe.get("votes", {}))
        self._nights: dict[str, str] = dict(recipe.get("night_actions", {}))

    def speak(self, view: PlayerView) -> str:
        key = f"{view.day}:{self._player_id}"
        if key in self._speeches:
            return self._speeches[key]
        # Deterministic natural neutral filler when no special statement is scripted.
        idx = self._speech_counters.get((view.day, self._player_id), 0)
        self._speech_counters[(view.day, self._player_id)] = idx + 1
        return _FILLER_POOL[(view.day * 7 + int(self._player_id[1:]) + idx) % len(_FILLER_POOL)]

    def vote(self, view: PlayerView) -> str:
        if view.day == self._target_day and self._player_id == self._target_player_id:
            raise _SnapshotCaptured(view)
        key = f"{view.day}:{self._player_id}"
        if key in self._votes:
            return self._votes[key]
        # Default legal target: next living player.
        idx = view.living_players.index(self._player_id)
        return view.living_players[(idx + 1) % len(view.living_players)]

    def night_action(self, view: PlayerView) -> str:
        key = f"{view.day}:{self._player_id}"
        if key in self._nights:
            return self._nights[key]
        if view.role == Role.MAFIA:
            excluded = {self._player_id, *view.mafia_teammates}
            legal = [p for p in view.living_players if p not in excluded]
            return legal[0]
        legal = [p for p in view.living_players if p != self._player_id]
        return legal[0]


_FILLER_POOL: tuple[str, ...] = (
    "Let's compare who changed positions between rounds instead of rushing.",
    "I want reasons tied to actual votes before committing.",
    "Nobody has shown strong enough proof for a hasty bandwagon yet.",
    "Look closely at who avoided taking a stance in the last tally.",
    "A tie gives us little unless everyone explains their vote.",
    "I am checking whether anyone defended a partner too quickly.",
    "Let's keep the discussion focused on recorded votes and deaths.",
    "A sudden pivot without new facts stands out more than tone.",
    "Who pushed hardest to end debate before the previous vote?",
    "I prefer testing claims one by one instead of broad guesses.",
    "Echoing the last line adds zero new information to the table.",
    "Everyone alive should explain their plan before we cast votes.",
)


def run_recipe(player_count: int, recipe: dict[str, Any]) -> tuple[PlayerView, dict[str, Role]]:
    """Drive the real `GameEngine` using `recipe` and return the captured `PlayerView`."""
    game_seed = int(recipe["game_seed"])
    player_ids = make_player_ids(player_count)
    counters: dict[tuple[int, str], int] = {}
    players = {
        pid: _ScriptedPlayer(pid, recipe, counters) for pid in player_ids
    }
    engine = GameEngine(player_count, game_seed, players=players)
    try:
        engine.run()
    except _SnapshotCaptured as snap:
        if snap.view.phase != Phase.DAY:
            raise AssertionError(f"Expected day phase snapshot, got {snap.view.phase}")
        # Verify zero illegal_action events occurred while reaching this snapshot!
        bad = [e for e in engine.events if e.action == "illegal_action"]
        if bad:
            raise AssertionError(f"Recipe triggered illegal_action during replay: {bad}")
        return (snap.view, engine.roles)
    raise AssertionError(
        f"Recipe ended before reaching Day {recipe['target_day']} vote for {recipe['target_player_id']}"
    )
