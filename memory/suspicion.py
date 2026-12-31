"""Private rule-based suspicion tracker isolated per player."""

from __future__ import annotations

from engine.models import PlayerView, Role

MIN_SUSPICION = 0
MAX_SUSPICION = 10
NEUTRAL_SUSPICION = 5


def _clamp(value: int) -> int:
    return max(MIN_SUSPICION, min(MAX_SUSPICION, value))


class SuspicionTracker:
    """Tracks private `[0, 10]` suspicion scores strictly from each player's own view.

    Scores are never shared across players and never exposed before post-game reveal.
    """

    def __init__(self) -> None:
        self._scores: dict[str, dict[str, int]] = {}
        self._pinned: dict[str, set[str]] = {}
        self._confirmed_innocent: dict[str, set[str]] = {}
        self._processed_events: dict[str, set[int]] = {}

    def sync_from_view(self, view: PlayerView) -> None:
        owner = view.player_id
        scores = self._scores.setdefault(owner, {})
        pinned = self._pinned.setdefault(owner, set())
        innocents = self._confirmed_innocent.setdefault(owner, set())
        processed = self._processed_events.setdefault(owner, set())

        # Ensure every other known living player starts at neutral 5.
        for pid in view.living_players:
            if pid == owner:
                continue
            scores.setdefault(pid, NEUTRAL_SUSPICION)

        # Mafia teammates are never suspects for this mafia player.
        if view.role == Role.MAFIA:
            for mate in view.mafia_teammates:
                if mate == owner:
                    continue
                scores[mate] = MIN_SUSPICION
                pinned.add(mate)

        # First pass: apply own detective confirmations so later vote checks see them.
        for event in view.events:
            if not event.is_visible_to(owner):
                continue
            if event.action != "detective_result":
                continue
            if view.role != Role.DETECTIVE or event.visible_to != (owner,):
                continue
            if event.target is None or event.target == owner:
                continue
            if event.text == "mafia":
                scores[event.target] = MAX_SUSPICION
                pinned.add(event.target)
                innocents.discard(event.target)
            elif event.text == "not_mafia":
                scores[event.target] = MIN_SUSPICION
                pinned.add(event.target)
                innocents.add(event.target)
            processed.add(event.id)

        # Second pass: apply public voting rules deterministically once per event.
        for event in view.events:
            if event.id in processed or not event.is_visible_to(owner):
                continue
            processed.add(event.id)
            if event.action != "vote" or event.target is None:
                continue
            voter = event.actor
            if voter == owner:
                continue
            scores.setdefault(voter, NEUTRAL_SUSPICION)
            if voter in pinned:
                continue
            if event.target == owner:
                scores[voter] = _clamp(scores[voter] + 1)
            elif event.target in innocents:
                scores[voter] = _clamp(scores[voter] + 1)

    def scores_for(
        self, player_id: str, living_players: tuple[str, ...]
    ) -> dict[str, int]:
        owner_scores = self._scores.get(player_id, {})
        return {
            pid: owner_scores.get(pid, NEUTRAL_SUSPICION)
            for pid in living_players
            if pid != player_id
        }

    def all_scores_snapshot(self) -> dict[str, dict[str, int]]:
        """Post-game / audit snapshot of all players' private suspicion tables."""
        return {owner: dict(scores) for owner, scores in self._scores.items()}

    def format_private_notes(
        self, player_id: str, living_players: tuple[str, ...]
    ) -> str:
        scores = self.scores_for(player_id, living_players)
        if not scores:
            return ""
        items = ", ".join(f"{pid}={score}" for pid, score in scores.items())
        return f"Your private suspicion notes (0=trusted, 10=suspect): {items}"
