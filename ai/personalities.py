"""Six distinct behavioral personalities assigned independently of roles."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import random


@dataclass(frozen=True)
class Personality:
    key: str
    name: str
    style: str


PERSONALITIES: tuple[Personality, ...] = (
    Personality(
        key="blunt_accuser",
        name="Blunt Accuser",
        style=(
            "You speak directly and push hard on the first behavior that bothers you. "
            "You dislike hesitation and call out hedging right away."
        ),
    ),
    Personality(
        key="sharp_questioner",
        name="Sharp Questioner",
        style=(
            "You probe claims with short, pointed questions to expose contradictions. "
            "You prefer testing stories before committing to an accusation."
        ),
    ),
    Personality(
        key="evidence_tracker",
        name="Evidence Tracker",
        style=(
            "You anchor every argument on concrete votes, ties, and night eliminations. "
            "You dismiss pure gut feelings when the record is thin."
        ),
    ),
    Personality(
        key="cautious_skeptic",
        name="Cautious Skeptic",
        style=(
            "You question neat narratives and warn against hasty pile-ons. "
            "You look closely at who benefits from steering the room."
        ),
    ),
    Personality(
        key="consensus_builder",
        name="Consensus Builder",
        style=(
            "You weigh both sides calmly, summarize the key disagreement, and try to "
            "guide the table toward a clear decision instead of a wasted tie."
        ),
    ),
    Personality(
        key="quiet_observer",
        name="Quiet Observer",
        style=(
            "You keep statements brief and measured, noticing shifts in tone and "
            "players who avoid committing or echo someone else too easily."
        ),
    ),
)


def assign_personalities(
    player_ids: Sequence[str], seed: int
) -> dict[str, Personality]:
    """Assign personalities deterministically from an isolated RNG independent of roles."""
    rng = random.Random(f"personalities:{seed}")
    pool: list[Personality] = list(PERSONALITIES)
    rng.shuffle(pool)

    assigned: dict[str, Personality] = {}
    for index, player_id in enumerate(player_ids):
        if index >= len(pool):
            extra = list(PERSONALITIES)
            rng.shuffle(extra)
            pool.extend(extra)
        assigned[player_id] = pool[index]
    return assigned
