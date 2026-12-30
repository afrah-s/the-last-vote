"""Run a single seeded game of The Last Vote and print the full transcript.

NOTE: The printed transcript includes hidden information (roles, private events,
and engine-only events) for debugging and replay inspection.
"""

from __future__ import annotations

import argparse

from engine import GameEngine
from engine.models import Event


def _format_visibility(event: Event) -> str:
    if event.visible_to is None:
        return "public"
    if not event.visible_to:
        return "engine-only"
    return f"visible: {', '.join(event.visible_to)}"


def _format_event(event: Event) -> str:
    target = f" -> {event.target}" if event.target is not None else ""
    text = f" | {event.text}" if event.text else ""
    return (
        f"#{event.id:03d} Day {event.day} {event.phase.value.upper():5s} "
        f"{event.actor}: {event.action}{target}{text} [{_format_visibility(event)}]"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Play one random Mafia game.")
    parser.add_argument(
        "--players",
        type=int,
        choices=(5, 7),
        default=5,
        help="Number of players (5 or 7).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Random seed for the game.",
    )
    args = parser.parse_args(argv)

    result = GameEngine(args.players, args.seed).run()

    print(f"The Last Vote | Players: {result.player_count} | Seed: {result.seed}")
    print("Roles (post-game reveal):")
    for pid, role in result.roles.items():
        print(f"  {pid}: {role.value}")
    print()
    print("Events:")
    for event in result.events:
        print(f"  {_format_event(event)}")
    print()
    survivors = ", ".join(result.living_players) if result.living_players else "none"
    print(
        f"Result: {result.winner} | Days played: {result.days_played} | "
        f"Living: {survivors}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
