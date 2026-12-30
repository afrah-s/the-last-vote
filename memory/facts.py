"""SQLite exact-fact store strictly partitioned per player."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import sqlite3

from engine.models import Event, Phase, PlayerView, Role

_FACT_ACTIONS: frozenset[str] = frozenset(
    {
        "vote",
        "eliminate",
        "no_elimination",
        "mafia_kill",
        "mafia_target",
        "detective_result",
    }
)


class SQLiteFactStore:
    """Stores exact game facts visible to each player in SQLite.

    Every row is keyed by `(owner_id, event_id)` and queries strictly filter by
    `owner_id`, preventing any player from reading another player's private facts.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS facts (
                owner_id TEXT NOT NULL,
                event_id INTEGER NOT NULL,
                day INTEGER NOT NULL,
                phase TEXT NOT NULL,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                target TEXT,
                text TEXT NOT NULL,
                PRIMARY KEY (owner_id, event_id)
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def sync_from_view(self, view: PlayerView) -> int:
        """Insert newly visible exact-fact events for `view.player_id`."""
        owner = view.player_id
        rows: list[tuple[str, int, int, str, str, str, str | None, str]] = []
        for event in view.events:
            if not event.is_visible_to(owner):
                continue
            if event.action not in _FACT_ACTIONS:
                continue
            if event.action == "mafia_target" and view.role != Role.MAFIA:
                continue
            if event.action == "detective_result" and view.role != Role.DETECTIVE:
                continue
            rows.append(
                (
                    owner,
                    event.id,
                    event.day,
                    event.phase.value,
                    event.actor,
                    event.action,
                    event.target,
                    event.text,
                )
            )
        if not rows:
            return 0
        before = self._conn.total_changes
        self._conn.executemany(
            """
            INSERT OR IGNORE INTO facts
                (owner_id, event_id, day, phase, actor, action, target, text)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._conn.commit()
        return self._conn.total_changes - before

    def get_facts(self, owner_id: str) -> list[Event]:
        """Return all stored fact events strictly owned by `owner_id`."""
        cursor = self._conn.execute(
            """
            SELECT event_id, day, phase, actor, action, target, text
            FROM facts
            WHERE owner_id = ?
            ORDER BY event_id ASC
            """,
            (owner_id,),
        )
        events: list[Event] = []
        for event_id, day, phase, actor, action, target, text in cursor.fetchall():
            visible_to: tuple[str, ...] | None
            if action in {"mafia_target", "detective_result"}:
                visible_to = (owner_id,)
            else:
                visible_to = None
            events.append(
                Event(
                    id=event_id,
                    day=day,
                    phase=Phase(phase),
                    actor=actor,
                    action=action,
                    target=target,
                    text=text,
                    visible_to=visible_to,
                )
            )
        return events

    def summarize_facts(self, owner_id: str) -> list[str]:
        """Build compact deterministic SQL-derived summary lines for `owner_id`."""
        facts = self.get_facts(owner_id)
        if not facts:
            return []

        votes_by_day: dict[int, list[str]] = defaultdict(list)
        tallies_by_day: dict[int, Counter[str]] = defaultdict(Counter)
        deaths: list[str] = []
        ties: list[str] = []
        checks: list[str] = []
        mafia_targets: list[str] = []

        for event in facts:
            if event.action == "vote" and event.target is not None:
                votes_by_day[event.day].append(f"{event.actor}->{event.target}")
                tallies_by_day[event.day][event.target] += 1
            elif event.action == "eliminate" and event.target is not None:
                deaths.append(f"{event.target} (Day {event.day} vote)")
            elif event.action == "mafia_kill" and event.target is not None:
                deaths.append(f"{event.target} (Night {event.day} kill)")
            elif event.action == "no_elimination":
                ties.append(f"Day {event.day} tie (no elimination)")
            elif event.action == "detective_result" and event.target is not None:
                checks.append(f"{event.target} is {event.text} (Night {event.day})")
            elif event.action == "mafia_target" and event.target is not None:
                mafia_targets.append(
                    f"Night {event.day} {event.actor}->{event.target}"
                )

        lines: list[str] = []
        for day in sorted(votes_by_day):
            tally_str = ", ".join(
                f"{pid}:{count}"
                for pid, count in sorted(
                    tallies_by_day[day].items(), key=lambda item: (-item[1], item[0])
                )
            )
            lines.append(
                f"SQL Day {day} votes: {', '.join(votes_by_day[day])} | tally: {tally_str}"
            )
        if ties:
            lines.append(f"SQL ties: {'; '.join(ties)}")
        if deaths:
            lines.append(f"SQL deaths: {', '.join(deaths)}")
        if checks:
            lines.append(f"SQL your detective checks: {', '.join(checks)}")
        if mafia_targets:
            lines.append(f"SQL mafia private targets: {', '.join(mafia_targets)}")
        return lines
