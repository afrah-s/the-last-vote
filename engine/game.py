"""Authoritative game engine for The Last Vote."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
import random

from .models import (
    Event,
    GameResult,
    Phase,
    PlayerView,
    Role,
    SETUPS,
    make_player_ids,
)
from .player import FALLBACK_SPEECH_LINES, Player, RandomPlayer

ENGINE_ACTOR = "engine"
DEFAULT_MAX_DAYS = 20
PUBLIC: None = None
ENGINE_ONLY: tuple[str, ...] = ()


class GameEngine:
    """Runs a single seeded Mafia game and enforces all rules."""

    def __init__(
        self,
        player_count: int,
        seed: int,
        players: Mapping[str, Player] | None = None,
        max_days: int = DEFAULT_MAX_DAYS,
        on_event: Callable[[Event], None] | None = None,
    ) -> None:
        self._player_ids = make_player_ids(player_count)
        if isinstance(max_days, bool) or not isinstance(max_days, int) or max_days < 1:
            raise ValueError(f"max_days must be a positive integer, got {max_days!r}.")

        self.player_count = player_count
        self.seed = seed
        self.max_days = max_days
        self._rng = random.Random(seed)

        shuffled_roles = list(SETUPS[player_count])
        self._rng.shuffle(shuffled_roles)
        self._roles: dict[str, Role] = dict(
            zip(self._player_ids, shuffled_roles, strict=True)
        )

        if players is None:
            self._players: dict[str, Player] = {
                pid: RandomPlayer(random.Random(self._rng.getrandbits(64)))
                for pid in self._player_ids
            }
        else:
            if set(players.keys()) != set(self._player_ids):
                raise ValueError(
                    f"players keys must exactly match {list(self._player_ids)!r}."
                )
            self._players = {pid: players[pid] for pid in self._player_ids}

        self._alive: list[str] = list(self._player_ids)
        self._events: list[Event] = []
        self._next_event_id = 1
        self._finished = False
        self._on_event = on_event

    @property
    def player_ids(self) -> tuple[str, ...]:
        return self._player_ids

    @property
    def living_players(self) -> tuple[str, ...]:
        return tuple(self._alive)

    @property
    def roles(self) -> dict[str, Role]:
        """Return a copy of role assignments (engine/eval use only)."""
        return dict(self._roles)

    @property
    def events(self) -> tuple[Event, ...]:
        return tuple(self._events)

    def build_view(
        self,
        player_id: str,
        day: int,
        phase: Phase,
        *,
        living_snapshot: tuple[str, ...] | None = None,
        event_limit: int | None = None,
    ) -> PlayerView:
        """Build an immutable view containing only what `player_id` may know."""
        if player_id not in self._roles:
            raise ValueError(f"Unknown player ID: {player_id!r}.")

        role = self._roles[player_id]
        living = self.living_players if living_snapshot is None else living_snapshot
        source_events = (
            self._events if event_limit is None else self._events[:event_limit]
        )
        visible_events = tuple(
            event for event in source_events if event.is_visible_to(player_id)
        )
        mafia_teammates = (
            tuple(
                pid
                for pid in self._player_ids
                if self._roles[pid] == Role.MAFIA and pid != player_id
            )
            if role == Role.MAFIA
            else ()
        )

        return PlayerView(
            player_id=player_id,
            role=role,
            day=day,
            phase=phase,
            living_players=living,
            mafia_teammates=mafia_teammates,
            events=visible_events,
        )

    def validate_action(
        self,
        actor: str,
        action: str,
        value: object,
        *,
        living_snapshot: tuple[str, ...] | None = None,
    ) -> str | None:
        """Return `None` if the action is legal, or a reason string if rejected."""
        if actor not in self._roles:
            return "unknown actor"
        living = self.living_players if living_snapshot is None else living_snapshot
        if actor not in living:
            return "actor is dead"

        if action == "speak":
            if not isinstance(value, str) or not value.strip():
                return "speech must be a non-empty string"
            return None

        if action == "vote":
            if not isinstance(value, str):
                return "vote target must be a string"
            if value not in living:
                return "vote target is not a living player"
            if value == actor:
                return "player cannot vote for self"
            return None

        if action == "night_action":
            role = self._roles[actor]
            if role == Role.VILLAGER:
                return "villager has no night action"
            if not isinstance(value, str):
                return "night target must be a string"
            if value not in living:
                return "night target is not a living player"
            if role == Role.MAFIA and self._roles[value] == Role.MAFIA:
                return "mafia cannot target mafia"
            if role == Role.DETECTIVE and value == actor:
                return "detective cannot check self"
            return None

        return f"unknown action {action!r}"

    def _legal_targets(
        self, actor: str, action: str, living: tuple[str, ...]
    ) -> tuple[str, ...]:
        if action == "vote":
            return tuple(pid for pid in living if pid != actor)
        if action == "night_action":
            role = self._roles[actor]
            if role == Role.MAFIA:
                return tuple(pid for pid in living if self._roles[pid] != Role.MAFIA)
            if role == Role.DETECTIVE:
                return tuple(pid for pid in living if pid != actor)
        raise ValueError(f"No target list for actor {actor!r} and action {action!r}.")

    def _record_event(
        self,
        day: int,
        phase: Phase,
        actor: str,
        action: str,
        target: str | None,
        text: str,
        visible_to: tuple[str, ...] | None,
    ) -> Event:
        event = Event(
            id=self._next_event_id,
            day=day,
            phase=phase,
            actor=actor,
            action=action,
            target=target,
            text=text,
            visible_to=visible_to,
        )
        self._next_event_id += 1
        self._events.append(event)
        if self._on_event is not None:
            self._on_event(event)
        return event

    def _record_illegal(
        self,
        day: int,
        phase: Phase,
        actor: str,
        kind: str,
        bad_value: object,
        reason: str,
    ) -> None:
        target = (
            bad_value
            if kind != "speak" and isinstance(bad_value, str) and bad_value.strip()
            else None
        )
        self._record_event(
            day=day,
            phase=phase,
            actor=actor,
            action="illegal_action",
            target=target,
            text=f"{kind}: {reason} (got {bad_value!r})",
            visible_to=ENGINE_ONLY,
        )

    def _check_winner(self) -> str | None:
        living_mafia = sum(
            1 for pid in self._alive if self._roles[pid] == Role.MAFIA
        )
        living_others = len(self._alive) - living_mafia
        if living_mafia == 0:
            return "village"
        if living_mafia >= living_others:
            return "mafia"
        return None

    def _run_day(self, day: int) -> str | None:
        # Speak sequentially so later speakers can react to earlier speeches.
        for actor in tuple(self._alive):
            view = self.build_view(actor, day, Phase.DAY)
            raw_speech = self._players[actor].speak(view)
            reason = self.validate_action(actor, "speak", raw_speech)
            if reason is not None:
                self._record_illegal(day, Phase.DAY, actor, "speak", raw_speech, reason)
                speech = self._rng.choice(FALLBACK_SPEECH_LINES)
            else:
                assert isinstance(raw_speech, str)
                speech = raw_speech.strip()
            self._record_event(
                day=day,
                phase=Phase.DAY,
                actor=actor,
                action="speak",
                target=None,
                text=speech,
                visible_to=PUBLIC,
            )

        # Collect votes against the same pre-vote snapshot (simultaneous voting).
        living_snapshot = tuple(self._alive)
        event_limit = len(self._events)
        raw_votes: list[tuple[str, object]] = []
        for actor in living_snapshot:
            view = self.build_view(
                actor,
                day,
                Phase.DAY,
                living_snapshot=living_snapshot,
                event_limit=event_limit,
            )
            raw_votes.append((actor, self._players[actor].vote(view)))

        counts: Counter[str] = Counter()
        for actor, raw_target in raw_votes:
            reason = self.validate_action(
                actor, "vote", raw_target, living_snapshot=living_snapshot
            )
            if reason is not None:
                self._record_illegal(day, Phase.DAY, actor, "vote", raw_target, reason)
                final_target = self._rng.choice(
                    self._legal_targets(actor, "vote", living_snapshot)
                )
            else:
                assert isinstance(raw_target, str)
                final_target = raw_target
            counts[final_target] += 1
            self._record_event(
                day=day,
                phase=Phase.DAY,
                actor=actor,
                action="vote",
                target=final_target,
                text="",
                visible_to=PUBLIC,
            )

        max_votes = max(counts.values())
        leaders = [pid for pid in living_snapshot if counts.get(pid, 0) == max_votes]
        if len(leaders) == 1:
            eliminated = leaders[0]
            self._alive.remove(eliminated)
            self._record_event(
                day=day,
                phase=Phase.DAY,
                actor=ENGINE_ACTOR,
                action="eliminate",
                target=eliminated,
                text=f"{eliminated} was eliminated ({max_votes} votes).",
                visible_to=PUBLIC,
            )
        else:
            tied = ", ".join(leaders)
            self._record_event(
                day=day,
                phase=Phase.DAY,
                actor=ENGINE_ACTOR,
                action="no_elimination",
                target=None,
                text=f"Tie between {tied} ({max_votes} votes each); nobody eliminated.",
                visible_to=PUBLIC,
            )

        return self._check_winner()

    def _run_night(self, day: int) -> str | None:
        # Both mafia and detective act against the same pre-night snapshot.
        living_snapshot = tuple(self._alive)
        event_limit = len(self._events)
        living_mafia = tuple(
            pid for pid in living_snapshot if self._roles[pid] == Role.MAFIA
        )
        living_detectives = tuple(
            pid for pid in living_snapshot if self._roles[pid] == Role.DETECTIVE
        )

        raw_mafia_actions: list[tuple[str, object]] = []
        for actor in living_mafia:
            view = self.build_view(
                actor,
                day,
                Phase.NIGHT,
                living_snapshot=living_snapshot,
                event_limit=event_limit,
            )
            raw_mafia_actions.append((actor, self._players[actor].night_action(view)))

        raw_detective_actions: list[tuple[str, object]] = []
        for actor in living_detectives:
            view = self.build_view(
                actor,
                day,
                Phase.NIGHT,
                living_snapshot=living_snapshot,
                event_limit=event_limit,
            )
            raw_detective_actions.append(
                (actor, self._players[actor].night_action(view))
            )

        mafia_choices: list[str] = []
        for actor, raw_target in raw_mafia_actions:
            reason = self.validate_action(
                actor, "night_action", raw_target, living_snapshot=living_snapshot
            )
            if reason is not None:
                self._record_illegal(
                    day, Phase.NIGHT, actor, "night_action", raw_target, reason
                )
                final_target = self._rng.choice(
                    self._legal_targets(actor, "night_action", living_snapshot)
                )
            else:
                assert isinstance(raw_target, str)
                final_target = raw_target
            mafia_choices.append(final_target)
            self._record_event(
                day=day,
                phase=Phase.NIGHT,
                actor=actor,
                action="mafia_target",
                target=final_target,
                text="",
                visible_to=living_mafia,
            )

        if len(set(mafia_choices)) == 1:
            kill_target = mafia_choices[0]
        else:
            kill_target = self._rng.choice(mafia_choices)

        # Record detective check before applying the kill (both happen together).
        for actor, raw_target in raw_detective_actions:
            reason = self.validate_action(
                actor, "night_action", raw_target, living_snapshot=living_snapshot
            )
            if reason is not None:
                self._record_illegal(
                    day, Phase.NIGHT, actor, "night_action", raw_target, reason
                )
                check_target = self._rng.choice(
                    self._legal_targets(actor, "night_action", living_snapshot)
                )
            else:
                assert isinstance(raw_target, str)
                check_target = raw_target
            self._record_event(
                day=day,
                phase=Phase.NIGHT,
                actor=actor,
                action="detective_check",
                target=check_target,
                text="",
                visible_to=(actor,),
            )
            alignment = (
                "mafia" if self._roles[check_target] == Role.MAFIA else "not_mafia"
            )
            self._record_event(
                day=day,
                phase=Phase.NIGHT,
                actor=ENGINE_ACTOR,
                action="detective_result",
                target=check_target,
                text=alignment,
                visible_to=(actor,),
            )

        self._alive.remove(kill_target)
        self._record_event(
            day=day,
            phase=Phase.NIGHT,
            actor=ENGINE_ACTOR,
            action="mafia_kill",
            target=kill_target,
            text=f"{kill_target} was eliminated during the night.",
            visible_to=PUBLIC,
        )

        return self._check_winner()

    def run(self) -> GameResult:
        """Run the game to completion and return the full GameResult."""
        if self._finished:
            raise RuntimeError("Game has already finished.")
        self._finished = True

        for day in range(1, self.max_days + 1):
            winner = self._run_day(day)
            if winner is not None:
                self._record_event(
                    day=day,
                    phase=Phase.DAY,
                    actor=ENGINE_ACTOR,
                    action="game_over",
                    target=None,
                    text=winner,
                    visible_to=PUBLIC,
                )
                return GameResult(
                    seed=self.seed,
                    player_count=self.player_count,
                    roles=self.roles,
                    events=self.events,
                    winner=winner,
                    days_played=day,
                    living_players=self.living_players,
                )

            winner = self._run_night(day)
            if winner is not None:
                self._record_event(
                    day=day,
                    phase=Phase.NIGHT,
                    actor=ENGINE_ACTOR,
                    action="game_over",
                    target=None,
                    text=winner,
                    visible_to=PUBLIC,
                )
                return GameResult(
                    seed=self.seed,
                    player_count=self.player_count,
                    roles=self.roles,
                    events=self.events,
                    winner=winner,
                    days_played=day,
                    living_players=self.living_players,
                )

        self._record_event(
            day=self.max_days,
            phase=Phase.NIGHT,
            actor=ENGINE_ACTOR,
            action="game_over",
            target=None,
            text="draw",
            visible_to=PUBLIC,
        )
        return GameResult(
            seed=self.seed,
            player_count=self.player_count,
            roles=self.roles,
            events=self.events,
            winner="draw",
            days_played=self.max_days,
            living_players=self.living_players,
        )
