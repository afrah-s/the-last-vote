"""Tests for The Last Vote game engine."""

from __future__ import annotations

from collections import Counter
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import random
from typing import Callable

import pytest

from engine import (
    DEFAULT_MAX_DAYS,
    Event,
    GameEngine,
    GameResult,
    Phase,
    PlayerView,
    RandomPlayer,
    Role,
    SETUPS,
    assign_roles,
    game_result_from_dict,
    load_game,
    save_game,
)


class ScriptedPlayer:
    """Test player controlled via optional callbacks."""

    def __init__(
        self,
        *,
        on_speak: Callable[[PlayerView], object] | None = None,
        on_vote: Callable[[PlayerView], object] | None = None,
        on_night: Callable[[PlayerView], object] | None = None,
        rng_seed: int = 0,
    ) -> None:
        self._on_speak = on_speak
        self._on_vote = on_vote
        self._on_night = on_night
        self._fallback = RandomPlayer(random.Random(rng_seed))
        self.calls: list[tuple[str, int, Phase]] = []
        self.views: list[PlayerView] = []

    def speak(self, view: PlayerView) -> str:
        self.calls.append(("speak", view.day, view.phase))
        self.views.append(view)
        if self._on_speak is not None:
            return self._on_speak(view)  # type: ignore[return-value]
        return self._fallback.speak(view)

    def vote(self, view: PlayerView) -> str:
        self.calls.append(("vote", view.day, view.phase))
        self.views.append(view)
        if self._on_vote is not None:
            return self._on_vote(view)  # type: ignore[return-value]
        return self._fallback.vote(view)

    def night_action(self, view: PlayerView) -> str:
        self.calls.append(("night_action", view.day, view.phase))
        self.views.append(view)
        if self._on_night is not None:
            return self._on_night(view)  # type: ignore[return-value]
        return self._fallback.night_action(view)


def _make_spies(player_count: int, seed: int) -> dict[str, ScriptedPlayer]:
    return {
        f"P{index}": ScriptedPlayer(rng_seed=seed * 100 + index)
        for index in range(1, player_count + 1)
    }


def _death_lookup(events: tuple[Event, ...]) -> dict[str, tuple[int, Phase]]:
    deaths: dict[str, tuple[int, Phase]] = {}
    for event in events:
        if event.action in {"eliminate", "mafia_kill"}:
            assert event.target is not None
            assert event.target not in deaths
            deaths[event.target] = (event.day, event.phase)
    return deaths


def _assert_no_dead_actor(result: GameResult) -> None:
    deaths = _death_lookup(result.events)
    phase_order = {Phase.DAY: 0, Phase.NIGHT: 1}
    for event in result.events:
        if event.actor == "engine":
            continue
        death = deaths.get(event.actor)
        if death is None:
            continue
        death_day, death_phase = death
        # A player eliminated on Day D cannot act on Night D or later.
        # A player killed on Night N acted simultaneously before death applied,
        # so they cannot act on Day N+1 or later.
        if death_phase == Phase.DAY:
            assert (event.day, phase_order[event.phase]) < (
                death_day,
                phase_order[Phase.NIGHT],
            ), f"Dead player {event.actor} acted in {event}"
        else:
            assert event.day <= death_day, f"Dead player {event.actor} acted in {event}"


def _assert_result_invariants(result: GameResult) -> None:
    assert result.winner in {"village", "mafia", "draw"}
    assert [event.id for event in result.events] == list(range(1, len(result.events) + 1))
    assert result.events[-1].action == "game_over"
    assert result.events[-1].text == result.winner

    deaths = _death_lookup(result.events)
    expected_living = tuple(
        pid for pid in result.roles if pid not in deaths
    )
    assert result.living_players == expected_living
    assert Counter(result.roles.values()) == Counter(SETUPS[result.player_count])

    living_mafia = sum(
        1 for pid in result.living_players if result.roles[pid] == Role.MAFIA
    )
    living_others = len(result.living_players) - living_mafia
    if result.winner == "village":
        assert living_mafia == 0
    elif result.winner == "mafia":
        assert living_mafia >= living_others
    else:
        assert living_mafia > 0
        assert living_mafia < living_others

    _assert_no_dead_actor(result)


def _assert_view_privacy(
    view: PlayerView, roles: dict[str, Role]
) -> None:
    viewer = view.player_id
    role = roles[viewer]
    assert view.role == role
    assert isinstance(view.living_players, tuple)
    assert isinstance(view.mafia_teammates, tuple)
    assert isinstance(view.events, tuple)

    if role == Role.MAFIA:
        expected_teammates = {
            pid for pid, r in roles.items() if r == Role.MAFIA and pid != viewer
        }
        assert set(view.mafia_teammates) == expected_teammates
        assert viewer not in view.mafia_teammates
    else:
        assert view.mafia_teammates == ()

    for event in view.events:
        assert event.visible_to is None or viewer in event.visible_to
        assert event.action != "illegal_action"
        if event.action == "mafia_target":
            assert role == Role.MAFIA
        if event.action in {"detective_check", "detective_result"}:
            assert role == Role.DETECTIVE
            assert event.visible_to == (viewer,)
            if event.action == "detective_result":
                assert event.text in {"mafia", "not_mafia"}
        if event.action in {"eliminate", "mafia_kill"}:
            lowered = event.text.lower()
            for role_word in ("mafia", "detective", "villager"):
                assert role_word not in lowered


@pytest.mark.parametrize(
    ("player_count", "expected_counts"),
    [
        (5, {Role.MAFIA: 1, Role.DETECTIVE: 1, Role.VILLAGER: 3}),
        (7, {Role.MAFIA: 2, Role.DETECTIVE: 1, Role.VILLAGER: 4}),
    ],
)
def test_role_counts(player_count: int, expected_counts: dict[Role, int]) -> None:
    roles = assign_roles(player_count, seed=42)
    assert len(roles) == player_count
    assert Counter(roles.values()) == expected_counts

    result = GameEngine(player_count, seed=42).run()
    assert result.roles == roles
    assert Counter(result.roles.values()) == expected_counts


@pytest.mark.parametrize("bad_count", [0, 4, 6, 8, True])
def test_invalid_player_count_raises(bad_count: int) -> None:
    with pytest.raises(ValueError):
        GameEngine(bad_count, seed=1)


@pytest.mark.parametrize("bad_max_days", [0, -1, True])
def test_invalid_max_days_raises(bad_max_days: int) -> None:
    with pytest.raises(ValueError):
        GameEngine(5, seed=1, max_days=bad_max_days)


def test_mismatched_players_mapping_raises() -> None:
    with pytest.raises(ValueError):
        GameEngine(5, seed=1, players={"P1": ScriptedPlayer()})


def test_engine_cannot_run_twice() -> None:
    engine = GameEngine(5, seed=1)
    engine.run()
    with pytest.raises(RuntimeError):
        engine.run()


def test_dead_players_cannot_act() -> None:
    for player_count in (5, 7):
        for seed in range(15):
            spies = _make_spies(player_count, seed)
            result = GameEngine(player_count, seed=seed, players=spies).run()
            deaths = _death_lookup(result.events)
            phase_order = {Phase.DAY: 0, Phase.NIGHT: 1}

            for pid, spy in spies.items():
                death = deaths.get(pid)
                if death is None:
                    continue
                death_day, death_phase = death
                for action, call_day, call_phase in spy.calls:
                    if death_phase == Phase.DAY:
                        assert (call_day, phase_order[call_phase]) < (
                            death_day,
                            phase_order[Phase.NIGHT],
                        ), f"{pid} called for {action} after Day {death_day} elimination"
                    else:
                        assert call_day <= death_day, (
                            f"{pid} called for {action} after Night {death_day} kill"
                        )
            _assert_no_dead_actor(result)

    # Also check direct validation rejects a dead actor and villager night action.
    engine = GameEngine(5, seed=3)
    result = engine.run()
    dead_player = next(pid for pid in engine.player_ids if pid not in result.living_players)
    assert engine.validate_action(dead_player, "speak", "hello") == "actor is dead"
    assert engine.validate_action(dead_player, "vote", result.living_players[0]) == "actor is dead"
    assert (
        engine.validate_action(dead_player, "night_action", result.living_players[0])
        == "actor is dead"
    )
    living_villager = next(
        (pid for pid in result.living_players if result.roles[pid] == Role.VILLAGER),
        None,
    )
    if living_villager is not None:
        other = next(pid for pid in result.living_players if pid != living_villager)
        assert (
            engine.validate_action(living_villager, "night_action", other)
            == "villager has no night action"
        )


def test_day_vote_two_way_tie_eliminates_nobody() -> None:
    votes = {"P1": "P2", "P2": "P1", "P3": "P2", "P4": "P1", "P5": "P3"}
    players = {
        pid: ScriptedPlayer(on_vote=lambda view, t=target: t, rng_seed=idx)
        for idx, (pid, target) in enumerate(votes.items(), start=1)
    }
    result = GameEngine(5, seed=1, players=players, max_days=1).run()
    day1_outcomes = [
        e for e in result.events if e.day == 1 and e.phase == Phase.DAY and e.actor == "engine"
    ]
    assert len(day1_outcomes) == 1
    assert day1_outcomes[0].action == "no_elimination"
    assert day1_outcomes[0].target is None
    assert "P1" in day1_outcomes[0].text and "P2" in day1_outcomes[0].text
    assert result.events[-1].action == "game_over"
    # Everyone was still alive entering Night 1, so only the Night 1 kill died.
    assert len(result.living_players) == 4


def test_day_vote_three_way_or_all_way_tie_eliminates_nobody() -> None:
    # Cycle: each player receives exactly 1 vote.
    votes = {"P1": "P2", "P2": "P3", "P3": "P4", "P4": "P5", "P5": "P1"}
    players = {
        pid: ScriptedPlayer(on_vote=lambda view, t=target: t, rng_seed=idx)
        for idx, (pid, target) in enumerate(votes.items(), start=1)
    }
    result = GameEngine(5, seed=2, players=players, max_days=1).run()
    day1_no_elim = [
        e for e in result.events if e.day == 1 and e.action == "no_elimination"
    ]
    assert len(day1_no_elim) == 1
    assert len(result.living_players) == 4


def test_simultaneous_day_voting_hides_current_round_votes() -> None:
    spies = _make_spies(5, seed=7)
    GameEngine(5, seed=7, players=spies).run()
    # On Day 1 vote, every player sees the exact same event snapshot with 0 vote events.
    day1_vote_views = [
        view
        for spy in spies.values()
        for view, call in zip(spy.views, spy.calls, strict=True)
        if call == ("vote", 1, Phase.DAY)
    ]
    assert len(day1_vote_views) == 5
    first_events = day1_vote_views[0].events
    for view in day1_vote_views:
        assert view.events == first_events
        assert not any(e.action == "vote" and e.day == 1 for e in view.events)


def test_village_wins_5p_and_7p() -> None:
    # Everyone votes for a living mafia (test cheats only to script voting choices).
    roles_5 = assign_roles(5, seed=10)
    mafia_5 = next(pid for pid, role in roles_5.items() if role == Role.MAFIA)
    players_5 = {
        pid: ScriptedPlayer(
            on_vote=lambda view, m=mafia_5: (
                m if view.player_id != m else next(p for p in view.living_players if p != m)
            ),
            rng_seed=idx,
        )
        for idx, pid in enumerate(roles_5, start=1)
    }
    res_5 = GameEngine(5, seed=10, players=players_5).run()
    assert res_5.winner == "village"
    assert res_5.days_played == 1
    assert res_5.events[-1].phase == Phase.DAY
    _assert_result_invariants(res_5)

    roles_7 = assign_roles(7, seed=10)
    mafia_7 = [pid for pid, role in roles_7.items() if role == Role.MAFIA]

    def vote_out_mafia(view: PlayerView) -> str:
        for target in mafia_7:
            if target in view.living_players and target != view.player_id:
                return target
        return next(p for p in view.living_players if p != view.player_id)

    players_7 = {
        pid: ScriptedPlayer(on_vote=vote_out_mafia, rng_seed=idx)
        for idx, pid in enumerate(roles_7, start=1)
    }
    res_7 = GameEngine(7, seed=10, players=players_7).run()
    assert res_7.winner == "village"
    assert res_7.days_played == 2
    assert res_7.events[-1].phase == Phase.DAY
    _assert_result_invariants(res_7)


def test_mafia_wins_night_and_day_parity() -> None:
    # 5p: tie every day so nobody is voted out; mafia kills until 1 mafia vs 1 other on Night 3.
    tie_votes = {"P1": "P2", "P2": "P3", "P3": "P4", "P4": "P5", "P5": "P1"}

    def vote_cycle(view: PlayerView) -> str:
        preferred = tie_votes[view.player_id]
        if preferred in view.living_players and preferred != view.player_id:
            return preferred
        return next(p for p in view.living_players if p != view.player_id)

    players_night = {
        pid: ScriptedPlayer(on_vote=vote_cycle, rng_seed=idx)
        for idx, pid in enumerate(tie_votes, start=1)
    }
    res_night = GameEngine(5, seed=1, players=players_night).run()
    assert res_night.winner == "mafia"
    assert res_night.events[-1].phase == Phase.NIGHT
    assert len(res_night.living_players) == 2
    _assert_result_invariants(res_night)

    # 5p: non-mafia always vote out another non-mafia -> Day 2 reaches 1 mafia vs 1 other.
    roles_5 = assign_roles(5, seed=1)
    mafia_5 = next(pid for pid, role in roles_5.items() if role == Role.MAFIA)

    def vote_non_mafia(view: PlayerView) -> str:
        return next(
            p for p in view.living_players if p != mafia_5 and p != view.player_id
        )

    players_day = {
        pid: ScriptedPlayer(on_vote=vote_non_mafia, rng_seed=idx)
        for idx, pid in enumerate(roles_5, start=1)
    }
    res_day = GameEngine(5, seed=1, players=players_day).run()
    assert res_day.winner == "mafia"
    assert res_day.events[-1].phase == Phase.DAY
    assert len(res_day.living_players) == 2
    _assert_result_invariants(res_day)

    # 7p: non-mafia vote out a non-mafia on Day 1 -> 2M vs 4O -> Night 1 -> 2M vs 3O -> Day 2 -> 2M vs 2O.
    roles_7 = assign_roles(7, seed=4)
    mafia_7 = {pid for pid, role in roles_7.items() if role == Role.MAFIA}

    def vote_non_mafia_7(view: PlayerView) -> str:
        return next(
            p for p in view.living_players if p not in mafia_7 and p != view.player_id
        )

    players_7 = {
        pid: ScriptedPlayer(on_vote=vote_non_mafia_7, rng_seed=idx)
        for idx, pid in enumerate(roles_7, start=1)
    }
    res_7 = GameEngine(7, seed=4, players=players_7).run()
    assert res_7.winner == "mafia"
    assert res_7.events[-1].phase == Phase.DAY
    assert len(res_7.living_players) == 4
    _assert_result_invariants(res_7)


def test_draw_limit() -> None:
    assert DEFAULT_MAX_DAYS == 20
    assert GameEngine(5, seed=1).max_days == 20

    # With mandatory night kills and no doctor, 5p/7p games end before Day 20,
    # so test the draw branch by setting max_days=1 and max_days=2 with tied days.
    tie_votes = {"P1": "P2", "P2": "P3", "P3": "P4", "P4": "P5", "P5": "P1"}

    def vote_tie_or_first(view: PlayerView) -> str:
        preferred = tie_votes[view.player_id]
        if preferred in view.living_players and preferred != view.player_id:
            return preferred
        return next(p for p in view.living_players if p != view.player_id)

    for max_days in (1, 2):
        players = {
            pid: ScriptedPlayer(on_vote=vote_tie_or_first, rng_seed=idx)
            for idx, pid in enumerate(tie_votes, start=1)
        }
        result = GameEngine(5, seed=5, players=players, max_days=max_days).run()
        assert result.winner == "draw"
        assert result.days_played == max_days
        assert result.events[-1].day == max_days
        assert result.events[-1].phase == Phase.NIGHT
        _assert_result_invariants(result)


@pytest.mark.parametrize("player_count", [5, 7])
def test_same_seed_gives_same_game(player_count: int) -> None:
    first = GameEngine(player_count, seed=12345).run()
    second = GameEngine(player_count, seed=12345).run()
    assert first == second

    # Different seeds produce variation.
    distinct_roles = {
        tuple(assign_roles(player_count, seed=s).values()) for s in range(20)
    }
    assert len(distinct_roles) > 1


@pytest.mark.parametrize("player_count", [5, 7])
def test_no_hidden_information_in_player_views(player_count: int) -> None:
    for seed in range(10):
        spies = _make_spies(player_count, seed)
        result = GameEngine(player_count, seed=seed, players=spies).run()
        for spy in spies.values():
            for view in spy.views:
                _assert_view_privacy(view, result.roles)
                with pytest.raises(FrozenInstanceError):
                    view.day = 999  # type: ignore[misc]


def test_illegal_actions_rejected_logged_and_replaced() -> None:
    roles = assign_roles(7, seed=11)
    mafia = [pid for pid, r in roles.items() if r == Role.MAFIA]
    detective = next(pid for pid, r in roles.items() if r == Role.DETECTIVE)
    villager = next(pid for pid, r in roles.items() if r == Role.VILLAGER)

    def bad_speak(view: PlayerView) -> object:
        if view.day == 1 and view.player_id == villager:
            return "   "
        if view.day == 1 and view.player_id == detective:
            return 123
        return "Valid line."

    def bad_vote(view: PlayerView) -> object:
        if view.day == 1 and view.player_id == villager:
            return villager  # self-vote
        if view.day == 1 and view.player_id == detective:
            return "P99"  # unknown ID
        return next(p for p in view.living_players if p != view.player_id)

    def bad_night(view: PlayerView) -> object:
        if view.day == 1 and view.player_id == mafia[0]:
            return mafia[1]  # illegal: mafia targeting teammate
        if view.day == 1 and view.player_id == detective:
            return detective  # illegal: detective checking self
        if view.role == Role.MAFIA:
            return next(
                p
                for p in view.living_players
                if p != view.player_id and p not in view.mafia_teammates
            )
        return next(p for p in view.living_players if p != view.player_id)

    players = {
        pid: ScriptedPlayer(
            on_speak=bad_speak,
            on_vote=bad_vote,
            on_night=bad_night,
            rng_seed=idx,
        )
        for idx, pid in enumerate(roles, start=1)
    }
    # Use a tied Day 1 vote so Night 1 definitely runs with both mafia and detective alive.
    tie_targets = ["P2", "P3", "P4", "P5", "P6", "P7", "P1"]
    vote_map = dict(zip(roles.keys(), tie_targets, strict=True))

    def tied_or_bad_vote(view: PlayerView) -> object:
        if view.day == 1 and view.player_id == villager:
            return villager
        if view.day == 1 and view.player_id == detective:
            return "P99"
        preferred = vote_map[view.player_id]
        return preferred if preferred in view.living_players else next(
            p for p in view.living_players if p != view.player_id
        )

    players = {
        pid: ScriptedPlayer(
            on_speak=bad_speak,
            on_vote=tied_or_bad_vote,
            on_night=bad_night,
            rng_seed=idx,
        )
        for idx, pid in enumerate(roles, start=1)
    }
    result = GameEngine(7, seed=11, players=players, max_days=1).run()
    _assert_result_invariants(result)

    illegal_events = [e for e in result.events if e.action == "illegal_action"]
    # Two bad speeches + two bad votes + one bad mafia target + one bad detective target.
    assert len(illegal_events) >= 6
    for event in illegal_events:
        assert event.visible_to == ()

    # Every player view must exclude all illegal_action events.
    for spy in players.values():
        for view in spy.views:
            _assert_view_privacy(view, result.roles)


def test_simultaneous_night_detective_checks_even_if_killed() -> None:
    roles = assign_roles(5, seed=8)
    mafia = next(pid for pid, r in roles.items() if r == Role.MAFIA)
    detective = next(pid for pid, r in roles.items() if r == Role.DETECTIVE)

    # Tie Day 1 so Night 1 runs with detective alive.
    pids = list(roles.keys())
    vote_map = {pid: pids[(i + 1) % len(pids)] for i, pid in enumerate(pids)}

    players = {
        pid: ScriptedPlayer(
            on_vote=lambda view, m=vote_map: (
                m[view.player_id]
                if m[view.player_id] in view.living_players
                else next(p for p in view.living_players if p != view.player_id)
            ),
            on_night=lambda view, d=detective, m=mafia: (
                d if view.role == Role.MAFIA else m
            ),
            rng_seed=idx,
        )
        for idx, pid in enumerate(roles, start=1)
    }
    result = GameEngine(5, seed=8, players=players).run()
    _assert_result_invariants(result)

    night1_kill = [
        e for e in result.events if e.day == 1 and e.action == "mafia_kill"
    ]
    assert len(night1_kill) == 1
    assert night1_kill[0].target == detective

    det_results = [
        e for e in result.events if e.day == 1 and e.action == "detective_result"
    ]
    assert len(det_results) == 1
    assert det_results[0].target == mafia
    assert det_results[0].text == "mafia"
    assert det_results[0].visible_to == (detective,)

    # Detective cannot act on Day 2 or later.
    assert not any(day >= 2 for _, day, _ in players[detective].calls)


def test_disagreeing_mafia_targets_broken_by_seeded_rng() -> None:
    chosen_indices: set[int] = set()
    for seed in range(30):
        roles = assign_roles(7, seed=seed)
        mafia = [pid for pid, r in roles.items() if r == Role.MAFIA]
        non_mafia = [pid for pid, r in roles.items() if r != Role.MAFIA]
        pids = list(roles.keys())
        vote_map = {pid: pids[(i + 1) % len(pids)] for i, pid in enumerate(pids)}
        desired = {mafia[0]: non_mafia[0], mafia[1]: non_mafia[1]}

        players = {
            pid: ScriptedPlayer(
                on_vote=lambda view, m=vote_map: m[view.player_id],
                on_night=lambda view, d=desired: (
                    d[view.player_id]
                    if view.role == Role.MAFIA
                    else next(p for p in view.living_players if p != view.player_id)
                ),
                rng_seed=idx,
            )
            for idx, pid in enumerate(roles, start=1)
        }
        result = GameEngine(7, seed=seed, players=players, max_days=1).run()
        kill = next(
            e for e in result.events if e.day == 1 and e.action == "mafia_kill"
        )
        assert kill.target in {non_mafia[0], non_mafia[1]}
        chosen_indices.add(0 if kill.target == non_mafia[0] else 1)

        # Deterministic check for the same seed.
        players_again = {
            pid: ScriptedPlayer(
                on_vote=lambda view, m=vote_map: m[view.player_id],
                on_night=lambda view, d=desired: (
                    d[view.player_id]
                    if view.role == Role.MAFIA
                    else next(p for p in view.living_players if p != view.player_id)
                ),
                rng_seed=idx,
            )
            for idx, pid in enumerate(roles, start=1)
        }
        result_again = GameEngine(7, seed=seed, players=players_again, max_days=1).run()
        assert result_again == result

    assert chosen_indices == {0, 1}


def test_save_and_load_game_round_trip(tmp_path: Path) -> None:
    # Include an illegal action so public (None), engine-only (()), and private
    # tuple visibilities are all verified across JSON round-trip.
    players = _make_spies(7, seed=9)
    players["P1"] = ScriptedPlayer(
        on_speak=lambda view: "" if view.day == 1 else "ok",
        rng_seed=901,
    )
    original = GameEngine(7, seed=9, players=players).run()
    assert any(e.visible_to is None for e in original.events)
    assert any(e.visible_to == () for e in original.events)
    assert any(
        e.visible_to is not None and len(e.visible_to) > 0 for e in original.events
    )

    out_path = tmp_path / "replays" / "game_7_9.json"
    saved_path = save_game(original, out_path)
    assert saved_path == out_path
    assert out_path.exists()

    raw = json.loads(out_path.read_text(encoding="utf-8"))
    assert set(raw.keys()) == {
        "seed",
        "player_count",
        "roles",
        "winner",
        "days_played",
        "living_players",
        "events",
    }
    assert raw["seed"] == 9
    assert raw["player_count"] == 7

    loaded = load_game(out_path)
    assert loaded == original

    # Validation checks on malformed payloads.
    bad_missing = dict(raw)
    del bad_missing["roles"]
    with pytest.raises(ValueError):
        game_result_from_dict(bad_missing)

    bad_winner = dict(raw)
    bad_winner["winner"] = "nobody"
    with pytest.raises(ValueError):
        game_result_from_dict(bad_winner)

    bad_roles = dict(raw)
    bad_roles["roles"] = {pid: "villager" for pid in raw["roles"]}
    with pytest.raises(ValueError):
        game_result_from_dict(bad_roles)

    bad_vis = json.loads(json.dumps(raw))
    bad_vis["events"][0]["visible_to"] = "public"
    with pytest.raises(ValueError):
        game_result_from_dict(bad_vis)


@pytest.mark.parametrize("player_count", [5, 7])
def test_1000_random_games_finish_cleanly(player_count: int) -> None:
    winners: Counter[str] = Counter()
    for seed in range(1000):
        result = GameEngine(player_count, seed=seed).run()
        _assert_result_invariants(result)
        winners[result.winner] += 1

    assert winners["village"] + winners["mafia"] + winners["draw"] == 1000
    assert winners["village"] > 0
    assert winners["mafia"] > 0
