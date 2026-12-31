"""Hidden-information audit tests for prompts, retries, dead players, and terminal output."""

from __future__ import annotations

import io
import json
from typing import Any

import pytest

from ai import AIPlayer, CheckStats, assign_personalities
from ai.client import ChatResponse
from engine import Event, GameEngine, Phase, Role, assign_roles
from memory import MEMORY_MODES, MemoryManager
import play


def _extract_legal_targets(user_prompt: str) -> list[str]:
    for line in user_prompt.splitlines():
        if line.startswith("Legal targets:"):
            return [item.strip() for item in line.split(":", 1)[1].split(",")]
    raise AssertionError(f"No legal targets found in prompt:\n{user_prompt}")


def _death_lookup(events: tuple[Event, ...]) -> dict[str, tuple[int, Phase]]:
    deaths: dict[str, tuple[int, Phase]] = {}
    for event in events:
        if event.action in {"eliminate", "mafia_kill"} and event.target is not None:
            deaths[event.target] = (event.day, event.phase)
    return deaths


class _PerPlayerAuditClient:
    """Per-player fake client that records every prompt and forces invalid replies for retries."""

    def __init__(
        self,
        *,
        player_id: str,
        records: list[dict[str, Any]],
        force_retry_once: set[tuple[str, int]],
        roles_for_scripting: dict[str, Role],
        counter: list[int],
    ) -> None:
        self.model = "audit-fake"
        self.num_ctx = 4096
        self.num_predict = 150
        self._player_id = player_id
        self._records = records
        self._force_retry_once = force_retry_once
        self._roles = roles_for_scripting
        self._counter = counter
        self._seen_actions: set[tuple[str, int]] = set()

    def chat(
        self,
        *,
        system: str,
        user: str,
        seed: int,
        temperature: float,
        json_schema: dict[str, Any] | None = None,
    ) -> ChatResponse:
        day = int(user.splitlines()[0].split("|")[0].split(":")[1].strip())
        if json_schema is None:
            action = "speak"
            phase = Phase.DAY
        elif "evidence" in json_schema.get("properties", {}):
            action = "vote"
            phase = Phase.DAY
        else:
            action = "night_action"
            phase = Phase.NIGHT

        is_retry = "Retry instruction:" in user
        self._records.append(
            {
                "player_id": self._player_id,
                "action": action,
                "day": day,
                "phase": phase,
                "is_retry": is_retry,
                "system": system,
                "user": user,
            }
        )

        # Force invalid first replies so retry prompts are exercised and audited.
        key = (action, day)
        if key in self._force_retry_once and key not in self._seen_actions:
            self._seen_actions.add(key)
            if action == "speak":
                return ChatResponse(content="", done_reason="stop", eval_count=0)
            if action == "vote":
                return ChatResponse(content="not-valid-json", done_reason="stop")
            return ChatResponse(
                content='{"target": "P99", "reason": "bad target for retry audit"}',
                done_reason="stop",
            )

        if action == "speak":
            self._counter[0] += 1
            return ChatResponse(
                content=f"I noticed round {self._counter[0]} had cautious discussion today.",
                done_reason="stop",
                eval_count=12,
            )

        legal = _extract_legal_targets(user)
        if action == "vote":
            if day == 1:
                # Ring vote guarantees a tie on Day 1 so Night 1 runs with all players alive.
                target = legal[0]
                for line in user.splitlines():
                    if line.startswith("Living players (alive now):"):
                        living = [p.strip() for p in line.split(":", 1)[1].split(",")]
                        idx = living.index(self._player_id)
                        target = living[(idx + 1) % len(living)]
                        break
            else:
                # Eliminate a villager on Day 2+ so a dead-by-vote player is also audited.
                target = next(
                    (p for p in legal if self._roles[p] == Role.VILLAGER), legal[0]
                )
            return ChatResponse(
                content=json.dumps(
                    {
                        "target": target,
                        "reason": "Testing legal vote target during audit.",
                        "evidence": None,
                    }
                ),
                done_reason="stop",
            )

        # Night action: mafia kills a villager (keeping detective alive into Day 2),
        # detective checks a mafia so a positive detective_result enters Day 2.
        role = self._roles[self._player_id]
        if role == Role.MAFIA:
            target = next(
                (p for p in legal if self._roles[p] == Role.VILLAGER), legal[0]
            )
        else:
            target = next(
                (p for p in legal if self._roles[p] == Role.MAFIA), legal[0]
            )
        return ChatResponse(
            content=json.dumps(
                {"target": target, "reason": "Auditing private night action."}
            ),
            done_reason="stop",
        )


@pytest.mark.parametrize("player_count", [5, 7])
@pytest.mark.parametrize("memory_mode", MEMORY_MODES)
def test_hidden_information_audit_all_prompts_including_retries_and_dead_players(
    player_count: int,
    memory_mode: str,
) -> None:
    seed = 2
    roles = assign_roles(player_count, seed)
    player_ids = tuple(roles.keys())
    personalities = assign_personalities(player_ids, seed)
    stats = CheckStats()
    records: list[dict[str, Any]] = []
    counter = [0]
    force_retries = {
        ("speak", 1),
        ("vote", 1),
        ("night_action", 1),
        ("speak", 2),
        ("vote", 2),
    }

    manager = MemoryManager(memory_mode, use_chroma=False)
    try:
        players = {
            pid: AIPlayer(
                player_id=pid,
                game_seed=seed,
                personality=personalities[pid],
                client=_PerPlayerAuditClient(
                    player_id=pid,
                    records=records,
                    force_retry_once=force_retries,
                    roles_for_scripting=roles,
                    counter=counter,
                ),
                stats=stats,
                memory_manager=manager,
            )
            for pid in player_ids
        }
        result = GameEngine(player_count, seed, players=players).run()
    finally:
        manager.close()

    # Non-vacuous preconditions: retries, detective results, mafia targets, and deaths occurred.
    assert any(r["action"] == "speak" and r["is_retry"] for r in records)
    assert any(r["action"] == "vote" and r["is_retry"] for r in records)
    assert any(r["action"] == "night_action" and r["is_retry"] for r in records)
    assert any(e.action == "detective_result" for e in result.events)
    assert any(e.action == "mafia_target" for e in result.events)
    deaths = _death_lookup(result.events)
    assert any(phase == Phase.NIGHT for _, phase in deaths.values())
    assert any(phase == Phase.DAY for _, phase in deaths.values())

    # Dead players must never be prompted after death.
    phase_order = {Phase.DAY: 0, Phase.NIGHT: 1}
    for rec in records:
        death = deaths.get(rec["player_id"])
        if death is None:
            continue
        death_day, death_phase = death
        if death_phase == Phase.DAY:
            assert (rec["day"], phase_order[rec["phase"]]) < (
                death_day,
                phase_order[Phase.NIGHT],
            ), f"Dead player {rec['player_id']} prompted in {rec['action']} Day {rec['day']} {rec['phase']}"
        else:
            assert rec["day"] <= death_day, (
                f"Dead player {rec['player_id']} prompted in {rec['action']} Day {rec['day']} {rec['phase']}"
            )

    det_lines_seen = 0
    mafia_lines_seen = 0
    teammate_lines_seen = 0

    for rec in records:
        pid = rec["player_id"]
        role = result.roles[pid]
        system = rec["system"]
        user = rec["user"]
        combined = f"{system}\n{user}"

        assert f"Your secret role is {role.value}." in system
        assert "illegal_action" not in combined
        assert "detective_check" not in combined

        event_nums = [
            int(line.split("]", 1)[0].split()[1])
            for line in user.splitlines()
            if line.startswith("[Event ")
        ]
        assert event_nums == list(range(1, len(event_nums) + 1))

        if role != Role.DETECTIVE:
            assert "(your detective check)" not in combined
            assert "detective_result" not in combined
            assert "SQL your detective checks:" not in combined
            for other_id in player_ids:
                assert f"{other_id} is mafia" not in combined
                assert f"{other_id} is not_mafia" not in combined
        else:
            for line in user.splitlines():
                if "(your detective check):" in line:
                    det_lines_seen += 1
                    assert any(
                        e.action == "detective_result"
                        and e.visible_to == (pid,)
                        and f"{e.target} is {e.text}" in line
                        for e in result.events
                    )

        if role != Role.MAFIA:
            assert "Your mafia teammate(s):" not in combined
            assert "(mafia private)" not in combined
            assert "SQL mafia private targets:" not in combined
            assert "mafia_target" not in combined
        else:
            expected_mates = {
                other_id
                for other_id, other_role in result.roles.items()
                if other_role == Role.MAFIA and other_id != pid
            }
            mate_lines = [
                line
                for line in system.splitlines()
                if line.startswith("Your mafia teammate(s):")
            ]
            if not expected_mates:
                assert not mate_lines
            else:
                assert len(mate_lines) == 1
                teammate_lines_seen += 1
                listed = [
                    part.strip()
                    for part in mate_lines[0].split(":", 1)[1].split(".", 1)[0].split(",")
                ]
                assert len(listed) == len(set(listed))
                assert set(listed) == expected_mates
            for line in user.splitlines():
                if "(mafia private):" in line:
                    mafia_lines_seen += 1
                    assert any(
                        e.action == "mafia_target"
                        and e.visible_to is not None
                        and pid in e.visible_to
                        and f"{e.actor} targeted {e.target}" in line
                        for e in result.events
                    )

        non_check_text = "\n".join(
            line
            for line in combined.splitlines()
            if "(your detective check):" not in line
            and "SQL your detective checks:" not in line
        )
        for other_id, other_role in result.roles.items():
            if other_id == pid:
                continue
            if role == Role.MAFIA and other_role == Role.MAFIA:
                continue
            assert f"{other_id}: {other_role.value}" not in combined
            assert f"{other_id} ({other_role.value})" not in combined
            assert f"{other_id} is {other_role.value}" not in non_check_text
            if role == Role.DETECTIVE:
                # Detective may see "{other_id} is mafia/not_mafia" only on a verified check line.
                for line in user.splitlines():
                    if f"{other_id} is {other_role.value}" in line:
                        assert (
                            "(your detective check):" in line
                            or "SQL your detective checks:" in line
                        )
                        assert any(
                            e.action == "detective_result"
                            and e.visible_to == (pid,)
                            and e.target == other_id
                            and e.text == other_role.value
                            for e in result.events
                        )

    assert det_lines_seen > 0
    assert mafia_lines_seen > 0
    if player_count == 7:
        assert teammate_lines_seen > 0


class _HumanAuditClient:
    """Fake client for human-mode audit that forces one real engine-level `illegal_action`."""

    def __init__(self) -> None:
        self.model = "audit-fake"
        self.num_ctx = 4096
        self.num_predict = 150
        self._call_count = 0
        self._invalid_votes_returned = 0

    def chat(
        self,
        *,
        system: str,
        user: str,
        seed: int,
        temperature: float,
        json_schema: dict[str, Any] | None = None,
    ) -> ChatResponse:
        self._call_count += 1
        if json_schema is None:
            return ChatResponse(
                content=f"I am watching turn {self._call_count} and comparing votes.",
                done_reason="stop",
                eval_count=10,
            )
        if (
            self._invalid_votes_returned < 2
            and "evidence" in json_schema.get("properties", {})
        ):
            # Return invalid JSON twice so attempt 0 retries and attempt 1 triggers engine fallback.
            self._invalid_votes_returned += 1
            return ChatResponse(content="not-json", done_reason="stop")
        target = _extract_legal_targets(user)[0]
        if "evidence" in json_schema.get("properties", {}):
            return ChatResponse(
                content=json.dumps(
                    {
                        "target": target,
                        "reason": "No strong evidence yet.",
                        "evidence": None,
                    }
                ),
                done_reason="stop",
            )
        return ChatResponse(
            content=json.dumps({"target": target, "reason": "Legal night target."}),
            done_reason="stop",
        )


def test_human_mode_screen_output_audit_all_roles() -> None:
    cases: list[tuple[int, int, Role]] = []
    for player_count in (5, 7):
        found: dict[Role, int] = {}
        for seed in range(50):
            roles = assign_roles(player_count, seed)
            seat = play.choose_human_seat(tuple(roles.keys()), seed)
            role = roles[seat]
            if role not in found:
                found[role] = seed
            if len(found) == 3:
                break
        assert len(found) == 3
        for role, seed in found.items():
            cases.append((player_count, seed, role))

    for player_count, seed, expected_role in cases:
        roles = assign_roles(player_count, seed)
        human_id = play.choose_human_seat(tuple(roles.keys()), seed)
        assert roles[human_id] == expected_role
        buf = io.StringIO()
        human_prompt_count = [0]
        prompted_after_death_msg = [False]

        def fake_input(prompt_text: str) -> str:
            human_prompt_count[0] += 1
            if "You were eliminated." in buf.getvalue():
                prompted_after_death_msg[0] = True
            if prompt_text.startswith("Say"):
                return "I am watching everyone carefully."
            for line in reversed(buf.getvalue().splitlines()):
                if "Legal targets:" in line:
                    return line.split("Legal targets:", 1)[1].split(",")[0].strip()
            raise AssertionError(f"No legal targets shown before {prompt_text!r}")

        result, _ = play.run_game(
            player_count=player_count,
            seed=seed,
            client=_HumanAuditClient(),
            all_ai=False,
            memory_mode="hybrid",
            input_fn=fake_input,
            output=buf,
        )
        assert human_prompt_count[0] > 0
        assert not prompted_after_death_msg[0]
        assert any(e.action == "illegal_action" for e in result.events)
        printed = buf.getvalue()
        pre_reveal, post_reveal = printed.split("=== Post-game Reveal ===", 1)

        assert "illegal_action" not in pre_reveal
        assert "detective_check" not in pre_reveal
        assert "detective_result" not in pre_reveal
        assert "mafia_target" not in pre_reveal
        assert "final suspicion:" not in pre_reveal
        assert "suspicion notes" not in pre_reveal
        assert "Result:" in post_reveal

        pre_reveal_non_check = "\n".join(
            line
            for line in pre_reveal.splitlines()
            if not (line.startswith("[Night ") and "| detective] Result:" in line)
        )
        for other_id, other_role in result.roles.items():
            if other_id == human_id:
                continue
            if expected_role == Role.MAFIA and other_role == Role.MAFIA:
                continue
            assert f"{other_id}: {other_role.value}" not in pre_reveal
            assert f"{other_id} ({other_role.value})" not in pre_reveal
            assert f"{other_id} is {other_role.value}" not in pre_reveal_non_check

        if expected_role == Role.VILLAGER:
            assert "| mafia]" not in pre_reveal
            assert "| detective]" not in pre_reveal
        elif expected_role == Role.DETECTIVE:
            assert "| mafia]" not in pre_reveal
            for line in pre_reveal.splitlines():
                if "| detective]" in line and "Result:" in line:
                    assert any(
                        e.action == "detective_result"
                        and e.visible_to == (human_id,)
                        and f"{e.target} is {e.text}" in line
                        for e in result.events
                    )
        elif expected_role == Role.MAFIA:
            assert "| detective]" not in pre_reveal
            for line in pre_reveal.splitlines():
                if "| mafia]" in line:
                    assert any(
                        e.action == "mafia_target"
                        and e.visible_to is not None
                        and human_id in e.visible_to
                        and f"{e.actor} targeted {e.target}" in line
                        for e in result.events
                    )
