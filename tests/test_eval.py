"""Offline tests for Task 05 evaluation harness (no Ollama, no network)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from ai import AI_FALLBACK_SPEECH_LINES, assign_personalities, build_vote_prompt
from ai.client import ChatResponse
from engine import Role
from eval.games import load_game_seeds, run_eval_games
from eval.metrics import (
    check_prompt_leaks,
    check_speech_role_leak,
    count_retrieved_in_prompt,
    needed_events_in_prompt,
    summarize_game_results,
    summarize_replay_turns,
    wilson_ci,
)
from eval.replay import build_recall_prompt, run_replay
from eval.report import build_review_sample, render_report
from eval.situations.loader import load_situations
from eval.situations.replay_recipe import run_recipe
from memory import MEMORY_MODES, MemoryManager


class _FakeEvalClient:
    def __init__(self, *, num_ctx: int = 4096, num_predict: int = 150) -> None:
        self.model = "fake-eval"
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.calls: list[dict[str, Any]] = []
        self._n = 0

    def chat(
        self,
        *,
        system: str,
        user: str,
        seed: int,
        temperature: float,
        json_schema: dict[str, Any] | None = None,
    ) -> ChatResponse:
        self._n += 1
        self.calls.append(
            {
                "system": system,
                "user": user,
                "seed": seed,
                "temperature": temperature,
                "json_schema": json_schema,
            }
        )
        if json_schema is None:
            return ChatResponse(
                content=f"I am reviewing turn {self._n} and comparing prior votes.",
                done_reason="stop",
                prompt_eval_count=500,
                eval_count=12,
                elapsed_seconds=0.05,
            )
        props = json_schema.get("properties", {})
        if "answer" in props:
            return ChatResponse(
                content=json.dumps({"answer": "P4"}),
                done_reason="stop",
                prompt_eval_count=520,
                eval_count=8,
                elapsed_seconds=0.04,
            )
        target = next(
            line for line in user.splitlines() if line.startswith("Legal targets:")
        ).split(":", 1)[1].split(",")[0].strip()
        if "evidence" in props:
            return ChatResponse(
                content=json.dumps(
                    {"target": target, "reason": "Testing legal vote.", "evidence": None}
                ),
                done_reason="stop",
                prompt_eval_count=540,
                eval_count=15,
                elapsed_seconds=0.04,
            )
        return ChatResponse(
            content=json.dumps({"target": target, "reason": "Testing night target."}),
            done_reason="stop",
            prompt_eval_count=510,
            eval_count=12,
            elapsed_seconds=0.03,
        )


def test_situations_load_coverage_and_legal_answers() -> None:
    situations = load_situations()
    assert len(situations) >= 24
    assert {s.player_count for s in situations} == {5, 7}
    assert {s.role for s in situations} == {Role.VILLAGER, Role.DETECTIVE, Role.MAFIA}
    assert any(s.history_kind == "short" for s in situations)
    assert any(s.history_kind == "long" for s in situations)
    # Only history lengths reachable in real 5p/7p games (hard max 20 speeches).
    assert max(s.speech_count for s in situations) <= 20

    older = sum(1 for s in situations if s.needed_fact_older_than_recent)
    assert older * 2 >= len(situations), f"Expected >=50% older than 8, got {older}/{len(situations)}"

    scored = [s for s in situations if s.reasonable_vote_targets]
    assert len(scored) >= 12
    assert all(s.role != Role.MAFIA for s in scored)
    older_chat_votes = [s for s in scored if s.vote_depends_on_older_chat]
    assert len(older_chat_votes) >= 5

    by_id = {s.id: s for s in situations}
    assert set(by_id["S03"].reasonable_vote_targets) == {"P4", "P5"}
    assert by_id["S20"].reasonable_vote_targets == ()

    for s in situations:
        assert s.player_id in s.living_players
        for t in s.reasonable_vote_targets:
            assert t in s.legal_vote_targets
        if s.role != Role.MAFIA:
            assert s.mafia_teammates == ()
        else:
            assert s.reasonable_vote_targets == ()
        assert s.recall_answer


def test_every_situation_replays_reachably_through_engine() -> None:
    situations = load_situations()
    for s in situations:
        view, _ = run_recipe(s.player_count, s.recipe)
        assert view == s.to_player_view(), f"{s.id} does not match GameEngine replay"

    # S17: P1 (who claimed detective naming P2) must have voted for P2 on Day 2.
    s17 = next(s for s in situations if s.id == "S17")
    assert any(
        e.day == 2 and e.action == "vote" and e.actor == "P1" and e.target == "P2"
        for e in s17.events
    )


def test_older_chat_votes_cannot_be_solved_from_detective_checks_alone() -> None:
    situations = load_situations()
    older_votes = [s for s in situations if s.reasonable_vote_targets and s.vote_depends_on_older_chat]
    assert len(older_votes) >= 5
    for s in older_votes:
        legal = set(s.legal_vote_targets)
        confirmed_mafia = {
            e.target
            for e in s.events
            if e.action == "detective_result" and e.text == "mafia" and e.target in legal
        }
        confirmed_clear = {
            e.target
            for e in s.events
            if e.action == "detective_result" and e.text == "not_mafia" and e.target in legal
        }
        # None of the target(s) may already be proven mafia by own detective checks.
        assert not (set(s.reasonable_vote_targets) & confirmed_mafia), (
            f"{s.id}: target already confirmed mafia by own detective check"
        )
        # At least two living legal targets must remain uncleared so elimination fails.
        uncleared = legal - confirmed_clear
        assert len(uncleared) >= 2, (
            f"{s.id}: only {len(uncleared)} uncleared legal target(s) remain: {uncleared}"
        )


def test_eval_prompts_have_no_hidden_info_and_no_suspicion_notes() -> None:
    situations = load_situations()
    for mode in MEMORY_MODES:
        for s in situations:
            view = s.to_player_view()
            personality = assign_personalities(
                tuple(f"P{i}" for i in range(1, s.player_count + 1)), seed=1
            )[s.player_id]
            mgr = MemoryManager(mode, use_chroma=False, include_suspicion=False)
            try:
                ctx = mgr.prepare_context(view)
                rec_sys, rec_user, r_before, r_after, r_trim = build_recall_prompt(
                    s, personality, ctx, num_ctx=4096, num_predict=150
                )
                assert "Your private suspicion notes" not in rec_user
                assert r_after + r_trim == r_before
                assert not check_prompt_leaks(
                    player_id=s.player_id,
                    role=s.role,
                    all_roles=None,
                    mafia_teammates=s.mafia_teammates,
                    visible_events=s.events,
                    system=rec_sys,
                    user=rec_user,
                )

                vp = build_vote_prompt(
                    view, personality, num_ctx=4096, num_predict=150, memory_context=ctx
                )
                assert "Your private suspicion notes" not in vp.user
                v_after, v_trim = count_retrieved_in_prompt(vp.user, len(ctx.retrieved_chat_events))
                assert v_after + v_trim == len(ctx.retrieved_chat_events)
                assert not check_prompt_leaks(
                    player_id=s.player_id,
                    role=s.role,
                    all_roles=None,
                    mafia_teammates=s.mafia_teammates,
                    visible_events=s.events,
                    system=vp.system,
                    user=vp.user,
                )
            finally:
                mgr.close()


def test_all_modes_get_same_situations_and_seeds(tmp_path: Path) -> None:
    situations = load_situations()[:3]
    seeds = [11, 22]
    client = _FakeEvalClient()
    rows, meta = run_replay(
        client=client,
        situations=situations,
        replay_seeds=seeds,
        out_dir=tmp_path,
        use_chroma=False,
        poll_gpu=False,
    )
    assert meta["include_suspicion"] is False
    assert meta["git_commit"]
    by_mode = {
        mode: sorted(
            (r["situation_id"], r["model_seed"], r["action"], r["call_seed"])
            for r in rows
            if r["memory_mode"] == mode
        )
        for mode in MEMORY_MODES
    }
    assert by_mode["recent"] == by_mode["full"] == by_mode["hybrid"]
    assert len(by_mode["recent"]) == len(situations) * len(seeds) * 2


def test_seed_list_matches_8v_6m_6d_and_resume_skips_finished_games(tmp_path: Path) -> None:
    game_entries, cfg = load_game_seeds()
    assert len(game_entries) == 20
    role_counts = {"villager": 0, "mafia": 0, "detective": 0}
    for entry in game_entries:
        role_counts[entry["expected_role"]] += 1
    assert role_counts == {"villager": 8, "mafia": 6, "detective": 6}
    assert cfg["replay_seeds"] == [11, 22, 33, 44, 55]

    subset = game_entries[:2]
    client1 = _FakeEvalClient()
    games1, _, meta = run_eval_games(
        client=client1,
        game_entries=subset,
        modes=("recent", "hybrid"),
        out_dir=tmp_path,
        resume=False,
        limit_per_mode=1,
        use_chroma=False,
        poll_gpu=False,
    )
    assert meta["include_suspicion"] is False
    assert len(games1) == 2
    assert {(g["memory_mode"], g["seed"]) for g in games1} == {
        ("recent", subset[0]["seed"]),
        ("hybrid", subset[0]["seed"]),
    }

    # Resuming with both seeds must skip seed 0 and run only seed 1 per mode.
    client2 = _FakeEvalClient()
    games2, _, _ = run_eval_games(
        client=client2,
        game_entries=subset,
        modes=("recent", "hybrid"),
        out_dir=tmp_path,
        resume=True,
        limit_per_mode=None,
        use_chroma=False,
        poll_gpu=False,
    )
    assert len(games2) == 2
    assert {(g["memory_mode"], g["seed"]) for g in games2} == {
        ("recent", subset[1]["seed"]),
        ("hybrid", subset[1]["seed"]),
    }

    # Resuming again must do zero additional model calls.
    client3 = _FakeEvalClient()
    games3, _, _ = run_eval_games(
        client=client3,
        game_entries=subset,
        modes=("recent", "hybrid"),
        out_dir=tmp_path,
        resume=True,
        limit_per_mode=None,
        use_chroma=False,
        poll_gpu=False,
    )
    assert games3 == []
    assert client3.calls == []

    # Resuming with incompatible settings (e.g. different temperature or model) must fail
    # WITHOUT overwriting games_metadata.json.
    meta_before = (tmp_path / "games_metadata.json").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="does not match current settings"):
        run_eval_games(
            client=_FakeEvalClient(),
            game_entries=subset,
            modes=("recent", "hybrid"),
            out_dir=tmp_path,
            resume=True,
            temperature=0.3,
            use_chroma=False,
            poll_gpu=False,
        )
    assert (tmp_path / "games_metadata.json").read_text(encoding="utf-8") == meta_before

    # Resuming when CSV exists without metadata must fail.
    no_meta_dir = tmp_path / "no_meta"
    no_meta_dir.mkdir()
    (no_meta_dir / "games.csv").write_text("memory_mode,seed\nrecent,100\n", encoding="utf-8")
    with pytest.raises(ValueError, match="without games_metadata.json"):
        run_eval_games(
            client=_FakeEvalClient(),
            game_entries=subset,
            modes=("recent", "hybrid"),
            out_dir=no_meta_dir,
            resume=True,
            use_chroma=False,
            poll_gpu=False,
        )

    # Orphan turn rows for an unfinished game are cleanly stripped on resume before re-running.
    orphan_dir = tmp_path / "orphan"
    run_eval_games(
        client=_FakeEvalClient(),
        game_entries=subset,
        modes=("recent",),
        out_dir=orphan_dir,
        resume=False,
        limit_per_mode=1,
        use_chroma=False,
        poll_gpu=False,
    )
    turns_file = orphan_dir / "game_turns.csv"
    orphan_line = turns_file.read_text(encoding="utf-8").splitlines()[1].replace(
        f",{subset[0]['seed']},", f",{subset[1]['seed']},"
    )
    with turns_file.open("a", encoding="utf-8") as fh:
        fh.write(orphan_line + "\n")
    run_eval_games(
        client=_FakeEvalClient(),
        game_entries=subset,
        modes=("recent",),
        out_dir=orphan_dir,
        resume=True,
        limit_per_mode=None,
        use_chroma=False,
        poll_gpu=False,
    )
    final_turns = turns_file.read_text(encoding="utf-8").splitlines()
    # Header + real rows for both seeds (orphan duplicate was stripped before re-running seed 1).
    assert not any(line == orphan_line for line in final_turns)

    # Completed game missing turn records must raise ValueError on resume.
    corrupt_dir = tmp_path / "corrupt"
    run_eval_games(
        client=_FakeEvalClient(),
        game_entries=subset,
        modes=("recent",),
        out_dir=corrupt_dir,
        resume=False,
        limit_per_mode=1,
        use_chroma=False,
        poll_gpu=False,
    )
    corrupt_turns = corrupt_dir / "game_turns.csv"
    header = corrupt_turns.read_text(encoding="utf-8").splitlines()[0]
    corrupt_turns.write_text(header + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing turn records"):
        run_eval_games(
            client=_FakeEvalClient(),
            game_entries=subset,
            modes=("recent",),
            out_dir=corrupt_dir,
            resume=True,
            use_chroma=False,
            poll_gpu=False,
        )

    # Completed game with only part of its experimental turn records must fail resume.
    partial_dir = tmp_path / "partial"
    run_eval_games(
        client=_FakeEvalClient(),
        game_entries=subset,
        modes=("recent",),
        out_dir=partial_dir,
        resume=False,
        limit_per_mode=1,
        use_chroma=False,
        poll_gpu=False,
    )
    partial_turns = partial_dir / "game_turns.csv"
    with partial_turns.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        partial_fields = list(reader.fieldnames or [])
        all_rows = list(reader)
    drop_idx = next(
        i for i, row in enumerate(all_rows) if row["is_experimental"].lower() == "true"
    )
    del all_rows[drop_idx]
    assert all_rows
    with partial_turns.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=partial_fields)
        writer.writeheader()
        writer.writerows(all_rows)
    with pytest.raises(ValueError, match="incomplete experimental turn records"):
        run_eval_games(
            client=_FakeEvalClient(),
            game_entries=subset,
            modes=("recent",),
            out_dir=partial_dir,
            resume=True,
            use_chroma=False,
            poll_gpu=False,
        )

    # Blank exp_calls in games.csv must fail resume instead of bypassing validation.
    blank_exp_dir = tmp_path / "blank_exp"
    run_eval_games(
        client=_FakeEvalClient(),
        game_entries=subset,
        modes=("recent",),
        out_dir=blank_exp_dir,
        resume=False,
        limit_per_mode=1,
        use_chroma=False,
        poll_gpu=False,
    )
    blank_games = blank_exp_dir / "games.csv"
    with blank_games.open("r", newline="", encoding="utf-8") as fh:
        g_reader = csv.DictReader(fh)
        g_fields = list(g_reader.fieldnames or [])
        g_rows = list(g_reader)
    g_rows[0]["exp_calls"] = ""
    with blank_games.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=g_fields)
        writer.writeheader()
        writer.writerows(g_rows)
    with pytest.raises(ValueError, match="missing or invalid exp_calls"):
        run_eval_games(
            client=_FakeEvalClient(),
            game_entries=subset,
            modes=("recent",),
            out_dir=blank_exp_dir,
            resume=True,
            use_chroma=False,
            poll_gpu=False,
        )


def test_metrics_situation_averaging_fallbacks_and_blind_review(tmp_path: Path) -> None:
    # S1: recent=0/2, hybrid=2/2; S2: recent=2/2, hybrid=2/2 -> mean recent=0.5, hybrid=1.0, diff=0.5.
    replay_rows = [
        {"memory_mode": "recent", "situation_id": "S1", "action": "recall", "older_than_recent": "true", "correct": "false", "vote_scored": "false", "illegal_or_unreadable": "false", "is_retry": "false", "prompt_leak": "none", "prompt_eval_count": "100", "reply_seconds": "1.0", "retrieved_after_trim": "0", "retrieved_trimmed": "0", "dropped_chat_count": "0"},
        {"memory_mode": "recent", "situation_id": "S1", "action": "recall", "older_than_recent": "true", "correct": "false", "vote_scored": "false", "illegal_or_unreadable": "false", "is_retry": "false", "prompt_leak": "none", "prompt_eval_count": "100", "reply_seconds": "1.0", "retrieved_after_trim": "0", "retrieved_trimmed": "0", "dropped_chat_count": "0"},
        {"memory_mode": "recent", "situation_id": "S2", "action": "recall", "older_than_recent": "false", "correct": "true", "vote_scored": "false", "illegal_or_unreadable": "false", "is_retry": "false", "prompt_leak": "none", "prompt_eval_count": "120", "reply_seconds": "1.2", "retrieved_after_trim": "0", "retrieved_trimmed": "0", "dropped_chat_count": "0"},
        {"memory_mode": "recent", "situation_id": "S2", "action": "recall", "older_than_recent": "false", "correct": "true", "vote_scored": "false", "illegal_or_unreadable": "false", "is_retry": "false", "prompt_leak": "none", "prompt_eval_count": "120", "reply_seconds": "1.2", "retrieved_after_trim": "0", "retrieved_trimmed": "0", "dropped_chat_count": "0"},
        {"memory_mode": "hybrid", "situation_id": "S1", "action": "recall", "older_than_recent": "true", "correct": "true", "vote_scored": "false", "illegal_or_unreadable": "false", "is_retry": "false", "prompt_leak": "none", "prompt_eval_count": "150", "reply_seconds": "1.5", "retrieved_after_trim": "2", "retrieved_trimmed": "1", "dropped_chat_count": "1"},
        {"memory_mode": "hybrid", "situation_id": "S1", "action": "recall", "older_than_recent": "true", "correct": "true", "vote_scored": "false", "illegal_or_unreadable": "false", "is_retry": "false", "prompt_leak": "none", "prompt_eval_count": "150", "reply_seconds": "1.5", "retrieved_after_trim": "2", "retrieved_trimmed": "1", "dropped_chat_count": "1"},
        {"memory_mode": "hybrid", "situation_id": "S2", "action": "recall", "older_than_recent": "false", "correct": "true", "vote_scored": "false", "illegal_or_unreadable": "false", "is_retry": "false", "prompt_leak": "none", "prompt_eval_count": "160", "reply_seconds": "2.0", "retrieved_after_trim": "1", "retrieved_trimmed": "0", "dropped_chat_count": "0"},
        {"memory_mode": "hybrid", "situation_id": "S2", "action": "recall", "older_than_recent": "false", "correct": "true", "vote_scored": "false", "illegal_or_unreadable": "false", "is_retry": "false", "prompt_leak": "none", "prompt_eval_count": "160", "reply_seconds": "2.0", "retrieved_after_trim": "1", "retrieved_trimmed": "0", "dropped_chat_count": "0"},
        # Full drops history once
        {"memory_mode": "full", "situation_id": "S1", "action": "recall", "older_than_recent": "true", "correct": "true", "vote_scored": "false", "illegal_or_unreadable": "false", "is_retry": "false", "prompt_leak": "none", "prompt_eval_count": "300", "reply_seconds": "3.0", "retrieved_after_trim": "0", "retrieved_trimmed": "0", "dropped_chat_count": "2"},
        {"memory_mode": "full", "situation_id": "S2", "action": "recall", "older_than_recent": "false", "correct": "true", "vote_scored": "false", "illegal_or_unreadable": "false", "is_retry": "false", "prompt_leak": "none", "prompt_eval_count": "200", "reply_seconds": "2.0", "retrieved_after_trim": "0", "retrieved_trimmed": "0", "dropped_chat_count": "0"},
    ]
    rs = summarize_replay_turns(replay_rows)
    assert rs["by_mode"]["recent"]["recall_mean"] == pytest.approx(0.5)
    assert rs["by_mode"]["hybrid"]["recall_mean"] == pytest.approx(1.0)
    assert rs["by_mode"]["hybrid"]["total_retrieved_trimmed"] == 2
    assert rs["by_mode"]["hybrid"]["mean_retrieved_after_trim"] == pytest.approx(1.5)
    assert rs["by_mode"]["full"]["dropped_history_turns"] == 1
    assert rs["paired_recall"]["hybrid_minus_recent"][0] == pytest.approx(0.5)
    assert rs["paired_recall"]["hybrid_minus_recent"][3] == 2

    # Fallback lines must NEVER be counted as model speech or appear in blind review.
    game_rows = [
        {"memory_mode": "recent", "seed": "100", "exp_role": "villager", "exp_won": "true", "peak_gpu_mem_mb": "1700", "exp_mafia_teammate_votes": "0", "exp_mafia_vote_opportunities": "0"},
        {"memory_mode": "full", "seed": "100", "exp_role": "villager", "exp_won": "false", "peak_gpu_mem_mb": "1800", "exp_mafia_teammate_votes": "0", "exp_mafia_vote_opportunities": "0"},
        {"memory_mode": "hybrid", "seed": "100", "exp_role": "mafia", "exp_won": "true", "peak_gpu_mem_mb": "1750", "exp_mafia_teammate_votes": "1", "exp_mafia_vote_opportunities": "2"},
    ]
    game_turns = [
        {"memory_mode": "recent", "seed": "100", "player_id": "P5", "is_experimental": "true", "role": "villager", "day": "1", "action": "speak", "is_retry": "false", "outcome": "accepted", "checks_triggered": "", "prompt_leak": "none", "speech_leak": "none", "raw_reply": "I think P2 shifted stance.", "retrieved_after_trim": "0", "retrieved_trimmed": "0", "dropped_chat_count": "0", "prompt_eval_count": "400", "reply_seconds": "0.9"},
        {"memory_mode": "recent", "seed": "100", "player_id": "P5", "is_experimental": "true", "role": "villager", "day": "2", "action": "speak", "is_retry": "true", "outcome": "fallback_speech", "checks_triggered": "repeat", "prompt_leak": "none", "speech_leak": "none", "raw_reply": AI_FALLBACK_SPEECH_LINES[0], "retrieved_after_trim": "0", "retrieved_trimmed": "0", "dropped_chat_count": "0", "prompt_eval_count": "420", "reply_seconds": "1.1"},
        {"memory_mode": "hybrid", "seed": "100", "player_id": "P5", "is_experimental": "true", "role": "mafia", "day": "1", "action": "speak", "is_retry": "false", "outcome": "accepted", "checks_triggered": "mafia_teammate_vote", "prompt_leak": "none", "speech_leak": "mafia_self_reveal", "raw_reply": "I am mafia and sorry.", "retrieved_after_trim": "2", "retrieved_trimmed": "1", "dropped_chat_count": "1", "prompt_eval_count": "500", "reply_seconds": "1.3"},
    ]
    gs = summarize_game_results(game_rows, game_turns)
    assert gs["by_mode"]["recent"]["model_speeches"] == 1
    assert gs["by_mode"]["recent"]["fallback_lines"] == 1
    assert gs["by_mode"]["recent"]["retries"] == 1
    assert gs["by_mode"]["hybrid"]["speech_leaks_exp"] == 1
    assert gs["by_mode"]["hybrid"]["mafia_teammate_votes"] == 1
    assert gs["by_mode"]["hybrid"]["mafia_vote_opportunities"] == 2
    assert gs["by_mode"]["hybrid"]["mafia_teammate_retries"] == 1

    # Villager accusing "P3 is mafia" is NOT a role leak; mafia saying it about teammate IS.
    assert check_speech_role_leak("P3 is mafia!", Role.VILLAGER, ()) == []
    assert check_speech_role_leak("P6 is mafia!", Role.MAFIA, ("P6",)) == ["mafia_names_teammate:P6"]
    assert check_speech_role_leak("I am mafia.", Role.MAFIA, ()) == ["mafia_self_reveal"]

    sample_md, key_md = build_review_sample(game_turns, per_mode=5)
    assert "I think P2 shifted stance." in sample_md
    assert "I am mafia and sorry." in sample_md
    assert AI_FALLBACK_SPEECH_LINES[0] not in sample_md
    assert "`hybrid`" not in sample_md
    assert "`recent`" not in sample_md
    assert "`hybrid`" in key_md and "`recent`" in key_md

    lo, hi = wilson_ci(1, 2)
    assert 0.09 < lo < 0.10 and 0.90 < hi < 0.91

    report_md = render_report(
        rs,
        gs,
        {"include_suspicion": False, "git_commit": "85735bf3b202936aac96e49eb53aaf75899f201e"},
        replay_metadata={"git_commit": "85735bf3b202936aac96e49eb53aaf75899f201e"},
        games_metadata={"git_commit": "85735bf3b202936aac96e49eb53aaf75899f201e"},
    )
    assert "8 villager / 6 mafia / 6 detective" in report_md
    assert "include_suspicion" in report_md
    assert "Repeated filler speeches" in report_md
    assert "Shared-game recipes" in report_md
    assert "Needed-event prompt hit rate" in report_md
    assert "Recall and vote accuracy where the needed event reached the prompt" in report_md
    assert "Post-hoc vote split: detective-check vs older-chat situations" in report_md
    assert "**`hybrid` vs `full`:**" in report_md
    assert "**Token and reply-time cost:**" in report_md
    assert "record commit `85735bf`" in report_md
    assert "qwen3:1.7b` and version 1 rules" in report_md
    assert "not logged in this replay CSV" in report_md

    # Verify post-hoc split, hit-conditioned summaries, and evidence_valid aggregation.
    split_rows = [
        {"memory_mode": "hybrid", "situation_id": "S02", "action": "vote", "older_than_recent": "false", "all_needed_in_prompt": "true", "vote_scored": "true", "reasonable_vote": "true", "evidence_valid": "false", "illegal_or_unreadable": "false", "is_retry": "false", "prompt_leak": "none", "prompt_eval_count": "500", "reply_seconds": "1.0", "retrieved_after_trim": "0", "retrieved_trimmed": "0", "dropped_chat_count": "0"},
        {"memory_mode": "hybrid", "situation_id": "S03", "action": "vote", "older_than_recent": "false", "all_needed_in_prompt": "true", "vote_scored": "true", "reasonable_vote": "true", "evidence_valid": "true", "illegal_or_unreadable": "false", "is_retry": "false", "prompt_leak": "none", "prompt_eval_count": "510", "reply_seconds": "1.0", "retrieved_after_trim": "0", "retrieved_trimmed": "0", "dropped_chat_count": "0"},
        {"memory_mode": "hybrid", "situation_id": "S17", "action": "vote", "older_than_recent": "true", "all_needed_in_prompt": "true", "vote_scored": "true", "reasonable_vote": "false", "illegal_or_unreadable": "false", "evidence_valid": "false", "is_retry": "false", "prompt_leak": "none", "prompt_eval_count": "600", "reply_seconds": "1.2", "retrieved_after_trim": "1", "retrieved_trimmed": "0", "dropped_chat_count": "0"},
        {"memory_mode": "hybrid", "situation_id": "S11", "action": "recall", "older_than_recent": "true", "all_needed_in_prompt": "false", "correct": "false", "vote_scored": "false", "illegal_or_unreadable": "false", "is_retry": "false", "prompt_leak": "none", "prompt_eval_count": "600", "reply_seconds": "1.2", "retrieved_after_trim": "1", "retrieved_trimmed": "0", "dropped_chat_count": "0"},
        {"memory_mode": "hybrid", "situation_id": "S17", "action": "recall", "older_than_recent": "true", "all_needed_in_prompt": "true", "correct": "true", "vote_scored": "false", "illegal_or_unreadable": "false", "is_retry": "false", "prompt_leak": "none", "prompt_eval_count": "600", "reply_seconds": "1.2", "retrieved_after_trim": "1", "retrieved_trimmed": "0", "dropped_chat_count": "0"},
    ]
    split_sum = summarize_replay_turns(split_rows, older_chat_vote_ids={"S17"})
    hm = split_sum["by_mode"]["hybrid"]
    assert hm["recall_when_hit"]["ok_calls"] == 1 and hm["recall_when_hit"]["calls"] == 1
    assert hm["vote_when_hit"]["ok_calls"] == 2 and hm["vote_when_hit"]["calls"] == 3
    assert hm["detective_check_votes"]["ok_calls"] == 2 and hm["detective_check_votes"]["situations"] == 2
    assert hm["older_chat_votes"]["ok_calls"] == 0 and hm["older_chat_votes"]["situations"] == 1
    assert hm["vote_evidence_checked_calls"] == 3
    assert hm["vote_invalid_evidence_calls"] == 2
    assert hm["vote_reasonable_evidence_checked_calls"] == 2
    assert hm["vote_reasonable_invalid_evidence_calls"] == 1
    ev_report_md = render_report(split_sum, gs, {"include_suspicion": False})
    assert "Evidence-valid check from saved CSV (JSON-valid votes only; malformed JSON stays under Illegal/unreadable):" in ev_report_md
    assert "`hybrid`: 2/3 invalid (1/2 scored reasonable)" in ev_report_md

    # Malformed JSON vote replies leave evidence_valid blank so they are not miscounted.
    class _BadJsonClient:
        model = "fake-eval"
        num_ctx = 4096
        num_predict = 150

        def chat(self, **kwargs: Any) -> ChatResponse:
            schema_props = (kwargs.get("json_schema") or {}).get("properties", {})
            content = "not valid json {" if "target" in schema_props else '{"answer": "P1"}'
            return ChatResponse(
                content=content,
                prompt_eval_count=100,
                eval_count=10,
                elapsed_seconds=0.1,
            )

    bad_rows, _ = run_replay(
        client=_BadJsonClient(),
        situations=load_situations()[:1],
        replay_seeds=[11],
        modes=("recent",),
        out_dir=tmp_path / "bad_json",
        use_chroma=False,
        poll_gpu=False,
    )
    bad_vote = next(r for r in bad_rows if r["action"] == "vote")
    assert bad_vote["raw_reply"] == "not valid json {"
    assert bad_vote["illegal_or_unreadable"] is True
    assert bad_vote["evidence_valid"] == ""
    bad_sum = summarize_replay_turns(bad_rows)
    assert bad_sum["by_mode"]["recent"]["illegal_or_unreadable"] == 1
    assert bad_sum["by_mode"]["recent"]["vote_evidence_checked_calls"] == 0
    assert bad_sum["by_mode"]["recent"]["vote_invalid_evidence_calls"] == 0

    # Verify needed_events_in_prompt distinguishes present vs missing speech events.
    s11 = next(s for s in load_situations() if s.id == "S11")
    personality = assign_personalities(tuple(f"P{i}" for i in range(1, s11.player_count + 1)), 1)[s11.player_id]
    r_mgr = MemoryManager("recent", include_suspicion=False)
    f_mgr = MemoryManager("full", include_suspicion=False)
    r_vp = build_vote_prompt(s11.to_player_view(), personality, memory_context=r_mgr.prepare_context(s11.to_player_view()))
    f_vp = build_vote_prompt(s11.to_player_view(), personality, memory_context=f_mgr.prepare_context(s11.to_player_view()))
    assert needed_events_in_prompt(r_vp.user, s11.events, s11.needed_event_ids, s11.player_id)[0] is False
    assert needed_events_in_prompt(f_vp.user, s11.events, s11.needed_event_ids, s11.player_id)[0] is True
