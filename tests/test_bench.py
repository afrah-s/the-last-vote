"""Offline unit tests for bench/benchmark.py and bench/prompts.py (no Ollama needed)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import urllib.error

import pytest

from bench import benchmark as bm
from bench.prompts import (
    PROMPT_ORDER,
    PROMPT_SPECS,
    VOTE_JSON_SCHEMA,
    VOTE_LEGAL_TARGETS,
    with_run_id_prefix,
)


def _make_record(
    *,
    model: str = "qwen3:4b",
    prompt_name: str = "speak_long",
    is_warmup: bool = False,
    run_number: int = 1,
    wall_seconds: float = 10.0,
    prompt_eval_count: int | None = 3000,
    prompt_eval_duration_ns: int | None = 1_500_000_000,
    eval_count: int | None = 60,
    eval_duration_ns: int | None = 3_000_000_000,
    gpu_mem_peak_mb: int | None = 3200,
    processor_split: str = "100% GPU",
    vote_json_valid: bool | None = None,
    vote_target: str = "",
    vote_legal: bool | None = None,
    reply_empty: bool = False,
    reply_cutoff: bool = False,
    contains_thinking: bool = False,
    oom_error: bool = False,
    error: str = "",
) -> bm.CallRecord:
    return bm.CallRecord(
        timestamp="2026-12-30T21:00:00",
        model=model,
        prompt_name=prompt_name,
        is_warmup=is_warmup,
        run_number=run_number,
        run_id=f"r-{run_number}",
        wall_seconds=wall_seconds,
        load_duration_ns=500_000_000 if is_warmup else 0,
        prompt_eval_count=prompt_eval_count,
        prompt_eval_duration_ns=prompt_eval_duration_ns,
        eval_count=eval_count,
        eval_duration_ns=eval_duration_ns,
        prompt_tokens_per_sec=bm.compute_tokens_per_sec(
            prompt_eval_count, prompt_eval_duration_ns
        ),
        output_tokens_per_sec=bm.compute_tokens_per_sec(eval_count, eval_duration_ns),
        baseline_gpu_mem_mb=300,
        gpu_mem_used_mb=gpu_mem_peak_mb,
        gpu_mem_peak_mb=gpu_mem_peak_mb,
        gpu_poll_samples=4,
        processor_split=processor_split,
        vote_json_valid=vote_json_valid,
        vote_target=vote_target,
        vote_legal=vote_legal,
        reply_empty=reply_empty,
        reply_cutoff=reply_cutoff,
        contains_thinking=contains_thinking,
        done_reason="stop",
        oom_error=oom_error,
        error=error,
    )


def test_prompts_structure_and_run_id_prefix() -> None:
    assert tuple(PROMPT_SPECS.keys()) == PROMPT_ORDER
    assert "enum" not in VOTE_JSON_SCHEMA["properties"]["vote"]
    assert VOTE_JSON_SCHEMA["properties"]["vote"] == {"type": "string"}
    assert VOTE_JSON_SCHEMA["properties"]["reason"] == {"type": "string"}
    assert "P3" not in VOTE_LEGAL_TARGETS

    prefixed_a = with_run_id_prefix(PROMPT_SPECS["speak_short"].system, "id-1")
    prefixed_b = with_run_id_prefix(PROMPT_SPECS["speak_short"].system, "id-2")
    assert prefixed_a.startswith("[run:id-1]\n")
    assert prefixed_b.startswith("[run:id-2]\n")
    assert prefixed_a != prefixed_b


def test_build_chat_payload_options_and_schema() -> None:
    speak_payload = bm.build_chat_payload(
        model="qwen3:4b",
        prompt_spec=PROMPT_SPECS["speak_short"],
        run_id="abc",
        num_ctx=4096,
    )
    assert speak_payload["stream"] is False
    assert speak_payload["think"] is False
    assert speak_payload["options"] == {
        "temperature": 0.7,
        "seed": 42,
        "num_predict": 150,
        "num_ctx": 4096,
    }
    assert "format" not in speak_payload
    assert speak_payload["messages"][0]["content"].startswith("[run:abc]\n")

    vote_payload = bm.build_chat_payload(
        model="qwen3:4b",
        prompt_spec=PROMPT_SPECS["vote"],
        run_id="xyz",
        num_ctx=4096,
    )
    assert vote_payload["format"] == VOTE_JSON_SCHEMA


def test_compute_tokens_per_sec() -> None:
    assert bm.compute_tokens_per_sec(100, 2_000_000_000) == pytest.approx(50.0)
    assert bm.compute_tokens_per_sec(100, 0) is None
    assert bm.compute_tokens_per_sec(None, 1_000_000_000) is None
    assert bm.compute_tokens_per_sec(100, None) is None


def test_check_vote_reply_cases() -> None:
    # Legal JSON and legal target
    assert bm.check_vote_reply(
        '{"vote": "P4", "reason": "They pushed too quickly."}', VOTE_LEGAL_TARGETS
    ) == (True, "P4", True)

    # Valid JSON schema but illegal target (self-vote P3 or dead player P7)
    assert bm.check_vote_reply(
        '{"vote": "P3", "reason": "Mistake."}', VOTE_LEGAL_TARGETS
    ) == (True, "P3", False)
    assert bm.check_vote_reply(
        '{"vote": "P7", "reason": "Dead player."}', VOTE_LEGAL_TARGETS
    ) == (True, "P7", False)

    # Malformed JSON or wrong types or blank reason
    assert bm.check_vote_reply("not json", VOTE_LEGAL_TARGETS) == (False, "", False)
    assert bm.check_vote_reply('["P1"]', VOTE_LEGAL_TARGETS) == (False, "", False)
    assert bm.check_vote_reply(
        '{"vote": "P1", "reason": "   "}', VOTE_LEGAL_TARGETS
    ) == (False, "P1", False)
    assert bm.check_vote_reply(
        '{"vote": 1, "reason": "bad type"}', VOTE_LEGAL_TARGETS
    ) == (False, "", False)


def test_analyze_reply_flags() -> None:
    assert bm.analyze_reply_flags("Hello.", "", "stop", 12, 150) == (
        False,
        False,
        False,
    )
    assert bm.analyze_reply_flags("   ", "", "stop", 0, 150) == (True, False, False)
    assert bm.analyze_reply_flags("Cut off", "", "length", 150, 150) == (
        False,
        True,
        False,
    )
    assert bm.analyze_reply_flags(
        "<think>hmm</think>Hi", "", "stop", 20, 150
    ) == (False, False, True)
    assert bm.analyze_reply_flags("Hi", "secret thought", "stop", 20, 150) == (
        False,
        False,
        True,
    )


def test_parsers_nvidia_smi_and_ollama_ps() -> None:
    assert bm.parse_nvidia_smi_memory_mb("2489\n") == 2489
    assert bm.parse_nvidia_smi_memory_mb("300\n2950\n") == 2950
    assert bm.parse_nvidia_smi_memory_mb("N/A\n") is None

    sample_ps = (
        "NAME         ID            SIZE      PROCESSOR          CONTEXT    UNTIL\n"
        "qwen3:4b     abc123def456  3.2 GB    42%/58% CPU/GPU    4096       4 minutes\n"
        "qwen3:1.7b   789xyz000111  1.8 GB    100% GPU           4096       4 minutes\n"
    )
    assert bm.parse_ollama_ps_processor(sample_ps, "qwen3:4b") == "42%/58% CPU/GPU"
    assert bm.parse_ollama_ps_processor(sample_ps, "qwen3:1.7b") == "100% GPU"
    assert bm.parse_ollama_ps_processor(sample_ps, "missing:1b") == ""
    assert bm.parse_ollama_ps_models(sample_ps) == ["qwen3:4b", "qwen3:1.7b"]


def test_summarize_excludes_warmup_and_computes_stats() -> None:
    records = [
        _make_record(prompt_name="speak_long", is_warmup=True, wall_seconds=99.0),
        _make_record(prompt_name="speak_short", run_number=1, wall_seconds=2.0, prompt_eval_count=500),
        _make_record(prompt_name="speak_short", run_number=2, wall_seconds=4.0, prompt_eval_count=510),
        _make_record(prompt_name="speak_long", run_number=1, wall_seconds=10.0, gpu_mem_peak_mb=3000),
        _make_record(prompt_name="speak_long", run_number=2, wall_seconds=12.0, gpu_mem_peak_mb=3500),
        _make_record(prompt_name="speak_long", run_number=3, wall_seconds=20.0, gpu_mem_peak_mb=3400),
        _make_record(
            prompt_name="vote",
            run_number=1,
            wall_seconds=3.0,
            vote_json_valid=True,
            vote_target="P1",
            vote_legal=True,
        ),
        _make_record(
            prompt_name="vote",
            run_number=2,
            wall_seconds=5.0,
            vote_json_valid=True,
            vote_target="P3",
            vote_legal=False,
        ),
    ]
    summaries = bm.summarize_records(records, ("qwen3:4b",))
    by_prompt = {s.prompt_name: s for s in summaries}

    sl = by_prompt["speak_long"]
    assert sl.total_runs == 3  # warmup excluded
    assert sl.median_wall_seconds == pytest.approx(12.0)
    assert sl.slowest_wall_seconds == pytest.approx(20.0)
    assert sl.peak_gpu_mem_mb == 3500

    vt = by_prompt["vote"]
    assert vt.valid_vote_json_rate == pytest.approx(1.0)
    assert vt.legal_vote_rate == pytest.approx(0.5)


def test_decision_rule_variants() -> None:
    def make_model_records(
        model: str, speak_long_s: float, legal_votes: int, oom: bool = False
    ) -> list[bm.CallRecord]:
        items = [
            _make_record(model=model, prompt_name="speak_short", wall_seconds=2.0),
            _make_record(model=model, prompt_name="speak_long", wall_seconds=speak_long_s, oom_error=oom),
        ]
        for i in range(10):
            items.append(
                _make_record(
                    model=model,
                    prompt_name="vote",
                    run_number=i + 1,
                    wall_seconds=2.0,
                    vote_json_valid=True,
                    vote_target="P1" if i < legal_votes else "P3",
                    vote_legal=i < legal_votes,
                )
            )
        return items

    # 4b passes all checks -> chosen even if 1.7b also passes.
    recs_4b_ok = make_model_records("qwen3:4b", 12.0, 9) + make_model_records(
        "qwen3:1.7b", 6.0, 10
    )
    sums = bm.summarize_records(recs_4b_ok, ("qwen3:4b", "qwen3:1.7b"))
    chosen, _ = bm.choose_model(recs_4b_ok, sums, ("qwen3:4b", "qwen3:1.7b"))
    assert chosen == "qwen3:4b"

    # 4b too slow -> falls back to 1.7b.
    recs_fallback = make_model_records("qwen3:4b", 16.0, 10) + make_model_records(
        "qwen3:1.7b", 8.0, 9
    )
    sums = bm.summarize_records(recs_fallback, ("qwen3:4b", "qwen3:1.7b"))
    chosen, checks = bm.choose_model(recs_fallback, sums, ("qwen3:4b", "qwen3:1.7b"))
    assert chosen == "qwen3:1.7b"
    assert not checks[0].passed
    assert checks[1].passed

    # 4b has OOM error -> fails even if fast.
    recs_oom = make_model_records("qwen3:4b", 8.0, 10, oom=True) + make_model_records(
        "qwen3:1.7b", 8.0, 8
    )
    sums = bm.summarize_records(recs_oom, ("qwen3:4b", "qwen3:1.7b"))
    chosen, checks = bm.choose_model(recs_oom, sums, ("qwen3:4b", "qwen3:1.7b"))
    assert chosen is None
    assert not checks[0].no_oom_ok
    assert not checks[1].legal_vote_ok


def test_model_fails_when_9_of_10_speak_long_fail() -> None:
    # 9 of 10 speak_long calls fail (1 succeeds at 10s <= 15s) -> MUST FAIL and report 9 failures.
    recs_partial_fail = [
        _make_record(model="qwen3:4b", prompt_name="speak_short", wall_seconds=2.0),
        _make_record(model="qwen3:4b", prompt_name="speak_long", run_number=1, wall_seconds=10.0),
    ]
    for i in range(2, 11):
        recs_partial_fail.append(
            _make_record(
                model="qwen3:4b",
                prompt_name="speak_long",
                run_number=i,
                wall_seconds=0.5,
                error=f"TimeoutError: call {i} failed",
            )
        )
    for i in range(10):
        recs_partial_fail.append(
            _make_record(
                model="qwen3:4b",
                prompt_name="vote",
                run_number=i + 1,
                wall_seconds=2.0,
                vote_json_valid=True,
                vote_target="P1",
                vote_legal=True,
            )
        )
    sums = bm.summarize_records(recs_partial_fail, ("qwen3:4b",))
    chosen, checks = bm.choose_model(recs_partial_fail, sums, ("qwen3:4b",))
    assert chosen is None
    assert not checks[0].passed
    assert not checks[0].all_completed_ok
    assert checks[0].failed_count == 9
    assert "9 failed measured call(s)" in checks[0].reason
    sl_summary = next(s for s in sums if s.prompt_name == "speak_long")
    assert sl_summary.ok_runs == 1
    assert sl_summary.error_runs == 9


def test_ollama_errors_are_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_urlopen(*args: object, **kwargs: object) -> object:
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(bm.urllib.request, "urlopen", fail_urlopen)
    with pytest.raises(bm.BenchmarkError, match="Could not reach Ollama"):
        bm.fetch_installed_models("http://127.0.0.1:11434")

    with pytest.raises(bm.BenchmarkError, match="ollama pull qwen3:4b"):
        bm.check_models_available(["qwen3:4b", "qwen3:1.7b"], ["qwen3:1.7b"])


def test_only_unloads_requested_models_and_rejects_foreign(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unloaded: list[str] = []
    monkeypatch.setattr(bm, "unload_model", lambda base_url, model: unloaded.append(model))

    # Foreign model loaded -> raises clear error and unloads nothing.
    monkeypatch.setattr(
        bm,
        "read_ollama_ps_output",
        lambda: (
            "NAME         ID            SIZE      PROCESSOR    CONTEXT    UNTIL\n"
            "llama3:8b    aaa111bbb222  4.9 GB    100% GPU     4096       4 minutes\n"
        ),
    )
    with pytest.raises(bm.BenchmarkError, match="llama3:8b"):
        bm.unload_requested_loaded_models("http://127.0.0.1:11434", ("qwen3:4b", "qwen3:1.7b"))
    assert unloaded == []

    # Only a requested model loaded -> unloads only that model.
    monkeypatch.setattr(
        bm,
        "read_ollama_ps_output",
        lambda: (
            "NAME          ID            SIZE      PROCESSOR    CONTEXT    UNTIL\n"
            "qwen3:1.7b    ccc333ddd444  1.4 GB    100% GPU     4096       4 minutes\n"
        ),
    )
    bm.unload_requested_loaded_models("http://127.0.0.1:11434", ("qwen3:4b", "qwen3:1.7b"))
    assert unloaded == ["qwen3:1.7b"]


def test_game_call_assumptions_are_consistent() -> None:
    # 5-player: 1M, 1D, 3V; ties Day 1 & Day 2; detective survives Nights 1-2.
    # Day 1: 5 speak_short + 5 vote; Night 1: 2 night; Day 2: 4 speak_long + 4 vote;
    # Night 2: 2 night; Day 3: 3 speak_long + 3 vote.
    assert bm.GAME_CALL_ASSUMPTIONS["5-player"] == {
        "speak_short": 5,
        "speak_long": 7,
        "vote": 16,
    }
    assert sum(bm.GAME_CALL_ASSUMPTIONS["5-player"].values()) == 28

    # 7-player: 2M, 1D, 4V; Day 1 tie, Day 2 eliminates 1M, Day 3 tie, Day 4 ends.
    # Day 1: 7 speak_short + 7 vote; Night 1: 3 night (2M+1D);
    # Day 2: 6 speak_long + 6 vote; Night 2: 2 night (1M+1D);
    # Day 3: 4 speak_long + 4 vote; Night 3: 2 night (1M+1D);
    # Day 4: 3 speak_long + 3 vote.
    assert bm.GAME_CALL_ASSUMPTIONS["7-player"] == {
        "speak_short": 7,
        "speak_long": 13,
        "vote": 27,
    }
    assert sum(bm.GAME_CALL_ASSUMPTIONS["7-player"].values()) == 47


def test_write_csv_replies_and_render_report(tmp_path: Path) -> None:
    records = [
        _make_record(model="qwen3:4b", prompt_name="speak_short", is_warmup=True, wall_seconds=7.0),
        _make_record(model="qwen3:4b", prompt_name="speak_short", wall_seconds=2.0, prompt_eval_count=500),
        _make_record(model="qwen3:4b", prompt_name="speak_long", wall_seconds=10.0, prompt_eval_count=3000),
        _make_record(
            model="qwen3:4b",
            prompt_name="vote",
            wall_seconds=3.0,
            prompt_eval_count=450,
            vote_json_valid=True,
            vote_target="P2",
            vote_legal=True,
        ),
    ]
    replies = [
        bm.ReplyRecord(
            timestamp="2026-12-30T21:00:00",
            model="qwen3:4b",
            prompt_name="speak_short",
            is_warmup=False,
            run_number=1,
            run_id="r-1",
            content="Line 1.\nLine 2.",
            thinking="",
            done_reason="stop",
            error="",
        ),
        bm.ReplyRecord(
            timestamp="2026-12-30T21:00:01",
            model="qwen3:4b",
            prompt_name="vote",
            is_warmup=False,
            run_number=1,
            run_id="v-1",
            content='{"vote": "P2", "reason": "Pushed too fast."}',
            thinking="",
            done_reason="stop",
            error="",
        ),
    ]
    csv_path = tmp_path / "20261230_210000.csv"
    replies_path = tmp_path / "20261230_210000_replies.jsonl"
    bm.write_csv(records, csv_path)
    bm.write_replies_jsonl(replies, replies_path)
    with csv_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert rows[0]["is_warmup"] == "true"

    loaded_replies = [
        json.loads(line)
        for line in replies_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(loaded_replies) == 2
    assert loaded_replies[0]["content"] == "Line 1.\nLine 2."
    assert loaded_replies[1]["content"] == '{"vote": "P2", "reason": "Pushed too fast."}'

    summaries = bm.summarize_records(records, ("qwen3:4b",))
    report = bm.render_report(
        timestamp_label="2026-12-30T21:00:00",
        csv_path=csv_path,
        replies_path=replies_path,
        model_order=("qwen3:4b",),
        runs_per_prompt=1,
        num_ctx=4096,
        records=records,
        summaries=summaries,
    )
    assert "mains power" in report.lower()
    assert "approximate" in report.lower()
    assert "5-player" in report
    assert "7-player" in report
    assert "47 calls" in report
    assert "60 pilot games" in report
    assert "Failed calls" in report
    assert "**Chosen model:** `qwen3:4b`" in report
