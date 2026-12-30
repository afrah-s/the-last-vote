"""Standalone benchmark runner for local Ollama models on AI Mafia prompts."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from bench.prompts import PROMPT_ORDER, PROMPT_SPECS, PromptSpec, with_run_id_prefix

DEFAULT_MODELS: tuple[str, ...] = ("qwen3:4b", "qwen3:1.7b")
DEFAULT_RUNS = 10
DEFAULT_NUM_CTX = 4096
DEFAULT_TEMPERATURE = 0.7
DEFAULT_SEED = 42
DEFAULT_NUM_PREDICT = 150
GPU_POLL_INTERVAL_SECONDS = 0.25
REQUEST_TIMEOUT_SECONDS = 300
PILOT_GAMES = 60

# Assumed calls per full game (internally consistent Task 01 scenarios; night
# actions are modeled as `vote`-sized JSON calls, Day 2+ speeches as `speak_long`):
# - 5-player (1M, 1D, 3V; detective survives Nights 1-2; ties on Day 1 and Day 2):
#   Day 1 (5 alive): 5 speak_short + 5 vote (tie)
#   Night 1 (5 alive: 1M, 1D, 3V): 2 night (1V killed -> 4 alive)
#   Day 2 (4 alive: 1M, 1D, 2V): 4 speak_long + 4 vote (tie)
#   Night 2 (4 alive: 1M, 1D, 2V): 2 night (1V killed -> 3 alive)
#   Day 3 (3 alive: 1M, 1D, 1V): 3 speak_long + 3 vote (elimination ends game)
#   Total: 5 speak_short + 7 speak_long + 16 vote-sized = 28 calls.
# - 7-player (2M, 1D, 4V; detective survives Nights 1-3; 1 mafia voted out Day 2):
#   Day 1 (7 alive): 7 speak_short + 7 vote (tie)
#   Night 1 (7 alive: 2M, 1D, 4V): 3 night (1V killed -> 6 alive: 2M, 1D, 3V)
#   Day 2 (6 alive: 2M, 1D, 3V): 6 speak_long + 6 vote (1M eliminated -> 5 alive: 1M, 1D, 3V)
#   Night 2 (5 alive: 1M, 1D, 3V): 2 night (1V killed -> 4 alive: 1M, 1D, 2V)
#   Day 3 (4 alive: 1M, 1D, 2V): 4 speak_long + 4 vote (tie)
#   Night 3 (4 alive: 1M, 1D, 2V): 2 night (1V killed -> 3 alive: 1M, 1D, 1V)
#   Day 4 (3 alive: 1M, 1D, 1V): 3 speak_long + 3 vote (elimination ends game)
#   Total: 7 speak_short + 13 speak_long + 27 vote-sized = 47 calls.
GAME_CALL_ASSUMPTIONS: dict[str, dict[str, int]] = {
    "5-player": {"speak_short": 5, "speak_long": 7, "vote": 16},
    "7-player": {"speak_short": 7, "speak_long": 13, "vote": 27},
}

DECISION_MAX_SPEAK_LONG_SECONDS = 15.0
DECISION_MIN_LEGAL_VOTE_RATE = 0.90

CSV_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "model",
    "prompt_name",
    "is_warmup",
    "run_number",
    "run_id",
    "wall_seconds",
    "load_duration_ns",
    "prompt_eval_count",
    "prompt_eval_duration_ns",
    "eval_count",
    "eval_duration_ns",
    "prompt_tokens_per_sec",
    "output_tokens_per_sec",
    "baseline_gpu_mem_mb",
    "gpu_mem_used_mb",
    "gpu_mem_peak_mb",
    "gpu_poll_samples",
    "processor_split",
    "vote_json_valid",
    "vote_target",
    "vote_legal",
    "reply_empty",
    "reply_cutoff",
    "contains_thinking",
    "done_reason",
    "oom_error",
    "error",
)

_OOM_PATTERNS: tuple[str, ...] = (
    "out of memory",
    "cudamalloc",
    "cuda error",
    "not enough memory",
    "failed to allocate",
    "oom",
)
_THINK_TAG_RE = re.compile(r"</?think\b[^>]*>", re.IGNORECASE)


class BenchmarkError(RuntimeError):
    """Raised when Ollama is unreachable or a requested model is unavailable."""


@dataclass(frozen=True)
class CallRecord:
    timestamp: str
    model: str
    prompt_name: str
    is_warmup: bool
    run_number: int
    run_id: str
    wall_seconds: float
    load_duration_ns: int | None
    prompt_eval_count: int | None
    prompt_eval_duration_ns: int | None
    eval_count: int | None
    eval_duration_ns: int | None
    prompt_tokens_per_sec: float | None
    output_tokens_per_sec: float | None
    baseline_gpu_mem_mb: int | None
    gpu_mem_used_mb: int | None
    gpu_mem_peak_mb: int | None
    gpu_poll_samples: int
    processor_split: str
    vote_json_valid: bool | None
    vote_target: str
    vote_legal: bool | None
    reply_empty: bool
    reply_cutoff: bool
    contains_thinking: bool
    done_reason: str
    oom_error: bool
    error: str

    def to_csv_row(self) -> dict[str, str]:
        return {
            "timestamp": self.timestamp,
            "model": self.model,
            "prompt_name": self.prompt_name,
            "is_warmup": _fmt_bool(self.is_warmup),
            "run_number": str(self.run_number),
            "run_id": self.run_id,
            "wall_seconds": f"{self.wall_seconds:.4f}",
            "load_duration_ns": _fmt_opt_int(self.load_duration_ns),
            "prompt_eval_count": _fmt_opt_int(self.prompt_eval_count),
            "prompt_eval_duration_ns": _fmt_opt_int(self.prompt_eval_duration_ns),
            "eval_count": _fmt_opt_int(self.eval_count),
            "eval_duration_ns": _fmt_opt_int(self.eval_duration_ns),
            "prompt_tokens_per_sec": _fmt_opt_float(self.prompt_tokens_per_sec),
            "output_tokens_per_sec": _fmt_opt_float(self.output_tokens_per_sec),
            "baseline_gpu_mem_mb": _fmt_opt_int(self.baseline_gpu_mem_mb),
            "gpu_mem_used_mb": _fmt_opt_int(self.gpu_mem_used_mb),
            "gpu_mem_peak_mb": _fmt_opt_int(self.gpu_mem_peak_mb),
            "gpu_poll_samples": str(self.gpu_poll_samples),
            "processor_split": self.processor_split,
            "vote_json_valid": _fmt_opt_bool(self.vote_json_valid),
            "vote_target": self.vote_target,
            "vote_legal": _fmt_opt_bool(self.vote_legal),
            "reply_empty": _fmt_bool(self.reply_empty),
            "reply_cutoff": _fmt_bool(self.reply_cutoff),
            "contains_thinking": _fmt_bool(self.contains_thinking),
            "done_reason": self.done_reason,
            "oom_error": _fmt_bool(self.oom_error),
            "error": self.error,
        }


@dataclass(frozen=True)
class PromptSummary:
    model: str
    prompt_name: str
    total_runs: int
    ok_runs: int
    error_runs: int
    oom_runs: int
    median_prompt_tokens: float | None
    median_wall_seconds: float | None
    slowest_wall_seconds: float | None
    median_prompt_tps: float | None
    median_output_tps: float | None
    peak_gpu_mem_mb: int | None
    processor_splits: tuple[str, ...]
    valid_vote_json_rate: float | None
    legal_vote_rate: float | None
    empty_count: int
    cutoff_count: int
    thinking_count: int


@dataclass(frozen=True)
class ReplyRecord:
    """Full generated reply text saved separately from the CSV."""

    timestamp: str
    model: str
    prompt_name: str
    is_warmup: bool
    run_number: int
    run_id: str
    content: str
    thinking: str
    done_reason: str
    error: str

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "model": self.model,
            "prompt_name": self.prompt_name,
            "is_warmup": self.is_warmup,
            "run_number": self.run_number,
            "run_id": self.run_id,
            "content": self.content,
            "thinking": self.thinking,
            "done_reason": self.done_reason,
            "error": self.error,
        }


@dataclass(frozen=True)
class DecisionCheck:
    model: str
    passed: bool
    failed_count: int
    all_completed_ok: bool
    speak_long_median_s: float | None
    speak_long_ok: bool
    legal_vote_rate: float | None
    legal_vote_ok: bool
    oom_count: int
    no_oom_ok: bool
    reason: str


def _fmt_bool(value: bool) -> str:
    return "true" if value else "false"


def _fmt_opt_bool(value: bool | None) -> str:
    if value is None:
        return ""
    return _fmt_bool(value)


def _fmt_opt_int(value: int | None) -> str:
    return "" if value is None else str(value)


def _fmt_opt_float(value: float | None, decimals: int = 2) -> str:
    return "" if value is None else f"{value:.{decimals}f}"


def get_ollama_base_url() -> str:
    raw = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip()
    if not raw:
        raw = "http://127.0.0.1:11434"
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw.rstrip("/")


def compute_tokens_per_sec(
    token_count: int | None, duration_ns: int | None
) -> float | None:
    """Compute tokens/sec from Ollama count and nanosecond duration."""
    if token_count is None or duration_ns is None or duration_ns <= 0:
        return None
    return token_count / (duration_ns / 1_000_000_000)


def is_oom_error(message: str) -> bool:
    lowered = message.lower()
    return any(pattern in lowered for pattern in _OOM_PATTERNS)


def check_vote_reply(
    content: str, legal_targets: tuple[str, ...]
) -> tuple[bool, str, bool]:
    """Validate a vote reply JSON string and target legality.

    Returns `(json_valid, parsed_target, is_legal)`.
    """
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return (False, "", False)

    if not isinstance(parsed, dict):
        return (False, "", False)

    vote = parsed.get("vote")
    reason = parsed.get("reason")
    if (
        not isinstance(vote, str)
        or not isinstance(reason, str)
        or not vote.strip()
        or not reason.strip()
    ):
        return (False, vote if isinstance(vote, str) else "", False)

    is_legal = vote in legal_targets
    return (True, vote, is_legal)


def analyze_reply_flags(
    content: str,
    thinking: str,
    done_reason: str,
    eval_count: int | None,
    num_predict: int,
) -> tuple[bool, bool, bool]:
    """Return `(reply_empty, reply_cutoff, contains_thinking)`."""
    reply_empty = not content.strip()
    reply_cutoff = done_reason == "length" or (
        eval_count is not None and eval_count >= num_predict and done_reason != "stop"
    )
    contains_thinking = bool(thinking.strip()) or bool(_THINK_TAG_RE.search(content))
    return (reply_empty, reply_cutoff, contains_thinking)


def parse_nvidia_smi_memory_mb(output: str) -> int | None:
    """Parse `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`."""
    values: list[int] = []
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        first_token = stripped.split(",")[0].strip()
        try:
            values.append(int(first_token))
        except ValueError:
            continue
    return max(values) if values else None


def read_gpu_memory_mb() -> int | None:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    return parse_nvidia_smi_memory_mb(completed.stdout)


class GpuMemoryPoller:
    """Polls `nvidia-smi` periodically during a single model call."""

    def __init__(self, interval_seconds: float = GPU_POLL_INTERVAL_SECONDS) -> None:
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._samples: list[int] = []
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> int | None:
        value = read_gpu_memory_mb()
        if value is not None:
            with self._lock:
                self._samples.append(value)
        return value

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            self._sample()

    def start(self) -> None:
        self._sample()
        self._thread.start()

    def stop(self) -> tuple[int | None, int | None, int]:
        """Stop polling and return `(final_mb, peak_mb, sample_count)`."""
        self._stop.set()
        self._thread.join(timeout=5)
        final_mb = self._sample()
        with self._lock:
            samples = list(self._samples)
        peak_mb = max(samples) if samples else None
        return (final_mb, peak_mb, len(samples))


def parse_ollama_ps_processor(output: str, model: str) -> str:
    """Extract the PROCESSOR column for `model` from `ollama ps` output."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if len(lines) < 2:
        return ""
    for line in lines[1:]:
        cols = re.split(r"\s{2,}", line)
        if len(cols) >= 4 and _model_names_match(cols[0], model):
            return cols[3]
    return ""


def parse_ollama_ps_models(output: str) -> list[str]:
    """List loaded model names from `ollama ps` output."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    models: list[str] = []
    for line in lines[1:]:
        cols = re.split(r"\s{2,}", line)
        if cols:
            models.append(cols[0])
    return models


def _model_names_match(candidate: str, requested: str) -> bool:
    if candidate == requested:
        return True
    if ":" not in requested and candidate == f"{requested}:latest":
        return True
    return False


def read_ollama_ps_output() -> str:
    try:
        completed = subprocess.run(
            ["ollama", "ps"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if completed.returncode != 0:
        return ""
    return completed.stdout


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = response.read().decode("utf-8")
    return json.loads(body) if body.strip() else {}


def fetch_installed_models(base_url: str) -> list[str]:
    """Query `/api/tags` and raise `BenchmarkError` if Ollama is unreachable."""
    url = f"{base_url}/api/tags"
    try:
        data = _http_json(url, method="GET", timeout=10)
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise BenchmarkError(
            f"Could not reach Ollama at {base_url}. "
            f"Make sure Ollama is running (e.g. `ollama serve`). Details: {exc}"
        ) from exc

    raw_models = data.get("models", [])
    names: list[str] = []
    if isinstance(raw_models, list):
        for entry in raw_models:
            if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                names.append(entry["name"])
    return names


def check_models_available(requested: list[str], installed: list[str]) -> None:
    """Raise `BenchmarkError` if any requested model is not pulled locally."""
    missing = [
        model
        for model in requested
        if not any(_model_names_match(item, model) for item in installed)
    ]
    if missing:
        pulls = ", ".join(f"`ollama pull {m}`" for m in missing)
        available = ", ".join(installed) if installed else "none"
        raise BenchmarkError(
            f"Missing Ollama model(s): {', '.join(missing)}. "
            f"Pull them first with: {pulls}. "
            f"Currently available: {available}."
        )


def unload_model(base_url: str, model: str) -> None:
    """Unload a model via `/api/generate` with `keep_alive: 0` (fallback `ollama stop`)."""
    try:
        _http_json(
            f"{base_url}/api/generate",
            method="POST",
            payload={"model": model, "keep_alive": 0},
            timeout=30,
        )
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        pass

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        loaded = parse_ollama_ps_models(read_ollama_ps_output())
        if not any(_model_names_match(item, model) for item in loaded):
            return
        time.sleep(0.25)

    try:
        subprocess.run(
            ["ollama", "stop", model],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        pass


def check_no_foreign_models_loaded(
    requested: list[str] | tuple[str, ...], loaded: list[str]
) -> None:
    """Raise `BenchmarkError` if any model outside `--models` is currently loaded."""
    foreign = [
        model
        for model in loaded
        if not any(_model_names_match(model, req) for req in requested)
    ]
    if foreign:
        stops = ", ".join(f"`ollama stop {m}`" for m in foreign)
        raise BenchmarkError(
            f"Another Ollama model is already loaded: {', '.join(foreign)}. "
            f"Please unload it first ({stops}) so it cannot skew GPU memory or timing numbers."
        )


def unload_requested_loaded_models(
    base_url: str, requested: list[str] | tuple[str, ...]
) -> None:
    """Check no foreign models are loaded, then unload only models in `requested`."""
    loaded = parse_ollama_ps_models(read_ollama_ps_output())
    check_no_foreign_models_loaded(requested, loaded)
    for model in loaded:
        if any(_model_names_match(model, req) for req in requested):
            unload_model(base_url, model)


def build_chat_payload(
    *,
    model: str,
    prompt_spec: PromptSpec,
    run_id: str,
    num_ctx: int,
    temperature: float = DEFAULT_TEMPERATURE,
    seed: int = DEFAULT_SEED,
    num_predict: int = DEFAULT_NUM_PREDICT,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": with_run_id_prefix(prompt_spec.system, run_id),
            },
            {"role": "user", "content": prompt_spec.user},
        ],
        "stream": False,
        "think": False,
        "options": {
            "temperature": temperature,
            "seed": seed,
            "num_predict": num_predict,
            "num_ctx": num_ctx,
        },
    }
    if prompt_spec.json_schema is not None:
        payload["format"] = prompt_spec.json_schema
    return payload


def run_single_call(
    *,
    base_url: str,
    model: str,
    prompt_spec: PromptSpec,
    is_warmup: bool,
    run_number: int,
    run_id: str,
    num_ctx: int,
    baseline_gpu_mem_mb: int | None,
    poll_interval: float = GPU_POLL_INTERVAL_SECONDS,
) -> tuple[CallRecord, ReplyRecord]:
    payload = build_chat_payload(
        model=model,
        prompt_spec=prompt_spec,
        run_id=run_id,
        num_ctx=num_ctx,
    )
    poller = GpuMemoryPoller(interval_seconds=poll_interval)
    poller.start()
    timestamp = datetime.now().isoformat(timespec="seconds")
    start = time.perf_counter()

    response_data: dict[str, Any] = {}
    error_text = ""
    oom = False

    try:
        response_data = _http_json(
            f"{base_url}/api/chat",
            method="POST",
            payload=payload,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")
        except OSError:
            pass
        error_text = f"HTTP {exc.code}: {body or exc.reason}"
        oom = is_oom_error(error_text)
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        error_text = f"{type(exc).__name__}: {exc}"
        oom = is_oom_error(error_text)
    finally:
        wall_seconds = time.perf_counter() - start
        gpu_final_mb, gpu_peak_mb, gpu_samples = poller.stop()

    processor_split = parse_ollama_ps_processor(read_ollama_ps_output(), model)

    if error_text:
        return (
            CallRecord(
                timestamp=timestamp,
                model=model,
                prompt_name=prompt_spec.name,
                is_warmup=is_warmup,
                run_number=run_number,
                run_id=run_id,
                wall_seconds=wall_seconds,
                load_duration_ns=None,
                prompt_eval_count=None,
                prompt_eval_duration_ns=None,
                eval_count=None,
                eval_duration_ns=None,
                prompt_tokens_per_sec=None,
                output_tokens_per_sec=None,
                baseline_gpu_mem_mb=baseline_gpu_mem_mb,
                gpu_mem_used_mb=gpu_final_mb,
                gpu_mem_peak_mb=gpu_peak_mb,
                gpu_poll_samples=gpu_samples,
                processor_split=processor_split,
                vote_json_valid=False if prompt_spec.legal_targets is not None else None,
                vote_target="",
                vote_legal=False if prompt_spec.legal_targets is not None else None,
                reply_empty=True,
                reply_cutoff=False,
                contains_thinking=False,
                done_reason="",
                oom_error=oom,
                error=error_text,
            ),
            ReplyRecord(
                timestamp=timestamp,
                model=model,
                prompt_name=prompt_spec.name,
                is_warmup=is_warmup,
                run_number=run_number,
                run_id=run_id,
                content="",
                thinking="",
                done_reason="",
                error=error_text,
            ),
        )

    message = response_data.get("message") or {}
    content = message.get("content") if isinstance(message.get("content"), str) else ""
    thinking = (
        message.get("thinking") if isinstance(message.get("thinking"), str) else ""
    )
    done_reason = (
        response_data.get("done_reason")
        if isinstance(response_data.get("done_reason"), str)
        else ""
    )
    load_ns = _opt_int(response_data.get("load_duration"))
    prompt_count = _opt_int(response_data.get("prompt_eval_count"))
    prompt_ns = _opt_int(response_data.get("prompt_eval_duration"))
    eval_count = _opt_int(response_data.get("eval_count"))
    eval_ns = _opt_int(response_data.get("eval_duration"))

    reply_empty, reply_cutoff, contains_thinking = analyze_reply_flags(
        content=content,
        thinking=thinking,
        done_reason=done_reason,
        eval_count=eval_count,
        num_predict=DEFAULT_NUM_PREDICT,
    )

    if prompt_spec.legal_targets is not None:
        vote_json_valid, vote_target, vote_legal = check_vote_reply(
            content, prompt_spec.legal_targets
        )
    else:
        vote_json_valid, vote_target, vote_legal = (None, "", None)

    return (
        CallRecord(
            timestamp=timestamp,
            model=model,
            prompt_name=prompt_spec.name,
            is_warmup=is_warmup,
            run_number=run_number,
            run_id=run_id,
            wall_seconds=wall_seconds,
            load_duration_ns=load_ns,
            prompt_eval_count=prompt_count,
            prompt_eval_duration_ns=prompt_ns,
            eval_count=eval_count,
            eval_duration_ns=eval_ns,
            prompt_tokens_per_sec=compute_tokens_per_sec(prompt_count, prompt_ns),
            output_tokens_per_sec=compute_tokens_per_sec(eval_count, eval_ns),
            baseline_gpu_mem_mb=baseline_gpu_mem_mb,
            gpu_mem_used_mb=gpu_final_mb,
            gpu_mem_peak_mb=gpu_peak_mb,
            gpu_poll_samples=gpu_samples,
            processor_split=processor_split,
            vote_json_valid=vote_json_valid,
            vote_target=vote_target,
            vote_legal=vote_legal,
            reply_empty=reply_empty,
            reply_cutoff=reply_cutoff,
            contains_thinking=contains_thinking,
            done_reason=done_reason,
            oom_error=False,
            error="",
        ),
        ReplyRecord(
            timestamp=timestamp,
            model=model,
            prompt_name=prompt_spec.name,
            is_warmup=is_warmup,
            run_number=run_number,
            run_id=run_id,
            content=content,
            thinking=thinking,
            done_reason=done_reason,
            error="",
        ),
    )


def _opt_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def summarize_records(
    records: list[CallRecord], model_order: tuple[str, ...]
) -> list[PromptSummary]:
    """Aggregate measured (non-warmup) call records per model and prompt."""
    grouped: dict[tuple[str, str], list[CallRecord]] = defaultdict(list)
    for record in records:
        if record.is_warmup:
            continue
        grouped[(record.model, record.prompt_name)].append(record)

    summaries: list[PromptSummary] = []
    for model in model_order:
        for prompt_name in PROMPT_ORDER:
            items = grouped.get((model, prompt_name), [])
            if not items:
                continue
            ok_items = [item for item in items if not item.error]
            prompt_tokens = [
                item.prompt_eval_count
                for item in ok_items
                if item.prompt_eval_count is not None
            ]
            wall_times = [item.wall_seconds for item in ok_items]
            prompt_tps = [
                item.prompt_tokens_per_sec
                for item in ok_items
                if item.prompt_tokens_per_sec is not None
            ]
            output_tps = [
                item.output_tokens_per_sec
                for item in ok_items
                if item.output_tokens_per_sec is not None
            ]
            gpu_peaks = [
                item.gpu_mem_peak_mb
                for item in items
                if item.gpu_mem_peak_mb is not None
            ]
            splits = tuple(
                dict.fromkeys(
                    item.processor_split for item in items if item.processor_split
                )
            )
            vote_items = [item for item in items if item.vote_json_valid is not None]
            valid_json_rate = (
                sum(1 for item in vote_items if item.vote_json_valid) / len(vote_items)
                if vote_items
                else None
            )
            legal_vote_rate = (
                sum(1 for item in vote_items if item.vote_legal) / len(vote_items)
                if vote_items
                else None
            )

            summaries.append(
                PromptSummary(
                    model=model,
                    prompt_name=prompt_name,
                    total_runs=len(items),
                    ok_runs=len(ok_items),
                    error_runs=len(items) - len(ok_items),
                    oom_runs=sum(1 for item in items if item.oom_error),
                    median_prompt_tokens=(
                        statistics.median(prompt_tokens) if prompt_tokens else None
                    ),
                    median_wall_seconds=(
                        statistics.median(wall_times) if wall_times else None
                    ),
                    slowest_wall_seconds=max(wall_times) if wall_times else None,
                    median_prompt_tps=(
                        statistics.median(prompt_tps) if prompt_tps else None
                    ),
                    median_output_tps=(
                        statistics.median(output_tps) if output_tps else None
                    ),
                    peak_gpu_mem_mb=max(gpu_peaks) if gpu_peaks else None,
                    processor_splits=splits,
                    valid_vote_json_rate=valid_json_rate,
                    legal_vote_rate=legal_vote_rate,
                    empty_count=sum(1 for item in items if item.reply_empty),
                    cutoff_count=sum(1 for item in items if item.reply_cutoff),
                    thinking_count=sum(1 for item in items if item.contains_thinking),
                )
            )
    return summaries


def evaluate_model(
    model: str, records: list[CallRecord], summaries: list[PromptSummary]
) -> DecisionCheck:
    """Evaluate one model against the task decision rule.

    A model passes only if every measured call completed with no error (in
    addition to the speed, legal-vote, and zero-OOM checks).
    """
    by_prompt = {s.prompt_name: s for s in summaries if s.model == model}
    measured = [r for r in records if r.model == model and not r.is_warmup]
    speak_long = by_prompt.get("speak_long")
    vote = by_prompt.get("vote")
    oom_count = sum(1 for r in records if r.model == model and r.oom_error)
    failed_count = sum(1 for r in measured if r.error)
    missing_prompts = [p for p in PROMPT_ORDER if p not in by_prompt]

    all_completed_ok = bool(measured) and failed_count == 0 and not missing_prompts

    speak_long_median = speak_long.median_wall_seconds if speak_long else None
    speak_long_ok = (
        speak_long is not None
        and speak_long.error_runs == 0
        and speak_long.ok_runs > 0
        and speak_long_median is not None
        and speak_long_median <= DECISION_MAX_SPEAK_LONG_SECONDS
    )

    legal_vote_rate = vote.legal_vote_rate if vote else None
    legal_vote_ok = (
        vote is not None
        and legal_vote_rate is not None
        and legal_vote_rate >= DECISION_MIN_LEGAL_VOTE_RATE
    )

    no_oom_ok = oom_count == 0
    passed = all_completed_ok and speak_long_ok and legal_vote_ok and no_oom_ok

    reasons: list[str] = []
    if not all_completed_ok:
        if not measured:
            reasons.append("no measured calls")
        if failed_count > 0:
            reasons.append(f"{failed_count} failed measured call(s)")
        if missing_prompts:
            reasons.append(f"missing prompt(s): {', '.join(missing_prompts)}")
    if not speak_long_ok:
        if speak_long_median is None:
            reasons.append("no valid speak_long measurement")
        elif speak_long is not None and speak_long.error_runs > 0:
            reasons.append(
                f"speak_long had {speak_long.error_runs}/{speak_long.total_runs} failed call(s)"
            )
        else:
            reasons.append(
                f"speak_long median {speak_long_median:.2f}s > "
                f"{DECISION_MAX_SPEAK_LONG_SECONDS:.0f}s"
            )
    if not legal_vote_ok:
        if legal_vote_rate is None:
            reasons.append("no vote measurement")
        else:
            reasons.append(
                f"legal-vote rate {legal_vote_rate * 100:.1f}% < "
                f"{DECISION_MIN_LEGAL_VOTE_RATE * 100:.0f}%"
            )
    if not no_oom_ok:
        reasons.append(f"{oom_count} OOM error(s)")

    if passed:
        reason = (
            f"passed all checks (0 failed calls, speak_long median "
            f"{speak_long_median:.2f}s <= 15s, legal votes {legal_vote_rate * 100:.1f}% "
            f">= 90%, 0 OOM errors)"
        )
    else:
        reason = "failed: " + "; ".join(reasons)

    return DecisionCheck(
        model=model,
        passed=passed,
        failed_count=failed_count,
        all_completed_ok=all_completed_ok,
        speak_long_median_s=speak_long_median,
        speak_long_ok=speak_long_ok,
        legal_vote_rate=legal_vote_rate,
        legal_vote_ok=legal_vote_ok,
        oom_count=oom_count,
        no_oom_ok=no_oom_ok,
        reason=reason,
    )


def choose_model(
    records: list[CallRecord],
    summaries: list[PromptSummary],
    model_order: tuple[str, ...],
) -> tuple[str | None, list[DecisionCheck]]:
    """Apply the task decision rule (`qwen3:4b` first, then `qwen3:1.7b`)."""
    preferred_order: list[str] = []
    for target in DEFAULT_MODELS:
        if target in model_order:
            preferred_order.append(target)
    for model in model_order:
        if model not in preferred_order:
            preferred_order.append(model)

    checks = [
        evaluate_model(model, records, summaries) for model in preferred_order
    ]
    chosen = next((check.model for check in checks if check.passed), None)
    return (chosen, checks)


def estimate_game_seconds(
    summaries: list[PromptSummary], model: str, call_counts: dict[str, int]
) -> float | None:
    by_prompt = {s.prompt_name: s for s in summaries if s.model == model}
    total = 0.0
    for prompt_name, count in call_counts.items():
        summary = by_prompt.get(prompt_name)
        if summary is None or summary.median_wall_seconds is None:
            return None
        total += count * summary.median_wall_seconds
    return total


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "N/A"
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, rem = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {rem:.0f}s"
    hours, mins = divmod(int(minutes), 60)
    return f"{hours}h {mins}m"


def write_csv(records: list[CallRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for record in records:
            writer.writerow(record.to_csv_row())


def write_replies_jsonl(replies: list[ReplyRecord], path: Path) -> None:
    """Write full reply text records as UTF-8 JSONL (gitignored)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for reply in replies:
            handle.write(json.dumps(reply.to_json_dict(), ensure_ascii=False) + "\n")


def render_report(
    *,
    timestamp_label: str,
    csv_path: Path,
    replies_path: Path,
    model_order: tuple[str, ...],
    runs_per_prompt: int,
    num_ctx: int,
    records: list[CallRecord],
    summaries: list[PromptSummary],
) -> str:
    chosen, checks = choose_model(records, summaries, model_order)
    warmups = [r for r in records if r.is_warmup]

    lines: list[str] = [
        "# Local Model Benchmark Report (TASK-02)",
        "",
        f"- **Timestamp:** {timestamp_label}",
        f"- **Models tested:** {', '.join(f'`{m}`' for m in model_order)}",
        f"- **Measured runs per prompt:** {runs_per_prompt} (1 warm-up per model excluded from stats)",
        f"- **Parameters:** `num_ctx={num_ctx}`, `num_predict={DEFAULT_NUM_PREDICT}`, "
        f"`temperature={DEFAULT_TEMPERATURE}`, `seed={DEFAULT_SEED}`, `stream=false`, `think=false`",
        "- **Vote format:** Ollama JSON schema requiring plain strings `vote` and `reason` (no target enum)",
        "- **Power:** Laptop on mains power",
        f"- **GPU memory sampling:** `nvidia-smi` polled every ~{GPU_POLL_INTERVAL_SECONDS:.2f}s during each call, plus baseline before model load",
        f"- **Raw CSV (gitignored):** `{csv_path.as_posix()}`",
        f"- **Full replies JSONL (gitignored):** `{replies_path.as_posix()}`",
        "",
        "## Warm-up calls (excluded from statistics)",
        "",
        "| Model | Baseline GPU (MB) | Warm-up load (s) | Warm-up wall (s) | Prompt tokens | Processor split | Error |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]

    for w in warmups:
        load_s = (
            f"{w.load_duration_ns / 1e9:.2f}" if w.load_duration_ns is not None else "N/A"
        )
        base_mb = str(w.baseline_gpu_mem_mb) if w.baseline_gpu_mem_mb is not None else "N/A"
        ptok = str(w.prompt_eval_count) if w.prompt_eval_count is not None else "N/A"
        split = w.processor_split or "N/A"
        err = w.error.replace("|", "/") if w.error else ""
        lines.append(
            f"| `{w.model}` | {base_mb} | {load_s} | {w.wall_seconds:.2f} | {ptok} | {split} | {err} |"
        )

    lines.extend(
        [
            "",
            "## Measured results",
            "",
            "| Model | Prompt | OK / Total | Failed | Median prompt tok | Median time (s) | Slowest (s) | Median prompt tok/s | Median output tok/s | Peak GPU (MB) | CPU/GPU split | Valid JSON | Legal vote | Empty | Cutoff | Thinking | OOM |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for s in summaries:
        med_ptok = f"{s.median_prompt_tokens:.0f}" if s.median_prompt_tokens is not None else "N/A"
        med_s = f"{s.median_wall_seconds:.2f}" if s.median_wall_seconds is not None else "N/A"
        max_s = f"{s.slowest_wall_seconds:.2f}" if s.slowest_wall_seconds is not None else "N/A"
        ptps = f"{s.median_prompt_tps:.1f}" if s.median_prompt_tps is not None else "N/A"
        otps = f"{s.median_output_tps:.1f}" if s.median_output_tps is not None else "N/A"
        gpu = str(s.peak_gpu_mem_mb) if s.peak_gpu_mem_mb is not None else "N/A"
        split = "; ".join(s.processor_splits) if s.processor_splits else "N/A"
        vjson = (
            f"{s.valid_vote_json_rate * 100:.1f}%"
            if s.valid_vote_json_rate is not None
            else "-"
        )
        vlegal = (
            f"{s.legal_vote_rate * 100:.1f}%" if s.legal_vote_rate is not None else "-"
        )
        lines.append(
            f"| `{s.model}` | `{s.prompt_name}` | {s.ok_runs}/{s.total_runs} | {s.error_runs} | "
            f"{med_ptok} | {med_s} | {max_s} | {ptps} | {otps} | {gpu} | {split} | "
            f"{vjson} | {vlegal} | {s.empty_count} | {s.cutoff_count} | "
            f"{s.thinking_count} | {s.oom_runs} |"
        )

    lines.extend(
        [
            "",
            "### Prompt token target check",
            "",
            "Expected ranges: `speak_short` ~500 tokens, `speak_long` 2700–3300 tokens.",
            "",
        ]
    )
    for s in summaries:
        if s.prompt_name == "speak_short" and s.median_prompt_tokens is not None:
            status = "OK" if 400 <= s.median_prompt_tokens <= 650 else "CHECK"
            lines.append(
                f"- `{s.model}` `speak_short`: {s.median_prompt_tokens:.0f} tokens ({status})"
            )
        elif s.prompt_name == "speak_long" and s.median_prompt_tokens is not None:
            status = "OK" if 2700 <= s.median_prompt_tokens <= 3300 else "OUT OF RANGE"
            lines.append(
                f"- `{s.model}` `speak_long`: {s.median_prompt_tokens:.0f} tokens ({status})"
            )

    lines.extend(
        [
            "",
            "## Approximate game time estimates (using median wall-clock reply times)",
            "",
            "These figures are **approximate** (night actions are modeled as `vote`-sized JSON calls, "
            "and all Day 2+ speeches use `speak_long` as a conservative upper-bound proxy).",
            "",
            "Assumed internally consistent Task 01 scenarios:",
            "",
            "- **5-player game (28 calls; approximate):** `1M, 1D, 3V`; detective survives Nights 1–2; ties on Day 1 and Day 2.",
            "  - Day 1 (`5` alive): `5 speak_short + 5 vote` (tie → `5` alive); Night 1 (`1M + 1D`): `2 night` (`1V` killed → `4` alive: `1M, 1D, 2V`).",
            "  - Day 2 (`4` alive): `4 speak_long + 4 vote` (tie → `4` alive); Night 2 (`1M + 1D`): `2 night` (`1V` killed → `3` alive: `1M, 1D, 1V`).",
            "  - Day 3 (`3` alive): `3 speak_long + 3 vote` (elimination ends the game).",
            "  - Total: **5 `speak_short`, 7 `speak_long`, 16 `vote`-sized** (12 votes + 4 night actions).",
            "- **7-player game (47 calls; approximate):** `2M, 1D, 4V`; detective survives Nights 1–3; ties on Day 1 and Day 3; 1 mafia eliminated Day 2.",
            "  - Day 1 (`7` alive): `7 speak_short + 7 vote` (tie → `7` alive); Night 1 (`2M + 1D`): `3 night` (`1V` killed → `6` alive: `2M, 1D, 3V`).",
            "  - Day 2 (`6` alive): `6 speak_long + 6 vote` (`1M` eliminated → `5` alive: `1M, 1D, 3V`); Night 2 (`1M + 1D`): `2 night` (`1V` killed → `4` alive: `1M, 1D, 2V`).",
            "  - Day 3 (`4` alive): `4 speak_long + 4 vote` (tie → `4` alive); Night 3 (`1M + 1D`): `2 night` (`1V` killed → `3` alive: `1M, 1D, 1V`).",
            "  - Day 4 (`3` alive): `3 speak_long + 3 vote` (elimination ends the game).",
            "  - Total: **7 `speak_short`, 13 `speak_long`, 27 `vote`-sized** (20 votes + 7 night actions).",
            "",
            "| Model | Setup | 1 game (approx.) | 60 pilot games (approx.) |",
            "| --- | --- | ---: | ---: |",
        ]
    )

    for model in model_order:
        for setup_name, counts in GAME_CALL_ASSUMPTIONS.items():
            one_game = estimate_game_seconds(summaries, model, counts)
            pilot = one_game * PILOT_GAMES if one_game is not None else None
            lines.append(
                f"| `{model}` | {setup_name} ({sum(counts.values())} calls) | "
                f"{_fmt_duration(one_game)} | {_fmt_duration(pilot)} |"
            )

    lines.extend(
        [
            "",
            "## Model decision",
            "",
            "Rule: choose `qwen3:4b` if all measured calls completed (0 failures), median "
            "`speak_long` <= 15s, legal-vote rate >= 90%, and 0 OOM errors; otherwise apply "
            "the same checks to `qwen3:1.7b`.",
            "",
            "| Model | Failed calls | `speak_long` median <= 15s | Legal votes >= 90% | 0 OOM errors | Verdict |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )

    for check in checks:
        fc = f"{check.failed_count} ({'PASS' if check.all_completed_ok else 'FAIL'})"
        sl = (
            f"{check.speak_long_median_s:.2f}s ({'PASS' if check.speak_long_ok else 'FAIL'})"
            if check.speak_long_median_s is not None
            else "N/A (FAIL)"
        )
        lv = (
            f"{check.legal_vote_rate * 100:.1f}% ({'PASS' if check.legal_vote_ok else 'FAIL'})"
            if check.legal_vote_rate is not None
            else "N/A (FAIL)"
        )
        oom = f"{check.oom_count} ({'PASS' if check.no_oom_ok else 'FAIL'})"
        verdict = "PASS" if check.passed else "FAIL"
        lines.append(f"| `{check.model}` | {fc} | {sl} | {lv} | {oom} | {verdict} |")

    lines.append("")
    if chosen is not None:
        chosen_check = next(c for c in checks if c.model == chosen)
        other_notes = [
            f"`{c.model}` {c.reason}" for c in checks if c.model != chosen
        ]
        summary_line = f"**Chosen model:** `{chosen}` — {chosen_check.reason}."
        if other_notes:
            summary_line += " Other tested: " + "; ".join(other_notes) + "."
        lines.append(summary_line)
    else:
        details = "; ".join(f"`{c.model}` {c.reason}" for c in checks)
        lines.append(
            f"**Chosen model:** none — both/all models failed the decision rule ({details}). "
            "Stop here; do not tune further in this task."
        )

    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    *,
    models: list[str],
    runs: int,
    num_ctx: int,
    base_url: str | None = None,
    results_dir: Path = Path("bench/results"),
) -> tuple[Path, Path, Path, str | None]:
    if runs < 1:
        raise ValueError(f"--runs must be >= 1, got {runs}.")
    if num_ctx < 1:
        raise ValueError(f"--num-ctx must be >= 1, got {num_ctx}.")
    if not models:
        raise ValueError("--models must include at least one model.")

    resolved_url = base_url or get_ollama_base_url()
    installed = fetch_installed_models(resolved_url)
    check_models_available(models, installed)
    check_no_foreign_models_loaded(models, parse_ollama_ps_models(read_ollama_ps_output()))

    model_order = tuple(models)
    timestamp_file = datetime.now().strftime("%Y%m%d_%H%M%S")
    timestamp_label = datetime.now().isoformat(timespec="seconds")
    records: list[CallRecord] = []
    replies: list[ReplyRecord] = []

    for model_index, model in enumerate(model_order):
        print(f"Preparing {model}: checking loaded models...", flush=True)
        unload_requested_loaded_models(resolved_url, model_order)
        baseline_gpu = read_gpu_memory_mb()
        print(f"  Baseline GPU memory: {baseline_gpu} MB", flush=True)

        warmup_id = f"m{model_index}w0-{timestamp_file}"
        print(f"  Warm-up call ({warmup_id})...", flush=True)
        warmup_record, warmup_reply = run_single_call(
            base_url=resolved_url,
            model=model,
            prompt_spec=PROMPT_SPECS["speak_short"],
            is_warmup=True,
            run_number=0,
            run_id=warmup_id,
            num_ctx=num_ctx,
            baseline_gpu_mem_mb=baseline_gpu,
        )
        records.append(warmup_record)
        replies.append(warmup_reply)
        load_s = (
            warmup_record.load_duration_ns / 1e9
            if warmup_record.load_duration_ns is not None
            else 0.0
        )
        print(
            f"  Warm-up done: wall={warmup_record.wall_seconds:.2f}s, "
            f"load={load_s:.2f}s, split={warmup_record.processor_split or 'N/A'}"
            + (f", ERROR={warmup_record.error}" if warmup_record.error else ""),
            flush=True,
        )

        prompt_codes = {"speak_short": "ss", "speak_long": "sl", "vote": "vt"}
        for prompt_name in PROMPT_ORDER:
            spec = PROMPT_SPECS[prompt_name]
            code = prompt_codes.get(prompt_name, prompt_name[:2])
            for run_number in range(1, runs + 1):
                run_id = f"m{model_index}-{code}-r{run_number}-{timestamp_file}"
                record, reply = run_single_call(
                    base_url=resolved_url,
                    model=model,
                    prompt_spec=spec,
                    is_warmup=False,
                    run_number=run_number,
                    run_id=run_id,
                    num_ctx=num_ctx,
                    baseline_gpu_mem_mb=baseline_gpu,
                )
                records.append(record)
                replies.append(reply)
                extra = ""
                if record.vote_legal is not None:
                    extra = f", vote={record.vote_target!r} legal={record.vote_legal}"
                if record.error:
                    extra += f", ERROR={record.error}"
                print(
                    f"  [{model}] {prompt_name} {run_number}/{runs}: "
                    f"wall={record.wall_seconds:.2f}s, ptok={record.prompt_eval_count}, "
                    f"otok={record.eval_count}, peak={record.gpu_mem_peak_mb}MB{extra}",
                    flush=True,
                )

        print(f"Unloading {model}...", flush=True)
        unload_model(resolved_url, model)

    csv_path = results_dir / f"{timestamp_file}.csv"
    replies_path = results_dir / f"{timestamp_file}_replies.jsonl"
    report_path = results_dir / "REPORT.md"
    write_csv(records, csv_path)
    write_replies_jsonl(replies, replies_path)

    summaries = summarize_records(records, model_order)
    report_text = render_report(
        timestamp_label=timestamp_label,
        csv_path=csv_path,
        replies_path=replies_path,
        model_order=model_order,
        runs_per_prompt=runs,
        num_ctx=num_ctx,
        records=records,
        summaries=summaries,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_text, encoding="utf-8")

    chosen, _ = choose_model(records, summaries, model_order)
    return (csv_path, replies_path, report_path, chosen)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark local Ollama models for The Last Vote."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        help="Ollama model tags to benchmark (default: qwen3:4b qwen3:1.7b).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_RUNS,
        help="Measured runs per prompt per model (default: 10).",
    )
    parser.add_argument(
        "--num-ctx",
        type=int,
        default=DEFAULT_NUM_CTX,
        help="Context window size passed to Ollama (default: 4096).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        csv_path, replies_path, report_path, chosen = run_benchmark(
            models=args.models,
            runs=args.runs,
            num_ctx=args.num_ctx,
        )
    except (BenchmarkError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print()
    print(f"Saved CSV: {csv_path}")
    print(f"Saved replies: {replies_path}")
    print(f"Saved report: {report_path}")
    print(f"Chosen model: {chosen if chosen is not None else 'none (both failed)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
