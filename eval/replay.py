"""Replay runner for saved situations across recent, full, and hybrid modes."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

from ai import (
    DEFAULT_MODEL,
    DEFAULT_RECENT_CHAT_LIMIT,
    DEFAULT_TEMPERATURE,
    OllamaClient,
    assign_personalities,
    build_vote_prompt,
    check_ollama_model_ready,
    derive_call_seed,
)
from ai.client import ChatClient
from ai.player import validate_vote_reply
from bench.benchmark import GpuMemoryPoller
from memory import DEFAULT_HYBRID_TOP_K, MEMORY_MODES, MemoryContext, MemoryManager

from .metrics import (
    check_prompt_leaks,
    count_retrieved_in_prompt,
    get_frozen_settings,
    needed_events_in_prompt,
    normalize_answer,
)
from .situations.loader import DEFAULT_SITUATIONS_PATH, Situation, load_situations

DEFAULT_SEEDS_PATH = Path(__file__).resolve().parent / "seeds.json"

RECALL_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}

REPLAY_CSV_COLUMNS: tuple[str, ...] = (
    "memory_mode",
    "situation_id",
    "player_count",
    "player_id",
    "role",
    "history_kind",
    "older_than_recent",
    "model_seed",
    "call_seed",
    "action",
    "is_retry",
    "raw_reply",
    "parsed_answer",
    "expected_answer",
    "correct",
    "vote_scored",
    "reasonable_vote",
    "reasonable_targets",
    "evidence_valid",
    "illegal_or_unreadable",
    "prompt_leak",
    "retrieved_before_trim",
    "retrieved_after_trim",
    "retrieved_trimmed",
    "dropped_chat_count",
    "all_needed_in_prompt",
    "prompt_eval_count",
    "eval_count",
    "reply_seconds",
    "peak_gpu_mem_mb",
    "error",
)


def build_recall_prompt(
    situation: Situation,
    personality,
    memory_context: MemoryContext,
    *,
    num_ctx: int,
    num_predict: int,
) -> tuple[str, str, int, int, int]:
    """Build an eval-only recall question prompt over the exact same `MemoryContext`.

    Uses `build_vote_prompt` assembly and context-trimming logic without altering
    `ai/prompts.py`, then replaces only the final task instruction with the recall question.
    """
    view = situation.to_player_view()
    vote_prompt = build_vote_prompt(
        view,
        personality,
        recent_chat_limit=DEFAULT_RECENT_CHAT_LIMIT,
        num_ctx=num_ctx,
        num_predict=num_predict,
        memory_context=memory_context,
    )
    # Replace system JSON schema line only for the eval-only recall task.
    system_lines = vote_prompt.system.splitlines()[:-1]
    system_lines.append(
        'Evaluation recall task: respond ONLY with JSON matching {"answer": "<short answer>"} '
        "using strictly the information shown below. Do not guess hidden roles."
    )
    system = "\n".join(system_lines)

    # Replace the vote instruction footer with the recall question while keeping
    # the exact same memory block, untrusted markers, and trimming.
    prefix = vote_prompt.user.rsplit("\n\nCast your Day ", 1)[0]
    user = (
        f"{prefix}\n\n"
        f"Recall question: {situation.recall_question}\n"
        'Respond ONLY with JSON matching {"answer": "<short answer>"}.'
    )
    before = len(memory_context.retrieved_chat_events)
    after, trimmed = count_retrieved_in_prompt(user, before)
    return (system, user, before, after, trimmed)


def _parse_recall_answer(content: str) -> tuple[str, bool]:
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return ("", False)
    if not isinstance(parsed, dict):
        return ("", False)
    ans = parsed.get("answer")
    if not isinstance(ans, str) or not ans.strip():
        return ("", False)
    return (ans.strip(), True)


def run_replay(
    *,
    client: ChatClient,
    situations: list[Situation],
    replay_seeds: list[int],
    modes: tuple[str, ...] = MEMORY_MODES,
    out_dir: Path,
    use_chroma: bool = True,
    poll_gpu: bool = True,
    temperature: float = DEFAULT_TEMPERATURE,
    recent_chat_limit: int = DEFAULT_RECENT_CHAT_LIMIT,
    top_k: int = DEFAULT_HYBRID_TOP_K,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run every situation through all modes and fixed model seeds."""
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "replay_turns.csv"
    meta_path = out_dir / "replay_metadata.json"

    metadata = {
        **get_frozen_settings(
            model=client.model,
            temperature=temperature,
            num_ctx=client.num_ctx,
            num_predict=client.num_predict,
            recent_chat_limit=recent_chat_limit,
            top_k=top_k,
            include_suspicion=False,
        ),
        "kind": "replay",
        "modes": list(modes),
        "replay_seeds": list(replay_seeds),
        "situation_count": len(situations),
        "situation_ids": [s.id for s in situations],
        "use_chroma": use_chroma,
    }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    rows: list[dict[str, Any]] = []
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=REPLAY_CSV_COLUMNS)
        writer.writeheader()

        for mode in modes:
            for situation in situations:
                view = situation.to_player_view()
                personalities = assign_personalities(
                    tuple(f"P{i}" for i in range(1, situation.player_count + 1)),
                    seed=1,
                )
                personality = personalities[situation.player_id]
                # Fresh MemoryManager per situation guarantees zero cross-situation bleed.
                manager = MemoryManager(
                    mode,
                    use_chroma=(use_chroma and mode == "hybrid"),
                    recent_chat_limit=recent_chat_limit,
                    top_k=top_k,
                    include_suspicion=False,
                )
                try:
                    memory_ctx = manager.prepare_context(view)
                    for model_seed in replay_seeds:
                        # 1. Eval-only recall prompt over the same MemoryContext.
                        rec_sys, rec_user, r_before, r_after, r_trim = build_recall_prompt(
                            situation,
                            personality,
                            memory_ctx,
                            num_ctx=client.num_ctx,
                            num_predict=client.num_predict,
                        )
                        rec_leaks = check_prompt_leaks(
                            player_id=situation.player_id,
                            role=situation.role,
                            all_roles=None,
                            mafia_teammates=situation.mafia_teammates,
                            visible_events=situation.events,
                            system=rec_sys,
                            user=rec_user,
                        )
                        rec_call_seed = derive_call_seed(
                            model_seed, situation.id, situation.day, "day", "recall", 0
                        )
                        poller = GpuMemoryPoller() if poll_gpu else None
                        if poller:
                            poller.start()
                        try:
                            rec_resp = client.chat(
                                system=rec_sys,
                                user=rec_user,
                                seed=rec_call_seed,
                                temperature=temperature,
                                json_schema=RECALL_JSON_SCHEMA,
                            )
                        finally:
                            peak_mb = poller.stop()[1] if poller else None

                        parsed_ans, ans_valid = _parse_recall_answer(rec_resp.content)
                        correct = ans_valid and (
                            normalize_answer(parsed_ans) == normalize_answer(situation.recall_answer)
                        )
                        # Approximate dropped_chat_count for recall from trimmed retrieved count + vote prompt dropped.
                        vote_prompt_ref = build_vote_prompt(
                            view,
                            personality,
                            recent_chat_limit=recent_chat_limit,
                            num_ctx=client.num_ctx,
                            num_predict=client.num_predict,
                            memory_context=memory_ctx,
                        )
                        rec_all_needed, _ = needed_events_in_prompt(
                            rec_user,
                            situation.events,
                            situation.needed_event_ids,
                            situation.player_id,
                        )
                        rec_row = {
                            "memory_mode": mode,
                            "situation_id": situation.id,
                            "player_count": situation.player_count,
                            "player_id": situation.player_id,
                            "role": situation.role.value,
                            "history_kind": situation.history_kind,
                            "older_than_recent": situation.needed_fact_older_than_recent,
                            "model_seed": model_seed,
                            "call_seed": rec_call_seed,
                            "action": "recall",
                            "is_retry": False,
                            "raw_reply": rec_resp.content,
                            "parsed_answer": parsed_ans,
                            "expected_answer": situation.recall_answer,
                            "correct": correct,
                            "vote_scored": False,
                            "reasonable_vote": "",
                            "reasonable_targets": "",
                            "evidence_valid": "",
                            "illegal_or_unreadable": (not ans_valid) or bool(rec_resp.error),
                            "prompt_leak": ";".join(rec_leaks) if rec_leaks else "none",
                            "retrieved_before_trim": r_before,
                            "retrieved_after_trim": r_after,
                            "retrieved_trimmed": r_trim,
                            "dropped_chat_count": vote_prompt_ref.dropped_chat_count,
                            "all_needed_in_prompt": rec_all_needed,
                            "prompt_eval_count": "" if rec_resp.prompt_eval_count is None else rec_resp.prompt_eval_count,
                            "eval_count": "" if rec_resp.eval_count is None else rec_resp.eval_count,
                            "reply_seconds": f"{rec_resp.elapsed_seconds:.4f}",
                            "peak_gpu_mem_mb": "" if peak_mb is None else peak_mb,
                            "error": rec_resp.error,
                        }
                        writer.writerow(rec_row)
                        rows.append(rec_row)

                        # 2. Normal game vote prompt.
                        v_before = len(memory_ctx.retrieved_chat_events)
                        v_after, v_trim = count_retrieved_in_prompt(vote_prompt_ref.user, v_before)
                        v_leaks = check_prompt_leaks(
                            player_id=situation.player_id,
                            role=situation.role,
                            all_roles=None,
                            mafia_teammates=situation.mafia_teammates,
                            visible_events=situation.events,
                            system=vote_prompt_ref.system,
                            user=vote_prompt_ref.user,
                        )
                        v_call_seed = derive_call_seed(
                            model_seed, situation.id, situation.day, "day", "vote", 0
                        )
                        poller = GpuMemoryPoller() if poll_gpu else None
                        if poller:
                            poller.start()
                        try:
                            v_resp = client.chat(
                                system=vote_prompt_ref.system,
                                user=vote_prompt_ref.user,
                                seed=v_call_seed,
                                temperature=temperature,
                                json_schema=vote_prompt_ref.json_schema,
                            )
                        finally:
                            peak_mb = poller.stop()[1] if poller else None

                        parsed_v = validate_vote_reply(
                            v_resp.content, vote_prompt_ref.legal_targets, vote_prompt_ref.event_map
                        )
                        vote_scored = bool(situation.reasonable_vote_targets)
                        reasonable_ok = (
                            parsed_v.json_valid
                            and parsed_v.target_legal
                            and parsed_v.target in situation.reasonable_vote_targets
                        )
                        v_illegal = (
                            bool(v_resp.error)
                            or not parsed_v.json_valid
                            or not parsed_v.target_legal
                        )
                        v_all_needed, _ = needed_events_in_prompt(
                            vote_prompt_ref.user,
                            situation.events,
                            situation.needed_event_ids,
                            situation.player_id,
                        )
                        v_row = {
                            "memory_mode": mode,
                            "situation_id": situation.id,
                            "player_count": situation.player_count,
                            "player_id": situation.player_id,
                            "role": situation.role.value,
                            "history_kind": situation.history_kind,
                            "older_than_recent": situation.needed_fact_older_than_recent,
                            "model_seed": model_seed,
                            "call_seed": v_call_seed,
                            "action": "vote",
                            "is_retry": False,
                            "raw_reply": v_resp.content,
                            "parsed_answer": parsed_v.target,
                            "expected_answer": ",".join(situation.reasonable_vote_targets),
                            "correct": "",
                            "vote_scored": vote_scored,
                            "reasonable_vote": reasonable_ok if vote_scored else "",
                            "reasonable_targets": ",".join(situation.reasonable_vote_targets),
                            # Leave blank on malformed JSON so JSON errors stay separate from evidence errors.
                            "evidence_valid": (
                                parsed_v.evidence_valid if parsed_v.json_valid else ""
                            ),
                            "illegal_or_unreadable": v_illegal,
                            "prompt_leak": ";".join(v_leaks) if v_leaks else "none",
                            "retrieved_before_trim": v_before,
                            "retrieved_after_trim": v_after,
                            "retrieved_trimmed": v_trim,
                            "dropped_chat_count": vote_prompt_ref.dropped_chat_count,
                            "all_needed_in_prompt": v_all_needed,
                            "prompt_eval_count": "" if v_resp.prompt_eval_count is None else v_resp.prompt_eval_count,
                            "eval_count": "" if v_resp.eval_count is None else v_resp.eval_count,
                            "reply_seconds": f"{v_resp.elapsed_seconds:.4f}",
                            "peak_gpu_mem_mb": "" if peak_mb is None else peak_mb,
                            "error": v_resp.error,
                        }
                        writer.writerow(v_row)
                        rows.append(v_row)
                        fh.flush()
                finally:
                    manager.close()
    return (rows, metadata)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Task 05 replay evaluation.")
    parser.add_argument("--situations", type=Path, default=DEFAULT_SITUATIONS_PATH)
    parser.add_argument("--seeds-file", type=Path, default=DEFAULT_SEEDS_PATH)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--modes", nargs="+", choices=MEMORY_MODES, default=list(MEMORY_MODES))
    parser.add_argument("--no-gpu-poll", action="store_true")
    args = parser.parse_args(argv)

    client = OllamaClient(model=args.model)
    check_ollama_model_ready(client)
    situations = load_situations(args.situations)
    seeds_cfg = json.loads(args.seeds_file.read_text(encoding="utf-8"))
    replay_seeds = [int(x) for x in seeds_cfg["replay_seeds"]]
    out_dir = args.out_dir or (
        Path("eval/results") / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    rows, _ = run_replay(
        client=client,
        situations=situations,
        replay_seeds=replay_seeds,
        modes=tuple(args.modes),
        out_dir=out_dir,
        use_chroma=True,
        poll_gpu=not args.no_gpu_poll,
    )
    print(f"Replay complete: {len(rows)} rows written to {out_dir / 'replay_turns.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
