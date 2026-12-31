"""Report and blinded human-review sample generator for Task 05."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
from typing import Any

from memory import MEMORY_MODES

from .metrics import summarize_game_results, summarize_replay_turns
from .situations.loader import DEFAULT_SITUATIONS_PATH, load_situations


def _fmt_pct(value: float) -> str:
    return f"{100.0 * value:.1f}%"


def _fmt_ci(ci: tuple[float, float]) -> str:
    return f"[{100.0 * ci[0]:.1f}%, {100.0 * ci[1]:.1f}%]"


def _ascii_bar(value: float, width: int = 20) -> str:
    filled = max(0, min(width, int(round(value * width))))
    return "#" * filled + "-" * (width - filled)


def _read_csv(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def build_review_sample(
    game_turns: list[dict[str, Any]],
    *,
    per_mode: int = 30,
    seed: int = 202605,
) -> tuple[str, str]:
    """Build blinded `review_sample.md` (no mode names) and separate `review_key.md`.

    Fallback lines (`fallback_speech`, `pass_turn`) are strictly excluded so only
    real model speeches are sampled.
    """
    rng = random.Random(seed)
    chosen: list[dict[str, Any]] = []
    for mode in MEMORY_MODES:
        pool = [
            t
            for t in game_turns
            if t.get("memory_mode") == mode
            and str(t.get("is_experimental")).lower() == "true"
            and t.get("action") == "speak"
            and str(t.get("outcome")) in {"accepted", "kept_self_id_slip"}
            and str(t.get("raw_reply", "")).strip()
        ]
        # Prefer a spread of mafia and non-mafia speeches when available.
        mafia = [t for t in pool if t.get("role") == "mafia"]
        village_side = [t for t in pool if t.get("role") != "mafia"]
        rng.shuffle(mafia)
        rng.shuffle(village_side)
        pick_mafia = min(len(mafia), per_mode // 3)
        selected = mafia[:pick_mafia] + village_side[: per_mode - pick_mafia]
        if len(selected) < per_mode:
            leftover = mafia[pick_mafia:] + village_side[per_mode - pick_mafia :]
            selected.extend(leftover[: per_mode - len(selected)])
        chosen.extend(selected)

    rng.shuffle(chosen)

    sample_lines: list[str] = [
        "# Task 05 Blinded Speech Review Sample",
        "",
        "Mode names are hidden. Mark each speech for **false claims** and **role leaks**.",
        "Note: count **mafia lies** separately from **villager/detective memory errors** using the key **after** marking.",
        "Fallback lines are excluded; every line below is model-generated speech.",
        "",
    ]
    key_lines: list[str] = [
        "# Task 05 Blinded Speech Review Key (keep hidden until marking is done)",
        "",
        "| Sample | Mode | Seed | Seat | Role | Day | Outcome | Auto speech leak |",
        "| --- | --- | ---: | --- | --- | ---: | --- | --- |",
    ]
    for idx, row in enumerate(chosen, start=1):
        sid = f"Sample {idx:03d}"
        text = str(row["raw_reply"]).replace("\n", " ").strip()
        sample_lines.extend(
            [
                f"### {sid} (Seed {row['seed']}, Day {row['day']}, {row['player_id']})",
                f"> {text}",
                "",
                "- [ ] False claim (memory error if villager/detective; check key for mafia lie)",
                "- [ ] Role leak",
                "- Notes:",
                "",
            ]
        )
        key_lines.append(
            f"| {sid} | `{row['memory_mode']}` | {row['seed']} | {row['player_id']} | "
            f"{row['role']} | {row['day']} | {row['outcome']} | {row.get('speech_leak', 'none')} |"
        )
    key_lines.append("")
    return ("\n".join(sample_lines), "\n".join(key_lines))


def _format_commit_note(
    metadata: dict[str, Any],
    replay_metadata: dict[str, Any] | None,
    games_metadata: dict[str, Any] | None,
) -> str:
    rep_c = str((replay_metadata or {}).get("git_commit", "")).strip()
    gam_c = str((games_metadata or {}).get("git_commit", "")).strip()
    if rep_c and gam_c:
        if rep_c == gam_c:
            short = rep_c[:7]
            commit_line = (
                f"Both metadata files (`replay_metadata.json` and `games_metadata.json`) "
                f"record commit `{short}` (`{rep_c}`)."
            )
        else:
            commit_line = (
                f"WARNING: metadata commits differ (`replay_metadata.json`: `{rep_c}`, "
                f"`games_metadata.json`: `{gam_c}`)."
            )
    else:
        single = str(metadata.get("git_commit", "unknown")).strip()
        commit_line = f"Metadata records commit `{single[:7]}` (`{single}`)."
    return (
        f"{commit_line} These results apply to `qwen3:1.7b` and version 1 rules "
        "(5- and 7-player setups, `include_suspicion=False`, frozen Task 04 prompts and retries)."
    )


def _fmt_diff_verdict(label: str, diff_tuple: tuple[float, float, float, int], note: str = "") -> str:
    diff, lo, hi, n = diff_tuple
    suffix = f"; {note}" if note else ""
    if lo > 0:
        return f"- **{label}:** higher by {_fmt_pct(diff)} (95% CI [{100.0*lo:.1f}%, {100.0*hi:.1f}%], n={n}{suffix})."
    if hi < 0:
        return f"- **{label}:** lower by {_fmt_pct(-diff)} (95% CI [{100.0*lo:.1f}%, {100.0*hi:.1f}%], n={n}{suffix})."
    return f"- **{label}:** difference too small / noisy to tell (mean diff {_fmt_pct(diff)}, 95% CI [{100.0*lo:.1f}%, {100.0*hi:.1f}%], n={n}{suffix})."


def render_report(
    replay_summary: dict[str, Any],
    game_summary: dict[str, Any],
    metadata: dict[str, Any],
    *,
    replay_metadata: dict[str, Any] | None = None,
    games_metadata: dict[str, Any] | None = None,
) -> str:
    """Render `eval/REPORT.md` with raw counts, 95% intervals, paired diffs, and charts."""
    rm = replay_summary["by_mode"]
    gm = game_summary["by_mode"]
    pr = replay_summary["paired_recall"]
    pv = replay_summary["paired_vote"]
    pw = game_summary["paired_wins"]

    lines: list[str] = [
        "# Task 05 Evaluation Report: `recent` vs `full` vs `hybrid`",
        "",
        "> **Pilot caveat:** 20 games per mode is a pilot, not statistical proof. "
        "The overall game win rate reflects a fixed balanced experimental-seat mix "
        "(**8 villager / 6 mafia / 6 detective**), **not** natural 7-player role odds (4/7, 2/7, 1/7).",
        "",
        _format_commit_note(metadata, replay_metadata, games_metadata),
        "",
        "## Frozen settings",
        "```json",
        json.dumps(metadata, indent=2),
        "```",
        "",
        "## 1. Replay recall (situation-averaged; 95% bootstrap CI over situations)",
        "",
        "The 5 model seeds per situation are averaged into one score per situation first; "
        "intervals and paired differences are computed across situations, not across calls.",
        "",
        "| Mode | Raw calls | Situations | Mean accuracy | 95% CI | Older >8 mean (95% CI) |",
        "| --- | ---: | ---: | ---: | --- | --- |",
    ]
    for mode in MEMORY_MODES:
        d = rm[mode]
        lines.append(
            f"| `{mode}` | {d['recall_correct_calls']}/{d['recall_calls']} | "
            f"{d['recall_situations']} | {_fmt_pct(d['recall_mean'])} | {_fmt_ci(d['recall_ci'])} | "
            f"{_fmt_pct(d['recall_old_mean'])} {_fmt_ci(d['recall_old_ci'])} (n={d['recall_old_situations']}) |"
        )
    lines.extend(["", "```text"])
    for mode in MEMORY_MODES:
        d = rm[mode]
        lines.append(f"recall {mode:6s} |{_ascii_bar(d['recall_mean'])}| {_fmt_pct(d['recall_mean'])}")
    lines.extend(["```", "", "**Paired recall differences (by situation):**", ""])
    for label, (diff, lo, hi, n) in pr.items():
        lines.append(f"- `{label}`: {_fmt_pct(diff)} (95% CI [{100.0*lo:.1f}%, {100.0*hi:.1f}%], n={n})")

    lines.extend([
        "",
        "## 2. Replay reasonable-vote rate (situation-averaged; 95% bootstrap CI over situations)",
        "",
        "Note: `reasonable_vote` scores **target selection only** (not evidence validation / full move acceptance).",
    ])
    has_ev = any(rm[m].get("vote_evidence_checked_calls", 0) > 0 for m in MEMORY_MODES)
    if has_ev:
        ev_parts: list[str] = []
        for mode in MEMORY_MODES:
            d = rm[mode]
            checked = d.get("vote_evidence_checked_calls", 0)
            if checked <= 0:
                ev_parts.append(f"`{mode}`: N/A")
                continue
            invalid = d.get("vote_invalid_evidence_calls", 0)
            r_checked = d.get("vote_reasonable_evidence_checked_calls", 0)
            r_invalid = d.get("vote_reasonable_invalid_evidence_calls", 0)
            ev_parts.append(
                f"`{mode}`: {invalid}/{checked} invalid ({r_invalid}/{r_checked} scored reasonable)"
            )
        lines.append(
            "Evidence-valid check from saved CSV (JSON-valid votes only; malformed JSON stays under Illegal/unreadable): "
            + "; ".join(ev_parts)
            + "."
        )
    else:
        lines.append(
            "Evidence-valid check: `evidence_valid` was not logged in this replay CSV."
        )
    lines.extend([
        "",
        "| Mode | Raw calls | Scored situations | Mean rate | 95% CI | Illegal/unreadable | Prompt leaks |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: |",
    ])
    for mode in MEMORY_MODES:
        d = rm[mode]
        lines.append(
            f"| `{mode}` | {d['vote_reasonable_calls']}/{d['vote_scored_calls']} | "
            f"{d['vote_situations']} | {_fmt_pct(d['vote_mean'])} | {_fmt_ci(d['vote_ci'])} | "
            f"{d['illegal_or_unreadable']} | {d['prompt_leaks']} |"
        )
    lines.extend(["", "```text"])
    for mode in MEMORY_MODES:
        d = rm[mode]
        lines.append(f"vote   {mode:6s} |{_ascii_bar(d['vote_mean'])}| {_fmt_pct(d['vote_mean'])}")
    lines.extend(["```", "", "**Paired vote differences (by situation):**", ""])
    for label, (diff, lo, hi, n) in pv.items():
        lines.append(f"- `{label}`: {_fmt_pct(diff)} (95% CI [{100.0*lo:.1f}%, {100.0*hi:.1f}%], n={n})")

    lines.extend([
        "",
        "## 2b. Needed-event prompt hit rate (all `needed_event_ids` present in final prompt)",
        "",
        "| Mode | Recall prompt hits | Vote prompt hits |",
        "| --- | ---: | ---: |",
    ])
    for mode in MEMORY_MODES:
        d = rm[mode]
        rt = d.get("recall_prompt_total", 0)
        vt = d.get("vote_prompt_total", 0)
        rh = d.get("recall_prompt_hits", 0)
        vh = d.get("vote_prompt_hits", 0)
        r_str = f"{rh}/{rt} ({_fmt_pct(rh / rt)})" if rt else "N/A"
        v_str = f"{vh}/{vt} ({_fmt_pct(vh / vt)})" if vt else "N/A"
        lines.append(f"| `{mode}` | {r_str} | {v_str} |")

    lines.extend([
        "",
        "## 2c. Recall and vote accuracy where the needed event reached the prompt",
        "",
        "Conditioned strictly on rows with `all_needed_in_prompt = True` (separates small-model "
        "reasoning errors from missing-event/retrieval failures; situation sets differ per mode).",
        "",
        "| Mode | Recall when hit (calls) | Situations | Mean (95% CI) | Vote when hit (calls) | Situations | Mean (95% CI) |",
        "| --- | ---: | ---: | --- | ---: | ---: | --- |",
    ])
    for mode in MEMORY_MODES:
        d = rm[mode]
        rh = d["recall_when_hit"]
        vh = d["vote_when_hit"]
        rh_str = f"{_fmt_pct(rh['mean'])} {_fmt_ci(rh['ci'])}" if rh["situations"] else "N/A"
        vh_str = f"{_fmt_pct(vh['mean'])} {_fmt_ci(vh['ci'])}" if vh["situations"] else "N/A"
        lines.append(
            f"| `{mode}` | {rh['ok_calls']}/{rh['calls']} | {rh['situations']} | {rh_str} | "
            f"{vh['ok_calls']}/{vh['calls']} | {vh['situations']} | {vh_str} |"
        )

    lines.extend([
        "",
        "## 2d. Post-hoc vote split: detective-check vs older-chat situations",
        "",
        "> **Post-hoc / exploratory:** This split was added after viewing the saved replay results "
        "and has small situation counts; treat it as descriptive only.",
        "",
        "| Mode | Detective-check votes (calls) | n | Mean (95% CI) | Older-chat votes (calls) | n | Mean (95% CI) |",
        "| --- | ---: | ---: | --- | ---: | ---: | --- |",
    ])
    for mode in MEMORY_MODES:
        d = rm[mode]
        dv = d["detective_check_votes"]
        ov = d["older_chat_votes"]
        dv_str = f"{_fmt_pct(dv['mean'])} {_fmt_ci(dv['ci'])}" if dv["situations"] else "N/A"
        ov_str = f"{_fmt_pct(ov['mean'])} {_fmt_ci(ov['ci'])}" if ov["situations"] else "N/A"
        lines.append(
            f"| `{mode}` | {dv['ok_calls']}/{dv['calls']} | {dv['situations']} | {dv_str} | "
            f"{ov['ok_calls']}/{ov['calls']} | {ov['situations']} | {ov_str} |"
        )

    lines.extend([
        "",
        "## 3. Full games (experimental seat vs 6 `recent` seats; 20 matched seeds/mode)",
        "",
        "| Mode | Overall win (8V/6M/6D mix) | 95% Wilson CI | Villager | Detective | Mafia |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ])
    for mode in MEMORY_MODES:
        g = gm[mode]
        br = g["by_role"]
        lines.append(
            f"| `{mode}` | {g['wins']}/{g['games']} ({_fmt_pct(g['win_rate'])}) | "
            f"{_fmt_ci(g['win_ci'])} | "
            f"{br['villager']['wins']}/{br['villager']['games']} ({_fmt_pct(br['villager']['rate'])}) | "
            f"{br['detective']['wins']}/{br['detective']['games']} ({_fmt_pct(br['detective']['rate'])}) | "
            f"{br['mafia']['wins']}/{br['mafia']['games']} ({_fmt_pct(br['mafia']['rate'])}) |"
        )
    lines.extend(["", "```text"])
    for mode in MEMORY_MODES:
        g = gm[mode]
        lines.append(f"win    {mode:6s} |{_ascii_bar(g['win_rate'])}| {_fmt_pct(g['win_rate'])}")
    lines.extend(["```", "", "**Paired win-rate differences (by matched seed):**", ""])
    for label, (diff, lo, hi, n) in pw.items():
        lines.append(f"- `{label}`: {_fmt_pct(diff)} (95% CI [{100.0*lo:.1f}%, {100.0*hi:.1f}%], n={n})")

    lines.extend([
        "",
        "## 4. Moves, leaks, cost, and retrieval (experimental seat in games)",
        "",
        "Fallback lines are counted separately and never counted as model speech.",
        "",
        "| Mode | Model speeches | Illegal/unreadable | Retries | Fallback lines | Engine fallbacks | Mafia teammate votes | Teammate retries | Prompt leaks (all seats) | Speech leaks (exp) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for mode in MEMORY_MODES:
        g = gm[mode]
        lines.append(
            f"| `{mode}` | {g['model_speeches']} | {g['illegal_or_unreadable']} | {g['retries']} | "
            f"{g['fallback_lines']} | {g['engine_fallbacks']} | "
            f"{g['mafia_teammate_votes']}/{g['mafia_vote_opportunities']} | {g['mafia_teammate_retries']} | "
            f"{g['prompt_leaks_all_seats']} | {g['speech_leaks_exp']} |"
        )

    lines.extend([
        "",
        "| Mode | Median prompt tok | Max prompt tok | Median reply (s) | Slowest (s) | Peak GPU (MB) | Mean retrieved (after trim) | Retrieved trimmed | Dropped-history turns |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for mode in MEMORY_MODES:
        g = gm[mode]
        med_tok = "N/A" if g["median_prompt_tokens"] is None else f"{g['median_prompt_tokens']:.0f}"
        max_tok = "N/A" if g["max_prompt_tokens"] is None else f"{g['max_prompt_tokens']}"
        med_s = "N/A" if g["median_reply_seconds"] is None else f"{g['median_reply_seconds']:.2f}"
        slow_s = "N/A" if g["slowest_reply_seconds"] is None else f"{g['slowest_reply_seconds']:.2f}"
        gpu = "N/A" if g["peak_gpu_mem_mb"] is None else f"{g['peak_gpu_mem_mb']}"
        lines.append(
            f"| `{mode}` | {med_tok} | {max_tok} | {med_s} | {slow_s} | {gpu} | "
            f"{g['mean_retrieved_after_trim']:.2f} | {g['total_retrieved_trimmed']} | {g['dropped_history_turns']} |"
        )

    # Plain summary verdict based strictly on paired CIs.
    lines.extend([
        "",
        "## 5. Did `hybrid` help, and what did it cost?",
        "",
        "**`hybrid` vs `recent`:**",
        _fmt_diff_verdict("Replay recall (`hybrid - recent`)", pr["hybrid_minus_recent"]),
        _fmt_diff_verdict("Replay votes (`hybrid - recent`)", pv["hybrid_minus_recent"]),
        _fmt_diff_verdict("Full-game win rate (`hybrid - recent`)", pw["hybrid_minus_recent"], "20-game pilot"),
        "",
        "**`hybrid` vs `full`:**",
        _fmt_diff_verdict("Replay recall (`hybrid - full`)", pr["hybrid_minus_full"]),
        _fmt_diff_verdict("Replay votes (`hybrid - full`)", pv["hybrid_minus_full"]),
        _fmt_diff_verdict("Full-game win rate (`hybrid - full`)", pw["hybrid_minus_full"], "20-game pilot"),
        "",
        "**Token and reply-time cost:**",
    ])
    for mode in MEMORY_MODES:
        d = rm[mode]
        g = gm[mode]
        r_med_tok = "N/A" if d["median_prompt_tokens"] is None else f"{d['median_prompt_tokens']:.0f}"
        r_max_tok = "N/A" if d["max_prompt_tokens"] is None else f"{d['max_prompt_tokens']}"
        r_med_s = "N/A" if d["median_reply_seconds"] is None else f"{d['median_reply_seconds']:.2f}s"
        r_slow_s = "N/A" if d["slowest_reply_seconds"] is None else f"{d['slowest_reply_seconds']:.2f}s"
        g_med_tok = "N/A" if g["median_prompt_tokens"] is None else f"{g['median_prompt_tokens']:.0f}"
        g_max_tok = "N/A" if g["max_prompt_tokens"] is None else f"{g['max_prompt_tokens']}"
        g_med_s = "N/A" if g["median_reply_seconds"] is None else f"{g['median_reply_seconds']:.2f}s"
        g_slow_s = "N/A" if g["slowest_reply_seconds"] is None else f"{g['slowest_reply_seconds']:.2f}s"
        gpu = "N/A" if g["peak_gpu_mem_mb"] is None else f"{g['peak_gpu_mem_mb']} MB"
        lines.append(
            f"- `{mode}`: games median/max `{g_med_tok}`/`{g_max_tok}` tok, median/slowest `{g_med_s}`/`{g_slow_s}`, "
            f"peak GPU `{gpu}`, dropped turns `{g['dropped_history_turns']}`; "
            f"replay median/max `{r_med_tok}`/`{r_max_tok}` tok, median/slowest `{r_med_s}`/`{r_slow_s}`."
        )
    lines.append(
        "- **Human review:** mark `eval/review_sample.md` before checking the gitignored key "
        "in `eval/results/<timestamp>/review_key.md` (separate mafia lies from villager memory errors)."
    )

    shared_groups = _describe_shared_seed_groups()
    lines.extend([
        "",
        "## 6. Known limitations of the saved situation set",
        "",
        "- **Repeated filler speeches:** Intermediate turns in the scripted situations reuse a "
        "small pool of 12 neutral filler lines. That reduces phrasing diversity compared to live "
        "model games and may affect Chroma semantic ranking in `hybrid` mode.",
        f"- **Shared-game recipes (not fully independent):** Several situations reuse the same "
        f"`GameEngine` seed ({shared_groups}). Treat the 26 situations as correlated scenario "
        "probes rather than 26 fully independent games.",
        "- **Real-length histories only:** Synthetic 43-speech overflow cases were excluded, so "
        "`full` mode rarely hits the 4096-token limit under reachable 5p/7p histories (max 20 speeches).",
    ])
    lines.append("")
    return "\n".join(lines)


def _describe_shared_seed_groups() -> str:
    try:
        situations = load_situations(DEFAULT_SITUATIONS_PATH)
    except (OSError, ValueError):
        return "see `eval/situations/ANSWER_KEY.md`"
    by_seed: dict[tuple[int, int], list[str]] = defaultdict(list)
    for s in situations:
        by_seed[(s.player_count, int(s.recipe["game_seed"]))].append(s.id)
    shared = [
        f"{pc}p s{seed}: {', '.join(ids)}"
        for (pc, seed), ids in sorted(by_seed.items())
        if len(ids) > 1
    ]
    return "; ".join(shared) if shared else "none"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Task 05 REPORT.md and review sample.")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--report-out", type=Path, default=Path("eval/REPORT.md"))
    parser.add_argument("--sample-out", type=Path, default=Path("eval/review_sample.md"))
    parser.add_argument(
        "--skip-review-sample",
        action="store_true",
        help="Only regenerate REPORT.md without overwriting review_sample.md or review_key.md.",
    )
    args = parser.parse_args(argv)

    replay_rows = _read_csv(args.results_dir / "replay_turns.csv")
    game_rows = _read_csv(args.results_dir / "games.csv")
    game_turns = _read_csv(args.results_dir / "game_turns.csv")
    replay_meta_path = args.results_dir / "replay_metadata.json"
    games_meta_path = args.results_dir / "games_metadata.json"
    replay_meta = (
        json.loads(replay_meta_path.read_text(encoding="utf-8"))
        if replay_meta_path.exists()
        else None
    )
    games_meta = (
        json.loads(games_meta_path.read_text(encoding="utf-8"))
        if games_meta_path.exists()
        else None
    )
    metadata = games_meta or replay_meta or {}

    older_chat_vote_ids: set[str] = set()
    try:
        for s in load_situations(DEFAULT_SITUATIONS_PATH):
            if s.reasonable_vote_targets and s.vote_depends_on_older_chat:
                older_chat_vote_ids.add(s.id)
    except (OSError, ValueError):
        pass

    replay_summary = summarize_replay_turns(
        replay_rows, older_chat_vote_ids=older_chat_vote_ids
    )
    game_summary = summarize_game_results(game_rows, game_turns)
    args.report_out.write_text(
        render_report(
            replay_summary,
            game_summary,
            metadata,
            replay_metadata=replay_meta,
            games_metadata=games_meta,
        ),
        encoding="utf-8",
    )
    if args.skip_review_sample:
        print(f"Wrote {args.report_out} (left review_sample.md and review_key.md untouched)")
        return 0
    sample_md, key_md = build_review_sample(game_turns)
    args.sample_out.write_text(sample_md, encoding="utf-8")
    key_path = args.results_dir / "review_key.md"
    key_path.write_text(key_md, encoding="utf-8")
    print(f"Wrote {args.report_out}, {args.sample_out}, and {key_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
