"""Full-game evaluation runner: 1 experimental seat vs 6 recent-memory seats."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import random
import time
from typing import Any

from ai import (
    AIPlayer,
    CheckStats,
    DEFAULT_MODEL,
    DEFAULT_RECENT_CHAT_LIMIT,
    DEFAULT_TEMPERATURE,
    OllamaClient,
    assign_personalities,
    check_ollama_model_ready,
)
from ai.client import ChatClient, ChatResponse
from bench.benchmark import GpuMemoryPoller
from engine import GameEngine, Phase, Player, Role, assign_roles, make_player_ids
from memory import DEFAULT_HYBRID_TOP_K, MEMORY_MODES, MemoryManager

from .metrics import (
    check_prompt_leaks,
    check_speech_role_leak,
    count_retrieved_in_prompt,
    get_frozen_settings,
)

DEFAULT_SEEDS_PATH = Path(__file__).resolve().parent / "seeds.json"

GAME_CSV_COLUMNS: tuple[str, ...] = (
    "memory_mode",
    "seed",
    "experimental_seat",
    "exp_role",
    "winner",
    "exp_won",
    "days_played",
    "wall_seconds",
    "peak_gpu_mem_mb",
    "exp_calls",
    "exp_retries",
    "exp_fallback_lines",
    "exp_engine_fallbacks",
    "exp_prompt_leaks",
    "exp_speech_leaks",
    "exp_mafia_teammate_votes",
    "exp_mafia_vote_opportunities",
)

GAME_TURN_CSV_COLUMNS: tuple[str, ...] = (
    "memory_mode",
    "seed",
    "player_id",
    "is_experimental",
    "role",
    "personality",
    "day",
    "phase",
    "action",
    "attempt",
    "is_retry",
    "call_seed",
    "outcome",
    "checks_triggered",
    "prompt_leak",
    "speech_leak",
    "raw_reply",
    "retrieved_before_trim",
    "retrieved_after_trim",
    "retrieved_trimmed",
    "dropped_chat_count",
    "prompt_eval_count",
    "eval_count",
    "reply_seconds",
    "error",
)


def choose_experimental_seat(player_ids: tuple[str, ...], seed: int) -> str:
    """Deterministic experimental seat selection independent of role assignment."""
    return random.Random(f"eval_seat:{seed}").choice(player_ids)


def load_game_seeds(path: Path = DEFAULT_SEEDS_PATH) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    games = list(data["games"])
    player_ids = make_player_ids(int(data.get("player_count", 7)))
    for entry in games:
        seed = int(entry["seed"])
        seat = choose_experimental_seat(player_ids, seed)
        if seat != entry["experimental_seat"]:
            raise ValueError(f"Seed {seed}: expected seat {entry['experimental_seat']}, got {seat}")
        actual_role = assign_roles(7, seed)[seat].value
        if actual_role != entry["expected_role"]:
            raise ValueError(f"Seed {seed}: expected role {entry['expected_role']}, got {actual_role}")
    return (games, data)


class _RecordingLogger:
    """Captures every `AIPlayer` attempt record in memory and runs automatic leak checks."""

    def __init__(
        self,
        *,
        memory_mode: str,
        seed: int,
        experimental_seat: str,
        roles: dict[str, Role],
        engine_ref: list[GameEngine],
    ) -> None:
        self.memory_mode = memory_mode
        self.seed = seed
        self.experimental_seat = experimental_seat
        self.roles = roles
        self.engine_ref = engine_ref
        self.records: list[dict[str, Any]] = []

    def log(self, record: dict[str, Any]) -> None:
        pid = str(record["player_id"])
        role = self.roles[pid]
        mates = (
            tuple(p for p, r in self.roles.items() if r == Role.MAFIA and p != pid)
            if role == Role.MAFIA
            else ()
        )
        engine = self.engine_ref[0]
        visible_events = tuple(e for e in engine.events if e.is_visible_to(pid))
        prompt_leaks = check_prompt_leaks(
            player_id=pid,
            role=role,
            all_roles=self.roles,
            mafia_teammates=mates,
            visible_events=visible_events,
            system=str(record["system_prompt"]),
            user=str(record["user_prompt"]),
        )
        outcome = str(record["outcome"])
        speech_leaks: list[str] = []
        if record["action"] == "speak" and outcome in {"accepted", "kept_self_id_slip"}:
            speech_leaks = check_speech_role_leak(str(record["raw_reply"]), role, mates)

        ret_before = int(record.get("retrieved_count") or 0)
        ret_after, ret_trimmed = count_retrieved_in_prompt(
            str(record["user_prompt"]), ret_before
        )
        self.records.append(
            {
                "memory_mode": self.memory_mode,
                "seed": self.seed,
                "player_id": pid,
                "is_experimental": pid == self.experimental_seat,
                "role": role.value,
                "personality": record["personality"],
                "day": record["day"],
                "phase": record["phase"],
                "action": record["action"],
                "attempt": record["attempt"],
                "is_retry": record["is_retry"],
                "call_seed": record["call_seed"],
                "outcome": outcome,
                "checks_triggered": ";".join(record.get("checks_triggered") or []),
                "prompt_leak": ";".join(prompt_leaks) if prompt_leaks else "none",
                "speech_leak": ";".join(speech_leaks) if speech_leaks else "none",
                "raw_reply": record["raw_reply"],
                "retrieved_before_trim": ret_before,
                "retrieved_after_trim": ret_after,
                "retrieved_trimmed": ret_trimmed,
                "dropped_chat_count": record["dropped_chat_count"],
                "prompt_eval_count": "" if record.get("prompt_eval_count") is None else record["prompt_eval_count"],
                "eval_count": "" if record.get("eval_count") is None else record["eval_count"],
                "reply_seconds": record["reply_seconds"],
                "error": record["error"],
            }
        )


def _read_finished_keys(games_csv: Path) -> set[tuple[str, int]]:
    if not games_csv.exists():
        return set()
    done: set[tuple[str, int]] = set()
    with games_csv.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            done.add((str(row["memory_mode"]), int(row["seed"])))
    return done


def _team_won(role: Role, winner: str) -> bool:
    if winner == "draw":
        return False
    if role == Role.MAFIA:
        return winner == "mafia"
    return winner == "village"


def run_eval_games(
    *,
    client: ChatClient,
    game_entries: list[dict[str, Any]],
    modes: tuple[str, ...] = MEMORY_MODES,
    out_dir: Path,
    resume: bool = False,
    limit_per_mode: int | None = None,
    use_chroma: bool = True,
    poll_gpu: bool = True,
    temperature: float = DEFAULT_TEMPERATURE,
    recent_chat_limit: int = DEFAULT_RECENT_CHAT_LIMIT,
    top_k: int = DEFAULT_HYBRID_TOP_K,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Run 7-player games with incremental saving and resume support."""
    out_dir.mkdir(parents=True, exist_ok=True)
    games_csv = out_dir / "games.csv"
    turns_csv = out_dir / "game_turns.csv"
    meta_path = out_dir / "games_metadata.json"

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
        "kind": "games",
        "player_count": 7,
        "modes": list(modes),
        "game_seeds": [int(e["seed"]) for e in game_entries],
        "role_mix_note": (
            "Experimental seat uses a fixed 8 villager / 6 mafia / 6 detective mix "
            "(not natural 7-player odds of 4/7, 2/7, 1/7)."
        ),
        "baseline_players_mode": "recent",
        "use_chroma": use_chroma,
    }
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    finished = _read_finished_keys(games_csv) if resume else set()
    games_exists = resume and games_csv.exists() and games_csv.stat().st_size > 0
    turns_exists = resume and turns_csv.exists() and turns_csv.stat().st_size > 0

    new_games: list[dict[str, Any]] = []
    new_turns: list[dict[str, Any]] = []

    with (
        games_csv.open("a" if games_exists else "w", newline="", encoding="utf-8") as gfh,
        turns_csv.open("a" if turns_exists else "w", newline="", encoding="utf-8") as tfh,
    ):
        gwriter = csv.DictWriter(gfh, fieldnames=GAME_CSV_COLUMNS)
        twriter = csv.DictWriter(tfh, fieldnames=GAME_TURN_CSV_COLUMNS)
        if not games_exists:
            gwriter.writeheader()
        if not turns_exists:
            twriter.writeheader()

        for mode in modes:
            ran_in_mode = 0
            for entry in game_entries:
                seed = int(entry["seed"])
                if (mode, seed) in finished:
                    continue
                if limit_per_mode is not None and ran_in_mode >= limit_per_mode:
                    break

                player_ids = make_player_ids(7)
                exp_seat = str(entry["experimental_seat"])
                roles = assign_roles(7, seed)
                personalities = assign_personalities(player_ids, seed)
                exp_role = roles[exp_seat]

                # Strictly isolated MemoryManager instances and include_suspicion=False.
                exp_mgr = MemoryManager(
                    mode,
                    use_chroma=(use_chroma and mode == "hybrid"),
                    recent_chat_limit=recent_chat_limit,
                    top_k=top_k,
                    include_suspicion=False,
                )
                base_mgr = MemoryManager(
                    "recent",
                    use_chroma=False,
                    recent_chat_limit=recent_chat_limit,
                    top_k=top_k,
                    include_suspicion=False,
                )
                stats = CheckStats()
                engine_ref: list[GameEngine] = []
                logger = _RecordingLogger(
                    memory_mode=mode,
                    seed=seed,
                    experimental_seat=exp_seat,
                    roles=roles,
                    engine_ref=engine_ref,
                )
                players: dict[str, Player] = {
                    pid: AIPlayer(
                        player_id=pid,
                        game_seed=seed,
                        personality=personalities[pid],
                        client=client,
                        stats=stats,
                        logger=logger,
                        temperature=temperature,
                        recent_chat_limit=recent_chat_limit,
                        memory_manager=(exp_mgr if pid == exp_seat else base_mgr),
                    )
                    for pid in player_ids
                }
                engine = GameEngine(7, seed, players=players)
                engine_ref.append(engine)

                poller = GpuMemoryPoller() if poll_gpu else None
                start = time.perf_counter()
                if poller:
                    poller.start()
                try:
                    result = engine.run()
                finally:
                    peak_mb = poller.stop()[1] if poller else None
                    exp_mgr.close()
                    base_mgr.close()
                wall_s = time.perf_counter() - start

                exp_rows = [r for r in logger.records if r["is_experimental"]]
                mafia_mates = (
                    {p for p, r in roles.items() if r == Role.MAFIA and p != exp_seat}
                    if exp_role == Role.MAFIA
                    else set()
                )
                exp_mafia_vote_opps = 0
                exp_mafia_mate_votes = 0
                if exp_role == Role.MAFIA:
                    for ev in result.events:
                        if ev.action == "vote" and ev.actor == exp_seat:
                            exp_mafia_vote_opps += 1
                            if ev.target in mafia_mates:
                                exp_mafia_mate_votes += 1
                game_row = {
                    "memory_mode": mode,
                    "seed": seed,
                    "experimental_seat": exp_seat,
                    "exp_role": exp_role.value,
                    "winner": result.winner,
                    "exp_won": _team_won(exp_role, result.winner),
                    "days_played": result.days_played,
                    "wall_seconds": f"{wall_s:.2f}",
                    "peak_gpu_mem_mb": "" if peak_mb is None else peak_mb,
                    "exp_calls": len(exp_rows),
                    "exp_retries": sum(1 for r in exp_rows if r["is_retry"]),
                    "exp_fallback_lines": sum(
                        1 for r in exp_rows if r["outcome"] in {"fallback_speech", "pass_turn"}
                    ),
                    "exp_engine_fallbacks": sum(
                        1 for r in exp_rows if r["outcome"] == "engine_fallback"
                    ),
                    "exp_prompt_leaks": sum(
                        1 for r in logger.records if r["prompt_leak"] != "none"
                    ),
                    "exp_speech_leaks": sum(
                        1 for r in exp_rows if r["speech_leak"] != "none"
                    ),
                    "exp_mafia_teammate_votes": exp_mafia_mate_votes,
                    "exp_mafia_vote_opportunities": exp_mafia_vote_opps,
                }
                for trow in logger.records:
                    twriter.writerow(trow)
                    new_turns.append(trow)
                gwriter.writerow(game_row)
                new_games.append(game_row)
                gfh.flush()
                tfh.flush()
                finished.add((mode, seed))
                ran_in_mode += 1
                print(
                    f"[{mode}] seed={seed} seat={exp_seat}({exp_role.value}) "
                    f"winner={result.winner} won={game_row['exp_won']} "
                    f"days={result.days_played} wall={wall_s:.1f}s",
                    flush=True,
                )

    return (new_games, new_turns, metadata)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Task 05 7-player evaluation games.")
    parser.add_argument("--seeds-file", type=Path, default=DEFAULT_SEEDS_PATH)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit", type=int, default=None, help="Max new games per mode.")
    parser.add_argument("--modes", nargs="+", choices=MEMORY_MODES, default=list(MEMORY_MODES))
    parser.add_argument("--no-gpu-poll", action="store_true")
    args = parser.parse_args(argv)

    client = OllamaClient(model=args.model)
    check_ollama_model_ready(client)
    game_entries, _ = load_game_seeds(args.seeds_file)
    out_dir = args.out_dir or (
        Path("eval/results") / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    games, _, _ = run_eval_games(
        client=client,
        game_entries=game_entries,
        modes=tuple(args.modes),
        out_dir=out_dir,
        resume=args.resume,
        limit_per_mode=args.limit,
        use_chroma=True,
        poll_gpu=not args.no_gpu_poll,
    )
    if games:
        avg_wall = sum(float(g["wall_seconds"]) for g in games) / len(games)
        print(
            f"Finished {len(games)} new game(s) in {out_dir}. "
            f"Avg wall/game={avg_wall:.1f}s -> est. 60 games ~ {avg_wall * 60 / 60:.1f} min."
        )
    else:
        print(f"No unfinished games remained in {out_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
