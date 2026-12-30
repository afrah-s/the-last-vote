"""Play The Last Vote in the terminal with a human and local AI players."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import random
import sys
from typing import Callable, TextIO

from ai import (
    AIPlayer,
    CheckStats,
    DEFAULT_MODEL,
    DEFAULT_RECENT_CHAT_LIMIT,
    DEFAULT_TEMPERATURE,
    JsonlTurnLogger,
    OllamaClient,
    assign_personalities,
    check_ollama_model_ready,
    compute_legal_targets,
)
from ai.client import ChatClient
from engine import Event, GameEngine, GameResult, Phase, Player, PlayerView, Role, make_player_ids
from memory import DEFAULT_MEMORY_MODE, MEMORY_MODES, MemoryManager


def choose_human_seat(player_ids: tuple[str, ...], seed: int) -> str:
    """Assign the human player's seat independently of role assignment."""
    rng = random.Random(f"human_seat:{seed}")
    return rng.choice(player_ids)


def should_display_event(event: Event, human_id: str | None) -> bool:
    """Strict visibility filter for the live `on_event` display hook.

    - In `--all-ai` mode (`human_id is None`), only public events are printed
      until the game ends.
    - In human mode, only public events and events visible to `human_id` are
      printed (never engine-only or other players' private events).
    """
    if human_id is None:
        return event.visible_to is None
    return event.is_visible_to(human_id)


def format_live_event(event: Event) -> str:
    if event.action == "speak":
        return f"[Day {event.day}] {event.actor}: {event.text}"
    if event.action == "vote":
        return f"[Day {event.day}] {event.actor} voted for {event.target}"
    if event.action == "eliminate":
        return f"[Day {event.day}] {event.text}"
    if event.action == "no_elimination":
        return f"[Day {event.day}] {event.text}"
    if event.action == "mafia_target":
        return f"[Night {event.day} | mafia] {event.actor} targeted {event.target}"
    if event.action == "detective_check":
        return f"[Night {event.day} | detective] You checked {event.target}"
    if event.action == "detective_result":
        return f"[Night {event.day} | detective] Result: {event.target} is {event.text}"
    if event.action == "mafia_kill":
        return f"[Night {event.day}] {event.text}"
    if event.action == "game_over":
        return f"[Game Over] Winner: {event.text}"
    return f"[{event.phase.value.capitalize()} {event.day}] {event.action}: {event.text}"


class HumanPlayer:
    """Terminal-controlled human player seeing only its own `PlayerView`."""

    def __init__(
        self,
        *,
        input_fn: Callable[[str], str] = input,
        output: TextIO = sys.stdout,
    ) -> None:
        self._input_fn = input_fn
        self._output = output

    def speak(self, view: PlayerView) -> str:
        print(
            f"\nYour turn to speak ({view.player_id}, role: {view.role.value}).",
            file=self._output,
            flush=True,
        )
        while True:
            text = self._input_fn("Say> ").strip()
            if text:
                return text
            print("Please enter a non-empty statement.", file=self._output, flush=True)

    def vote(self, view: PlayerView) -> str:
        legal = compute_legal_targets(view, "vote")
        print(
            f"\nYour turn to vote ({view.player_id}). Legal targets: {', '.join(legal)}",
            file=self._output,
            flush=True,
        )
        while True:
            choice = self._input_fn("Vote> ").strip().upper()
            if choice in legal:
                return choice
            print(
                f"Invalid target. Choose one of: {', '.join(legal)}",
                file=self._output,
                flush=True,
            )

    def night_action(self, view: PlayerView) -> str:
        legal = compute_legal_targets(view, "night_action")
        prompt_label = "Kill" if view.role == Role.MAFIA else "Check"
        print(
            f"\nNight {view.day} ({view.role.value}). Legal targets: {', '.join(legal)}",
            file=self._output,
            flush=True,
        )
        while True:
            choice = self._input_fn(f"{prompt_label}> ").strip().upper()
            if choice in legal:
                return choice
            print(
                f"Invalid target. Choose one of: {', '.join(legal)}",
                file=self._output,
                flush=True,
            )


def run_game(
    *,
    player_count: int,
    seed: int,
    client: ChatClient,
    all_ai: bool,
    temperature: float = DEFAULT_TEMPERATURE,
    recent_chat_limit: int = DEFAULT_RECENT_CHAT_LIMIT,
    memory_mode: str = DEFAULT_MEMORY_MODE,
    memory_manager: MemoryManager | None = None,
    log_path: Path | None = None,
    input_fn: Callable[[str], str] = input,
    output: TextIO = sys.stdout,
) -> tuple[GameResult, CheckStats]:
    """Run one terminal game with strict live privacy filtering."""
    player_ids = make_player_ids(player_count)
    personalities = assign_personalities(player_ids, seed)
    human_id = None if all_ai else choose_human_seat(player_ids, seed)

    owns_manager = memory_manager is None
    manager = memory_manager or MemoryManager(
        memory_mode, recent_chat_limit=recent_chat_limit
    )

    stats = CheckStats()
    logger = JsonlTurnLogger(log_path) if log_path is not None else None

    players: dict[str, Player] = {}
    for pid in player_ids:
        if pid == human_id:
            players[pid] = HumanPlayer(input_fn=input_fn, output=output)
        else:
            players[pid] = AIPlayer(
                player_id=pid,
                game_seed=seed,
                personality=personalities[pid],
                client=client,
                stats=stats,
                logger=logger,
                temperature=temperature,
                recent_chat_limit=recent_chat_limit,
                memory_manager=manager,
            )

    human_died_announced = False

    def on_event(event: Event) -> None:
        nonlocal human_died_announced
        if should_display_event(event, human_id):
            print(format_live_event(event), file=output, flush=True)
        if (
            human_id is not None
            and not human_died_announced
            and event.action in {"eliminate", "mafia_kill"}
            and event.target == human_id
        ):
            human_died_announced = True
            print(
                "You were eliminated. You can watch the rest of the game publicly "
                "until all roles are revealed at the end.",
                file=output,
                flush=True,
            )

    engine = GameEngine(player_count, seed, players=players, on_event=on_event)

    print(
        f"The Last Vote | Players: {player_count} | Seed: {seed} | "
        f"Model: {client.model} | Memory: {manager.mode}",
        file=output,
        flush=True,
    )
    if human_id is not None:
        human_view = engine.build_view(human_id, 1, Phase.DAY)
        print(
            f"You are {human_id}. Your secret role is {human_view.role.value}.",
            file=output,
            flush=True,
        )
        if human_view.role == Role.MAFIA and human_view.mafia_teammates:
            print(
                f"Your mafia teammate(s): {', '.join(human_view.mafia_teammates)}",
                file=output,
                flush=True,
            )
    else:
        print("Mode: all-AI (only public events shown until game end).", file=output, flush=True)
    print(file=output, flush=True)

    try:
        result = engine.run()

        # Sync every AI player's tracker from their own final visible view so
        # dead players and final-day votes aren't left stale in the reveal.
        for pid in player_ids:
            if pid != human_id:
                final_view = engine.build_view(pid, result.days_played, Phase.DAY)
                manager.suspicion_tracker.sync_from_view(final_view)

        print("\n=== Post-game Reveal ===", file=output, flush=True)
        suspicion_snapshot = manager.suspicion_tracker.all_scores_snapshot()
        for pid in player_ids:
            label = " (human)" if pid == human_id else f" ({personalities[pid].name})"
            print(f"  {pid}: {result.roles[pid].value}{label}", file=output, flush=True)
            if pid != human_id and pid in suspicion_snapshot:
                scores = ", ".join(
                    f"{other}={score}"
                    for other, score in sorted(suspicion_snapshot[pid].items())
                )
                print(f"    final suspicion: {scores}", file=output, flush=True)

        median_s = stats.median_reply_seconds
        median_label = f"{median_s:.2f}s" if median_s is not None else "N/A"
        retrieved_hits = (
            manager.semantic_memory.total_retrieved_hits
            if manager.semantic_memory is not None
            else 0
        )
        print(
            f"\nResult: {result.winner} | Days: {result.days_played} | "
            f"Living: {', '.join(result.living_players) or 'none'}",
            file=output,
            flush=True,
        )
        print(
            f"AI checks: memory={manager.mode}, retrieved_hits={retrieved_hits}, "
            f"retries={stats.total_retries}, fallbacks={stats.total_fallbacks}, "
            f"teammate_retries={stats.vote_teammate_retry}, "
            f"self_id_kept={stats.speech_self_id_kept}, "
            f"bad_evidence_kept={stats.vote_bad_evidence_kept}, "
            f"median_reply={median_label}",
            file=output,
            flush=True,
        )
        if log_path is not None:
            print(f"Raw log (gitignored): {log_path}", file=output, flush=True)
        return (result, stats)
    finally:
        if owns_manager:
            manager.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play The Last Vote in the terminal.")
    parser.add_argument(
        "--players",
        type=int,
        choices=(5, 7),
        default=5,
        help="Number of players (5 or 7, default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Game seed (default: 1).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"Ollama model name (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"Sampling temperature (default: {DEFAULT_TEMPERATURE}).",
    )
    parser.add_argument(
        "--recent-chat",
        type=int,
        default=DEFAULT_RECENT_CHAT_LIMIT,
        help=f"Recent chat messages included in prompts (default: {DEFAULT_RECENT_CHAT_LIMIT}).",
    )
    parser.add_argument(
        "--memory",
        type=str,
        choices=MEMORY_MODES,
        default=DEFAULT_MEMORY_MODE,
        help=f"Memory mode: recent, full, or hybrid (default: {DEFAULT_MEMORY_MODE}).",
    )
    parser.add_argument(
        "--all-ai",
        action="store_true",
        help="Run an automated game with all AI players.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    client = OllamaClient(model=args.model)
    try:
        check_ollama_model_ready(client)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = (
        Path("logs") / f"{timestamp}_p{args.players}_s{args.seed}_{args.memory}.jsonl"
    )
    manager = MemoryManager(
        args.memory,
        use_chroma=(args.memory == "hybrid"),
        recent_chat_limit=args.recent_chat,
    )
    try:
        run_game(
            player_count=args.players,
            seed=args.seed,
            client=client,
            all_ai=args.all_ai,
            temperature=args.temperature,
            recent_chat_limit=args.recent_chat,
            memory_mode=args.memory,
            memory_manager=manager,
            log_path=log_path,
        )
    except (KeyboardInterrupt, EOFError):
        print("\nGame interrupted.", file=sys.stderr)
        return 130
    finally:
        manager.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
