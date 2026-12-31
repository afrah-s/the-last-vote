"""Unified memory manager supporting `recent`, `full`, and `hybrid` modes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from engine.models import Event, PlayerView, Role

from .facts import SQLiteFactStore
from .semantic import ChromaSemanticStore, InMemorySemanticStore, SemanticMemory, VectorStore
from .suspicion import SuspicionTracker

MEMORY_MODES: tuple[str, ...] = ("recent", "full", "hybrid")
DEFAULT_MEMORY_MODE = "recent"
DEFAULT_RECENT_CHAT_LIMIT = 8
DEFAULT_HYBRID_TOP_K = 4


@dataclass(frozen=True)
class MemoryContext:
    """Per-turn visible memory slice passed into the prompt builder."""

    mode: str
    structured_events: tuple[Event, ...]
    fact_summary_lines: tuple[str, ...]
    retrieved_chat_events: tuple[Event, ...]
    recent_chat_events: tuple[Event, ...]
    suspicion_line: str


def _is_usable_structured(event: Event, view: PlayerView) -> bool:
    if not event.is_visible_to(view.player_id):
        return False
    if event.action in {"illegal_action", "game_over", "detective_check", "speak"}:
        return False
    if event.action == "mafia_target" and view.role != Role.MAFIA:
        return False
    if event.action == "detective_result" and view.role != Role.DETECTIVE:
        return False
    return event.action in {
        "vote",
        "eliminate",
        "no_elimination",
        "mafia_kill",
        "mafia_target",
        "detective_result",
    }


def _build_query_text(view: PlayerView, recent_chat: list[Event]) -> str:
    parts = [f"Day {view.day} {view.phase.value}", f"living {' '.join(view.living_players)}"]
    if recent_chat:
        parts.extend(f"{e.actor} {e.text}" for e in recent_chat[-2:])
    for event in reversed(view.events):
        if event.action in {"eliminate", "mafia_kill", "no_elimination"} and event.target:
            parts.append(f"{event.action} {event.target}")
            break
    return " ".join(parts)


class MemoryManager:
    """Manages `recent`, `full`, and `hybrid` memory strictly from `PlayerView`."""

    def __init__(
        self,
        mode: str = DEFAULT_MEMORY_MODE,
        *,
        fact_store: SQLiteFactStore | None = None,
        semantic_memory: SemanticMemory | None = None,
        suspicion_tracker: SuspicionTracker | None = None,
        use_chroma: bool = False,
        chroma_persist_dir: str | Path | None = None,
        sqlite_path: str | Path = ":memory:",
        recent_chat_limit: int = DEFAULT_RECENT_CHAT_LIMIT,
        top_k: int = DEFAULT_HYBRID_TOP_K,
        include_suspicion: bool | None = None,
    ) -> None:
        if mode not in MEMORY_MODES:
            raise ValueError(
                f"Unsupported memory mode {mode!r}; expected one of {MEMORY_MODES!r}."
            )
        self.mode = mode
        self.recent_chat_limit = recent_chat_limit
        self.top_k = top_k
        # Keep `recent` as the exact Task 03 baseline by default; include private
        # suspicion notes in `hybrid` unless explicitly overridden.
        self.include_suspicion = (mode == "hybrid") if include_suspicion is None else include_suspicion

        self.suspicion_tracker = suspicion_tracker or SuspicionTracker()
        self.fact_store: SQLiteFactStore | None = None
        self.semantic_memory: SemanticMemory | None = None

        if mode == "hybrid":
            self.fact_store = fact_store or SQLiteFactStore(sqlite_path)
            if semantic_memory is not None:
                self.semantic_memory = semantic_memory
            else:
                store: VectorStore = (
                    ChromaSemanticStore(persist_dir=chroma_persist_dir)
                    if use_chroma
                    else InMemorySemanticStore()
                )
                self.semantic_memory = SemanticMemory(store)
        else:
            self.fact_store = fact_store
            self.semantic_memory = semantic_memory

    def close(self) -> None:
        if self.fact_store is not None:
            self.fact_store.close()

    def prepare_context(self, view: PlayerView) -> MemoryContext:
        self.suspicion_tracker.sync_from_view(view)
        suspicion_line = (
            self.suspicion_tracker.format_private_notes(
                view.player_id, view.living_players
            )
            if self.include_suspicion
            else ""
        )

        visible_speeches = [
            e
            for e in view.events
            if e.action == "speak" and e.is_visible_to(view.player_id)
        ]

        if self.mode == "recent":
            structured = tuple(e for e in view.events if _is_usable_structured(e, view))
            recent_chat = (
                tuple(visible_speeches[-self.recent_chat_limit :])
                if self.recent_chat_limit > 0
                else ()
            )
            return MemoryContext(
                mode=self.mode,
                structured_events=structured,
                fact_summary_lines=(),
                retrieved_chat_events=(),
                recent_chat_events=recent_chat,
                suspicion_line=suspicion_line,
            )

        if self.mode == "full":
            structured = tuple(e for e in view.events if _is_usable_structured(e, view))
            return MemoryContext(
                mode=self.mode,
                structured_events=structured,
                fact_summary_lines=(),
                retrieved_chat_events=(),
                recent_chat_events=tuple(visible_speeches),
                suspicion_line=suspicion_line,
            )

        # hybrid mode: SQLite exact facts + recent chat + semantic earlier chat
        assert self.fact_store is not None
        assert self.semantic_memory is not None
        self.fact_store.sync_from_view(view)
        self.semantic_memory.sync_from_view(view)

        structured_events = tuple(self.fact_store.get_facts(view.player_id))
        fact_summary_lines = tuple(self.fact_store.summarize_facts(view.player_id))
        recent_list = (
            visible_speeches[-self.recent_chat_limit :]
            if self.recent_chat_limit > 0
            else []
        )
        exclude_ids = {e.id for e in recent_list}
        query_text = _build_query_text(view, recent_list)
        retrieved = tuple(
            self.semantic_memory.retrieve(
                view,
                query_text,
                top_k=self.top_k,
                exclude_event_ids=exclude_ids,
            )
        )
        return MemoryContext(
            mode=self.mode,
            structured_events=structured_events,
            fact_summary_lines=fact_summary_lines,
            retrieved_chat_events=retrieved,
            recent_chat_events=tuple(recent_list),
            suspicion_line=suspicion_line,
        )
