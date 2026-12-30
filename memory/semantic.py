"""Per-player semantic chat memory backed by Chroma (CPU) or an offline fake store."""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import re
from typing import Protocol
import uuid

from engine.models import Event, PlayerView

PASS_TURN_SENTINEL = "(passes the turn)"
FALLBACK_SPEECH_SENTINELS: tuple[str, ...] = (
    "I am still comparing how everyone voted and argued before I commit.",
    "I don't have a firm read yet, so I want to hear more from the table.",
    "I'm holding my accusation for now until someone gives a clearer reason.",
    "Nothing stands out enough to accuse yet, so I'm listening closely.",
    "I'd rather wait for the next statement before locking in my suspicion.",
    "I'm keeping an open mind right now and watching who pushes whom.",
)
_IGNORED_SPEECH_TEXTS: frozenset[str] = frozenset(
    (PASS_TURN_SENTINEL, *FALLBACK_SPEECH_SENTINELS)
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class VectorStore(Protocol):
    """Minimal vector store interface isolated by `owner_id`."""

    def add_document(
        self,
        owner_id: str,
        event_id: int,
        text: str,
        metadata: dict[str, str | int],
    ) -> None:
        ...

    def query(
        self,
        owner_id: str,
        query_text: str,
        top_k: int,
        exclude_event_ids: set[int],
    ) -> list[int]:
        ...


def _tokenize(text: str) -> Counter[str]:
    return Counter(_TOKEN_RE.findall(text.lower()))


def _cosine_similarity(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    common = set(left.keys()) & set(right.keys())
    if not common:
        return 0.0
    dot = sum(left[tok] * right[tok] for tok in common)
    left_norm = math.sqrt(sum(val * val for val in left.values()))
    right_norm = math.sqrt(sum(val * val for val in right.values()))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)


class InMemorySemanticStore:
    """Offline stdlib vector store using token cosine similarity (for tests)."""

    def __init__(self) -> None:
        self._docs: dict[str, dict[int, tuple[Counter[str], str]]] = {}

    def add_document(
        self,
        owner_id: str,
        event_id: int,
        text: str,
        metadata: dict[str, str | int],
    ) -> None:
        bucket = self._docs.setdefault(owner_id, {})
        bucket[event_id] = (_tokenize(text), text)

    def query(
        self,
        owner_id: str,
        query_text: str,
        top_k: int,
        exclude_event_ids: set[int],
    ) -> list[int]:
        if top_k <= 0:
            return []
        bucket = self._docs.get(owner_id, {})
        query_vec = _tokenize(query_text)
        scored: list[tuple[float, int]] = []
        for event_id, (doc_vec, _) in bucket.items():
            if event_id in exclude_event_ids:
                continue
            sim = _cosine_similarity(query_vec, doc_vec)
            scored.append((sim, event_id))
        # Sort by similarity descending, then newer event_id descending for ties.
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [event_id for _, event_id in scored[:top_k]]


class ChromaSemanticStore:
    """Chroma vector store with CPU-only local ONNX embeddings and per-player collections."""

    def __init__(
        self,
        persist_dir: str | Path | None = None,
        *,
        run_tag: str | None = None,
    ) -> None:
        self._persist_dir = Path(persist_dir) if persist_dir is not None else None
        self._run_tag = run_tag or uuid.uuid4().hex[:8]
        self._client = None
        self._embedding_fn = None
        self._collections: dict[str, object] = {}
        self._event_ids: dict[str, set[int]] = {}

    def _ensure_client(self) -> None:
        if self._client is not None:
            return
        import chromadb
        from chromadb.utils import embedding_functions

        if self._persist_dir is not None:
            self._persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self._persist_dir))
        else:
            self._client = chromadb.EphemeralClient()
        # Default ONNX all-MiniLM-L6-v2 runs on CPU without touching GPU VRAM.
        self._embedding_fn = embedding_functions.DefaultEmbeddingFunction()

    def _get_collection(self, owner_id: str):
        self._ensure_client()
        assert self._client is not None
        if owner_id not in self._collections:
            safe_owner = re.sub(r"[^a-zA-Z0-9_-]", "_", owner_id)
            collection_name = f"tlv_{self._run_tag}_{safe_owner}"
            self._collections[owner_id] = self._client.get_or_create_collection(
                name=collection_name,
                embedding_function=self._embedding_fn,
            )
        return self._collections[owner_id]

    def add_document(
        self,
        owner_id: str,
        event_id: int,
        text: str,
        metadata: dict[str, str | int],
    ) -> None:
        collection = self._get_collection(owner_id)
        doc_metadata = dict(metadata)
        doc_metadata["owner_id"] = owner_id
        doc_metadata["event_id"] = event_id
        collection.upsert(
            ids=[f"{owner_id}:{event_id}"],
            documents=[text],
            metadatas=[doc_metadata],
        )
        self._event_ids.setdefault(owner_id, set()).add(event_id)

    def query(
        self,
        owner_id: str,
        query_text: str,
        top_k: int,
        exclude_event_ids: set[int],
    ) -> list[int]:
        if top_k <= 0 or owner_id not in self._collections:
            return []
        known_ids = self._event_ids.get(owner_id, set())
        eligible_ids = known_ids - exclude_event_ids
        if not eligible_ids:
            return []
        collection = self._collections[owner_id]
        n_results = min(top_k, len(eligible_ids))
        relevant_excludes = sorted(known_ids & exclude_event_ids)
        where_filter: dict[str, object] = (
            {
                "$and": [
                    {"owner_id": owner_id},
                    {"event_id": {"$nin": relevant_excludes}},
                ]
            }
            if relevant_excludes
            else {"owner_id": owner_id}
        )
        result = collection.query(
            query_texts=[query_text],
            n_results=n_results,
            where=where_filter,
        )
        metadatas_list = result.get("metadatas") or [[]]
        metadatas = metadatas_list[0] if metadatas_list else []
        found: list[int] = []
        for meta in metadatas:
            if not isinstance(meta, dict):
                continue
            if meta.get("owner_id") != owner_id:
                continue
            event_id = meta.get("event_id")
            if isinstance(event_id, int) and event_id not in exclude_event_ids:
                found.append(event_id)
            if len(found) >= top_k:
                break
        return found


class SemanticMemory:
    """Indexes visible speech events per player and retrieves earlier relevant chat."""

    def __init__(self, store: VectorStore | None = None) -> None:
        self._store: VectorStore = store if store is not None else InMemorySemanticStore()
        self._events: dict[str, dict[int, Event]] = {}
        self.total_retrieved_hits = 0

    def sync_from_view(self, view: PlayerView) -> int:
        owner = view.player_id
        bucket = self._events.setdefault(owner, {})
        added = 0
        for event in view.events:
            if not event.is_visible_to(owner):
                continue
            if event.action != "speak":
                continue
            text = event.text.strip()
            if not text or text in _IGNORED_SPEECH_TEXTS:
                continue
            if event.id in bucket:
                continue
            doc_text = f"Day {event.day} {event.actor}: {text}"
            self._store.add_document(
                owner_id=owner,
                event_id=event.id,
                text=doc_text,
                metadata={"day": event.day, "actor": event.actor},
            )
            bucket[event.id] = event
            added += 1
        return added

    def retrieve(
        self,
        view: PlayerView,
        query_text: str,
        *,
        top_k: int = 4,
        exclude_event_ids: set[int] | None = None,
    ) -> list[Event]:
        if top_k <= 0 or not query_text.strip():
            return []
        owner = view.player_id
        bucket = self._events.get(owner, {})
        excluded = set(exclude_event_ids or ())
        eligible = [
            event
            for event_id, event in bucket.items()
            if event_id not in excluded and event.is_visible_to(owner)
        ]
        if not eligible:
            return []
        if len(eligible) <= top_k:
            eligible.sort(key=lambda e: e.id)
            self.total_retrieved_hits += len(eligible)
            return eligible
        ids = self._store.query(owner, query_text, top_k, excluded)
        hits: list[Event] = []
        for event_id in ids:
            event = bucket.get(event_id)
            if event is None or not event.is_visible_to(owner):
                continue
            hits.append(event)
        hits.sort(key=lambda e: e.id)
        self.total_retrieved_hits += len(hits)
        return hits
