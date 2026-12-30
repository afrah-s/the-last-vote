# TASK-04: Memory modes and private suspicion scores

## Goal
Implement the three memory versions from the design proposal (`recent`, `full`, `hybrid`) using SQLite for exact facts and Chroma (CPU embeddings) for semantic chat retrieval, plus private per-player suspicion scores — without leaking hidden information or altering Task 03's baseline prompt wording.

## Branch
`task-04-memory`, created from `main` after Task 03 is merged (`06b8984`).

## Dependencies & environment
- Python `3.13.7`, `sqlite3 3.50.4` (stdlib), `onnxruntime` and `numpy` (already installed).
- Install `chromadb` for CPU embeddings (keeping GPU VRAM free for `qwen3:1.7b`).
- No LangChain or other agent frameworks. No changes to `engine/`.

## Scope
In: SQLite exact-fact store, Chroma CPU semantic memory, private suspicion scores, three memory modes, `play.py --memory`, offline tests + hidden-info audit, and one smoke game per mode.
Out: FastAPI, React, evaluation harness / 60-game experiments (Week 5), replay UI, QLoRA fine-tuning, and prompt-wording quality tuning (keep Task 03 speech wording frozen so Week 5 compares memory fairly).

## Build

**Exact facts store** (`memory/facts.py`)
- SQLite (`sqlite3`, `:memory:` by default or gitignored path per game).
- Stores only facts visible to the owning player: public votes, ties, eliminations, night kills, plus that player's own entitled private events (`mafia_target` for mafia, `detective_result` for detective).
- Never stores `illegal_action`, engine-only events, or another player's private events.
- Renders a compact, deterministic exact-facts summary (e.g., vote tallies, eliminated/dead players with day/night, own investigation results) within a token budget.

**Semantic memory** (`memory/semantic.py`)
- Chroma vector store with **CPU-only** embeddings (default local ONNX embedder on CPU; no GPU usage).
- Partitioned strictly per player (or filtered strictly by `visible_to`) so player A can never retrieve player B's private messages or notes.
- Indexes only visible `speak` events (excluding `(passes the turn)` and `illegal_action`).
- Replaceable embedder / in-memory store interface so offline `pytest` runs with zero model downloads or network access.
- Supports `query(player_id, query_text, top_k=4, exclude_event_ids=...)` returning relevant earlier messages not already in recent chat.

**Private suspicion scores** (`memory/suspicion.py`)
- One private dict per player mapping each other living player ID to a numeric suspicion score (`0` to `10`, default `5` neutral; clamped by Python).
- Simple, deterministic rule-based updates from that player's own `PlayerView` only:
  - Own detective result `"mafia"` → `10`; `"not_mafia"` → `0`.
  - Player voted for me → small increase (`+1`).
  - Player voted for a player I confirmed `"not_mafia"` → increase (`+1`).
  - Player is my mafia teammate (mafia only) → ignored / not a suspect (`0`).
- Never shared with other players, never printed before `=== Post-game Reveal ===`, and never written to public events.
- Shown only in that player's own private prompt section as `"Your private suspicion notes (0=trusted, 10=suspect): ..."`.

**Memory manager** (`memory/manager.py`)
Supports the exact three modes:
1. `recent` — Task 03 baseline: last `recent_chat_limit` (default `8`) visible chat messages + structured vote/elimination history. No SQLite fact compression or Chroma retrieval.
2. `full` — all visible chat messages + all visible structured events (dropping oldest only if `num_ctx` would be exceeded).
3. `hybrid` — recent chat (last `recent_chat_limit`, default `8`) + SQLite exact-facts summary + top-`K` (default `4`) Chroma-retrieved earlier visible chat messages (deduplicated against recent chat).

In all three modes:
- Visible events included in the prompt remain numbered sequentially `[Event 1..N]` with zero hidden-event gaps.
- Prompt stays strictly within `num_ctx` (reserving `num_predict` + margin).
- Every mode receives only that player's `PlayerView` (never `GameEngine` or full role map).

**Integration**
- `ai/prompts.py` & `ai/player.py`: optional `memory_mode` (default `"recent"` for backwards compatibility) and optional `MemoryManager` + `SuspicionTracker`. Keep Task 03's core speech wording frozen.
- `play.py`: add `--memory recent|full|hybrid` (default `recent`). Show private suspicion scores only at post-game reveal (never live for other players).
- `.gitignore`: ignore any persisted Chroma/SQLite directories if created (e.g., `memory_db/`, `*.sqlite3`).

## Tests (no Ollama, no network downloads needed)
- SQLite exact facts: votes, ties, eliminations, night kills, detective results only for detective, mafia targets only for mafia, no `illegal_action`.
- Semantic memory (fake embedder/store): top-K retrieval, deduplication against recent chat, strict per-player isolation, `(passes the turn)` excluded.
- Suspicion scores: deterministic updates from visible events only, clamping to `[0, 10]`, never mutated by other players' private events.
- All three memory modes (`recent`, `full`, `hybrid`) build valid prompts within `num_ctx` with contiguous `[Event 1..N]` numbering.
- Hidden-information audit (`tests/test_hidden_info.py`): extended to audit `recent`, `full`, and `hybrid` (including SQLite facts, Chroma hits, suspicion scores, retries, and dead players) in 5- and 7-player games.
- Full all-AI game completes cleanly under each mode using `FakeClient`.

## Done when
- `chromadb` works on Python `3.13.7` on CPU (or any fallback is approved by the owner first).
- `pytest -v` passes with zero network downloads.
- Three real `--all-ai` smoke games finish with `qwen3:1.7b` (one each for `recent`, `full`, `hybrid`; 7-player recommended so history grows long enough for Chroma to retrieve).
- `memory/REPORT.md` summarizes prompt tokens, reply time, retries, fallbacks, Chroma retrieval hits, and suspicion-score sanity check across all three modes.

Do not commit, push or merge.
