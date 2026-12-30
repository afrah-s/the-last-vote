# Task 04 Report: Memory Modes and Private Suspicion Scores

Three real 7-player `--all-ai` smoke games (seed `1`) were run on branch `task-04-memory` with `qwen3:1.7b` through Ollama (`think: false`, `stream: false`, `num_ctx: 4096`, `num_predict: 150`, `temperature: 0.7`, `recent_chat: 8`, `top_k: 4`). Raw prompt/reply/timing logs are saved under `logs/` (gitignored).

## Environment setup
- Installed `chromadb 1.5.9` (Windows x64, Python `3.13.7`, existing `onnxruntime 1.32.0` + `numpy 2.2.6`).
- Pinned `tokenizers<1.0` (`0.23.3`) after `tokenizers 1.0.1` raised `AttributeError: 'tokenizers.Tokenizer' object has no attribute 'enable_truncation'` inside `chromadb`'s `ONNXMiniLM_L6_V2`.
- Default CPU ONNX embedding model `all-MiniLM-L6-v2` cached once at `%USERPROFILE%\.cache\chroma\onnx_models\all-MiniLM-L6-v2\` (CPU-only; keeps GPU VRAM free for `qwen3:1.7b`).

## Smoke game comparison (`7` players, seed `1`, `qwen3:1.7b`)

| Mode | Winner | Days | Attempts | Passed turns | Retries | Fallbacks | Median prompt tok | Max prompt tok | Median reply (s) | Slowest (s) | Wall time | Chroma hits (turns) | Raw log (gitignored) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `recent` | `mafia` | 3 | 36 | 1/15 | 3 | 1 | 982 | 1209 | 1.46 | 6.25 | 58s | 0 | `logs/20261231_001823_p7_s1_recent.jsonl` |
| `full` | `mafia` | 3 | 39 | 4/15 | 6 | 4 | 1039 | 1420 | 1.42 | 10.48 | 1m 6s | 0 | `logs/20261231_002439_p7_s1_full.jsonl` |
| `hybrid` | `mafia` | 3 | 41 | 4/15 | 7 | 4 | 1007 | 1482 | 1.32 | 8.54 | 2m 0s | 58 | `logs/20261231_004046_p7_s1_hybrid.jsonl` |

*(Checks fired — `recent`: `repeat=2`, `self_id_slip=6` [`kept=2`]; `full`: `repeat=8`, `self_id_slip=6` [`kept=2`]; `hybrid`: `repeat=9`, `self_id_slip=1`, `illegal_target=1` [fixed on retry]. Note: `hybrid` logged `67` retrieved entries across all attempts including retries, and `58` turn-level retrieval hits. Because each game runs separately and these are single smoke games, outcome differences are descriptive — Week 5 handles controlled evaluation.)*

## Retrieval & suspicion sanity check (`hybrid`)

- **Chroma retrieval worked cleanly:** Once chat exceeded `recent_chat=8` on Days 2–3, Chroma pulled relevant earlier Day 1 messages without duplicating recent chat — e.g., on Day 2, `P4` retrieved Day 1 `P1: "P2 just gave a suspiciously identical reply..."`, and `P6` retrieved both Day 1 `P1` and `P2` exchanges.
- **SQLite exact facts & suspicion scores stayed isolated:**
  - Mafia teammates `P5` and `P7` each had the other pinned to `0`.
  - Players who received votes from another player increased suspicion by `+1` (e.g., `P2`: `P1=6`; `P6`: `P4=6, P5=6`).
  - Detective `P4` had confirmed innocent `P6` pinned to `0` (`SQL your detective checks: P6 is not_mafia`).
  - Zero suspicion lines or private facts appeared before `=== Post-game Reveal ===`.
- **Honest small-model reasoning gap:** Despite having both `SQL your detective checks: P6 is not_mafia` and `P6=0` in its private suspicion notes, `qwen3:1.7b` detective `P4` still voted for `P6` on Day 2 and Day 3 (citing pattern talk in Event 16 and Event 28). Storing and displaying exact facts does not by itself force a `1.7B` model to use them correctly — directly motivating Week 5's recall and decision-quality evaluation.

## Addendum: Gameplay fixes, ChromaDB bug fix, and seed-2 trials

After the first human 7-player `hybrid` playtest (seed `2`), the following fixes were applied on `task-04-memory` (`engine/` untouched):
- **Speech retries and natural fallbacks:** Increased `MAX_SPEECH_ATTEMPTS` from `2` to `3` with retry temperature scaling (`0.7 → 0.95 → 1.15`) and stronger non-quoting repeat hints. Exhausted turns now output an unused neutral line from `AI_FALLBACK_SPEECH_LINES` (excluded from semantic indexing and own-statement history) instead of `(passes the turn)`, while still counting against `stats.speech_passed` / `fallbacks` (`outcome="fallback_speech"`).
- **Plain-Mafia grounding:** Added concise plain-Mafia framing (`no backstory, plot, or clues outside this log`) and Day 1 / Day 2+ grounding lines to curb invented mystery plots.
- **Mafia teamwork:** Preserved the `Your mafia teammate(s): ...` header while adding explicit same-team instructions, excluding living teammates from speech `targets_hint`, clarifying that private mafia night targets are team moves (not evidence against teammates), and adding a one-time vote retry (`vote_teammate_retry`) if a mafia player tries to vote for a living teammate when non-mafia targets exist.
- **Post-game suspicion reveal sync:** Synced each AI player's suspicion tracker from their own final visible `engine.build_view(...)` right after `engine.run()` finishes so eliminated and final-day players are not left stale at `5`.
- **ChromaDB `1.5.9` query bug fix:** During the first updated seed-2 `--all-ai` run (`logs/20261231_010116_p7_s2_hybrid.jsonl`), Chroma raised `InternalError: Error executing plan: Internal error: Error finding id` on Night 1 when `n_results == collection.count()`. Fixed by short-circuiting `SemanticMemory.retrieve` when `len(eligible) <= top_k` and tracking per-player IDs in `ChromaSemanticStore` with `$nin` filtering and `n_results = min(top_k, len(eligible_ids))`. Verified with 5/5 clean runs in a standalone reproduction script.

### Seed-2 `hybrid` comparison (`7` players, `qwen3:1.7b`)

| Run | Mode | Days | Attempts | Fallbacks | Retries | Teammate retries | Median reply (s) | Chroma hits | Checks fired | Raw log (gitignored) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Before fixes (human `P4`) | human + AI | 3 | 41 | 6/14 | 8 | 0 | 1.10 | 48 | `repeat=14` | `logs/20261231_004932_p7_s2_hybrid.jsonl` |
| After fixes (`--all-ai`) | all-AI | 2 | 33 | 1/12 | 7 | 0 | 0.85 | 26 | `repeat=6`, `self_id_slip=6` | `logs/20261231_010650_p7_s2_hybrid.jsonl` |
| After fixes (human `P4`) | human + AI | 2 | 27 | 1/10 | 5 | 0 | 1.01 | 21 | `repeat=3`, `self_id_slip=5` | `logs/20261231_011059_p7_s2_hybrid.jsonl` |

*(Checks note: `before` had invented `"village elder"` backstory, 6 `(passes the turn)` fallbacks, and both mafia players voting for each other on Day 2. Both `after` runs had zero invented backstory, zero mafia-on-mafia votes, natural fallback lines, accurate post-game suspicion scores for dead and final-day players, and zero leaks before reveal.)*

### Remaining `qwen3:1.7b` limitations
- Contradictory prose despite correct structured state (e.g., detective `P1` in the updated human run wrote `"P6 is mafia, so their statements must be trusted"` while still scoring `P6=10` and voting `P6` out).
- Occasional Day 2 references to eliminated players as if active (e.g., `P2` asking `"Who is telling the truth among P1, P3, and P5?"`).
- Mild template echoing below the `0.85` similarity threshold (e.g., `"Who is truly lying?"` across multiple turns).
- Fallback lines are excluded from semantic memory and `"Your own earlier statements"`, but remain visible in `recent_chat` dialogue.

### Verification
- `pytest -v`: **`73 passed, 1 warning in 1.45s`** (warning is the existing global `anyio` pytest plugin deprecation for `CallSpec2`).
- All 7 hidden-info audit tests (`recent`/`full`/`hybrid` × `5`/`7` + human mode) passed.
