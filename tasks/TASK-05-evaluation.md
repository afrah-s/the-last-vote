# TASK-05: Evaluation harness for the three memory modes

## Goal
Compare `recent`, `full` and `hybrid` memory with the same model, on recall, decisions, game results and cost.

## Branch
`task-05-evaluation`, created from `main` after Task 04 is merged (`a190092`).

## Before writing code
Read `ai/`, `memory/` and `play.py`, then report a short plan and wait for approval. Say:
- whether one player can use a different memory mode from the others, and the smallest change if not
- which model, temperature, retry and prompt settings `main` uses now
- whether suspicion scores are on in all three modes

## Scope
In: saved situations, replay runner, full-game runner, metrics, report, offline tests.
Out: FastAPI, React, replay UI, QLoRA, other models, any change to `engine/`, any change to prompt wording or retry behaviour.

## Frozen settings
`qwen3:1.7b`. Prompts, temperature, retries, `num_ctx`, `num_predict`, `recent_chat_limit` and top-K stay as on `main`. Record them and the commit hash in every results file. If any change, rerun all three modes.

## Build

**Saved situations** (`eval/situations/`)
- At least 24, stored as engine event lists, covering 5 and 7 players, each role, and short and long histories.
- At least half must have a needed fact older than the last 8 chat messages.
- Each has a recall question with one known answer.
- Each has a set of reasonable vote targets, judged only from that player's view, with a one-line justification. If the view supports no choice, leave the set empty and skip decision scoring.
- The owner checks the answer key before any model run.

**Replay runner** (`eval/replay.py`)
- Runs every situation through all three modes, 5 fixed seeds each.
- Recall uses an evaluation-only question prompt over the same memory context. Vote uses the normal game prompt.

**Game runner** (`eval/games.py`)
- 7 players, all AI. One experimental player uses the mode under test; the rest use `recent`.
- 20 games per mode, using the same 20 seeds, so seat and role match across modes.
- Saves after each game and resumes without repeating finished games.
- First run one game per mode, estimate the total time, and wait for approval.

## Metrics
Per mode:
- recall accuracy
- reasonable-vote rate
- win rate of the experimental player's team, split by role
- illegal or unreadable moves, retries and fallback lines, counted separately
- role leaks (automatic check)
- prompt tokens, median and slowest reply time, peak GPU memory
- retrieved messages per `hybrid` turn, and how often `full` dropped history

Fallback lines are never counted as model speech.

## Outputs
- `eval/results/<timestamp>/`: one CSV for turns, one for games (gitignored)
- `eval/REPORT.md`: a table per metric with the raw counts, 95% intervals for rates, and a few simple charts
- `eval/review_sample.md`: 30 speeches per mode, with mode names hidden and a separate key, for the owner to mark false claims and role leaks. Mafia lies are counted apart from villager memory errors.

## Tests (no Ollama, no network)
- Every situation loads, and its answers are legal for that player.
- No evaluation prompt contains hidden information.
- All modes get the same situations and seeds.
- Resume skips finished games.
- Metric calculations are correct on a small fixed input.

## Done when
- `pytest -v` passes.
- The replay run and all 60 games finish.
- The report answers whether `hybrid` helped and what it cost, and says plainly if the difference is too small to tell. 20 games per mode is a pilot, not proof.

Do not commit, push or merge.

## Clarifications (approved before coding)
1. Pass `include_suspicion=False` for all three modes and for the baseline seats; record it in every metadata file.
2. Save the separate blind review key in gitignored `eval/results/<timestamp>/review_key.md`.
3. Use a fixed list of 20 deterministic 7-player seeds where the experimental seat is `villager` in 8 games, `mafia` in 6, and `detective` in 6 (matching seat and role across modes). Report win rate per role and note that the overall rate reflects this 8/6/6 mix, not natural role odds.
4. The 5 model seeds on one situation are not independent: average per situation, compare modes paired by situation, and compute 95% confidence intervals over situations, not over calls.
5. Count retrieved messages that remain in the final prompt after trimming, and log how many retrieved messages were trimmed.
6. Stop after `eval/situations/ANSWER_KEY.md` is ready for owner review before running any model.
