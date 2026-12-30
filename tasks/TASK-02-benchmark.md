# TASK-02: Local model benchmark

## Goal
Measure whether `qwen3:4b` is fast enough on the RTX 2050 laptop for AI Mafia, or whether to use `qwen3:1.7b`.

## Branch
`task-02-benchmark`, created from `main` after `task-01-engine` is merged.

## Scope
In: a standalone benchmark script, its tests and a results report.
Out: the AI player adapter, personalities, memory, and any change to `engine/`.

## Build
`bench/benchmark.py`, calling Ollama's local `/api/chat` with `stream: false` and `think: false`.

Command line options: `--models`, `--runs` (default 10), `--num-ctx` (default 4096).

Three fixed prompts, stored in `bench/prompts.py`:
1. **speak_short**: a day-one statement with little history (about 500 tokens).
2. **speak_long**: a statement with a full seven-player history (about 3000 tokens).
3. **vote**: choose one legal target and answer as JSON: `{"vote": "<name>", "reason": "<one sentence>"}`.

Prompts are hand-written fake game states. They contain no hidden role other than the speaker's own.

Use the same temperature, seed and output limit (`num_predict: 150`) for both models.

## Record for every call
- Model, prompt name, run number
- Wall-clock reply time
- From Ollama: `load_duration`, `prompt_eval_count`, `prompt_eval_duration`, `eval_count`, `eval_duration` (durations are in nanoseconds)
- Prompt and output tokens per second
- GPU memory used, from `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`
- CPU/GPU split, from `ollama ps`
- For `vote`: whether the JSON parsed and the target was legal
- Whether the reply was empty, cut off, or contained thinking text

## Method
- Make one warm-up call per model and report its load time separately.
- Exclude warm-up calls from the statistics.
- Vary a short run ID at the **start** of each prompt, so prompt caching does not make later runs look faster.
- Unload one model before testing the next.
- Run on mains power, and note this in the report.

## Outputs
- `bench/results/<timestamp>.csv`: one row per call
- `bench/results/REPORT.md`: median and slowest reply time, median tokens/sec, peak GPU memory and legal-vote rate, per model and prompt
- An estimate of one full game's model time, and of 60 pilot games (20 per memory version). State the assumed number of calls per game.

## Decision rule
Use `qwen3:4b` if all of these hold on the measured data:
- median `speak_long` reply time is 15 seconds or less
- at least 90% of votes are legal, readable JSON
- no out-of-memory errors

Otherwise apply the same checks to `qwen3:1.7b`. If both fail, report it and stop; do not tune further in this task.

## Done when
- One command benchmarks both models and writes the CSV and report.
- `pytest -v` passes, with tests for the statistics and vote checking that do not need Ollama.
- A clear error appears if Ollama is not running or a model is not pulled.
- The report states which model was chosen and why.

## Clarifications
2. Gitignore `bench/results/*.csv`; keep `bench/results/REPORT.md` tracked.
3. Use Ollama's `format` with a JSON schema requiring `vote` and `reason`, both plain strings. Do not restrict `vote` to an enum of names, so target legality is still tested.
4. Use `temperature: 0.7` and `seed: 42`.
5. Poll `nvidia-smi` roughly every 0.25s during each call, and also record baseline GPU memory before loading each model.
