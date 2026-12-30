# Local Model Benchmark Report (TASK-02)

- **Timestamp:** 2026-12-30T21:53:33
- **Models tested:** `qwen3:4b`, `qwen3:1.7b`
- **Measured runs per prompt:** 10 (1 warm-up per model excluded from stats)
- **Parameters:** `num_ctx=4096`, `num_predict=150`, `temperature=0.7`, `seed=42`, `stream=false`, `think=false`
- **Vote format:** Ollama JSON schema requiring plain strings `vote` and `reason` (no target enum)
- **Power:** Laptop on mains power
- **GPU memory sampling:** `nvidia-smi` polled every ~0.25s during each call, plus baseline before model load
- **Raw CSV (gitignored):** `bench/results/20261230_215333.csv`
- **Full replies JSONL (gitignored):** `bench/results/20261230_215333_replies.jsonl`

## Warm-up calls (excluded from statistics)

| Model | Baseline GPU (MB) | Warm-up load (s) | Warm-up wall (s) | Prompt tokens | Processor split | Error |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `qwen3:4b` | 0 | 17.75 | 56.34 | 478 | N/A |  |
| `qwen3:1.7b` | 0 | 7.36 | 9.03 | 484 | 100% GPU |  |

## Measured results

| Model | Prompt | OK / Total | Failed | Median prompt tok | Median time (s) | Slowest (s) | Median prompt tok/s | Median output tok/s | Peak GPU (MB) | CPU/GPU split | Valid JSON | Legal vote | Empty | Cutoff | Thinking | OOM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen3:4b` | `speak_short` | 10/10 | 0 | 480 | 7.35 | 9.17 | 1385.1 | 21.9 | 2335 | 34%/66% CPU/GPU | - | - | 0 | 10 | 0 | 0 |
| `qwen3:4b` | `speak_long` | 10/10 | 0 | 2940 | 13.61 | 16.08 | 1289.6 | 13.6 | 2341 | 34%/66% CPU/GPU | - | - | 0 | 10 | 0 | 0 |
| `qwen3:4b` | `vote` | 10/10 | 0 | 669 | 3.49 | 3.81 | 1212.1 | 20.8 | 2357 | 34%/66% CPU/GPU | 100.0% | 100.0% | 0 | 0 | 0 | 0 |
| `qwen3:1.7b` | `speak_short` | 10/10 | 0 | 486 | 1.17 | 1.24 | 3987.8 | 72.9 | 1719 | 100% GPU | - | - | 0 | 0 | 0 | 0 |
| `qwen3:1.7b` | `speak_long` | 10/10 | 0 | 2946 | 2.31 | 2.42 | 3951.8 | 61.7 | 1719 | 100% GPU | - | - | 0 | 0 | 0 | 0 |
| `qwen3:1.7b` | `vote` | 10/10 | 0 | 674 | 0.87 | 0.98 | 3985.2 | 73.1 | 1723 | 100% GPU | 100.0% | 100.0% | 0 | 0 | 0 | 0 |

### Prompt token target check

Expected ranges: `speak_short` ~500 tokens, `speak_long` 2700–3300 tokens.

- `qwen3:4b` `speak_short`: 480 tokens (OK)
- `qwen3:4b` `speak_long`: 2940 tokens (OK)
- `qwen3:1.7b` `speak_short`: 486 tokens (OK)
- `qwen3:1.7b` `speak_long`: 2946 tokens (OK)

## Approximate game time estimates (using median wall-clock reply times)

These figures are **approximate** (night actions are modeled as `vote`-sized JSON calls, and all Day 2+ speeches use `speak_long` as a conservative upper-bound proxy).

Assumed internally consistent Task 01 scenarios:

- **5-player game (28 calls; approximate):** `1M, 1D, 3V`; detective survives Nights 1–2; ties on Day 1 and Day 2.
  - Day 1 (`5` alive): `5 speak_short + 5 vote` (tie → `5` alive); Night 1 (`1M + 1D`): `2 night` (`1V` killed → `4` alive: `1M, 1D, 2V`).
  - Day 2 (`4` alive): `4 speak_long + 4 vote` (tie → `4` alive); Night 2 (`1M + 1D`): `2 night` (`1V` killed → `3` alive: `1M, 1D, 1V`).
  - Day 3 (`3` alive): `3 speak_long + 3 vote` (elimination ends the game).
  - Total: **5 `speak_short`, 7 `speak_long`, 16 `vote`-sized** (12 votes + 4 night actions).
- **7-player game (47 calls; approximate):** `2M, 1D, 4V`; detective survives Nights 1–3; ties on Day 1 and Day 3; 1 mafia eliminated Day 2.
  - Day 1 (`7` alive): `7 speak_short + 7 vote` (tie → `7` alive); Night 1 (`2M + 1D`): `3 night` (`1V` killed → `6` alive: `2M, 1D, 3V`).
  - Day 2 (`6` alive): `6 speak_long + 6 vote` (`1M` eliminated → `5` alive: `1M, 1D, 3V`); Night 2 (`1M + 1D`): `2 night` (`1V` killed → `4` alive: `1M, 1D, 2V`).
  - Day 3 (`4` alive): `4 speak_long + 4 vote` (tie → `4` alive); Night 3 (`1M + 1D`): `2 night` (`1V` killed → `3` alive: `1M, 1D, 1V`).
  - Day 4 (`3` alive): `3 speak_long + 3 vote` (elimination ends the game).
  - Total: **7 `speak_short`, 13 `speak_long`, 27 `vote`-sized** (20 votes + 7 night actions).

| Model | Setup | 1 game (approx.) | 60 pilot games (approx.) |
| --- | --- | ---: | ---: |
| `qwen3:4b` | 5-player (28 calls) | 3m 8s | 3h 7m |
| `qwen3:4b` | 7-player (47 calls) | 5m 23s | 5h 22m |
| `qwen3:1.7b` | 5-player (28 calls) | 35.9s | 35m 55s |
| `qwen3:1.7b` | 7-player (47 calls) | 1m 2s | 1h 1m |

## Model decision

Rule: choose `qwen3:4b` if all measured calls completed (0 failures), median `speak_long` <= 15s, legal-vote rate >= 90%, and 0 OOM errors; otherwise apply the same checks to `qwen3:1.7b`.

| Model | Failed calls | `speak_long` median <= 15s | Legal votes >= 90% | 0 OOM errors | Verdict |
| --- | --- | --- | --- | --- | --- |
| `qwen3:4b` | 0 (PASS) | 13.61s (PASS) | 100.0% (PASS) | 0 (PASS) | PASS |
| `qwen3:1.7b` | 0 (PASS) | 2.31s (PASS) | 100.0% (PASS) | 0 (PASS) | PASS |

**Chosen model:** `qwen3:4b` — passed all checks (0 failed calls, speak_long median 13.61s <= 15s, legal votes 100.0% >= 90%, 0 OOM errors). Other tested: `qwen3:1.7b` passed all checks (0 failed calls, speak_long median 2.31s <= 15s, legal votes 100.0% >= 90%, 0 OOM errors).
