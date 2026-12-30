# Task 03 Report: Local AI Players and Personalities

All automated `--all-ai` games were run with `qwen3:1.7b` through Ollama (`think: false`, `stream: false`, `num_ctx: 4096`, `num_predict: 150`, `temperature: 0.7`, `recent_chat: 8`, repeat threshold `0.85`). Raw prompt/reply/timing logs are saved under `logs/` (gitignored).

Current code matches **Round 2**: the Round 3 speech-grounding wording experiment was reverted, while the earlier identity (`claims_other_player_identity`, third-person self-reference retry), non-quoting retry hints, and living/dead lists remain in place.

## Corrected passed speaking turns table (verified from all 9 raw logs)

| Setup | Seed | Round 1: initial prompt (`22:34`) | Round 2: identity, retry, anti-copying, dead-player lists (`22:56`, active) | Round 3: grounding wording experiment (`23:07`, reverted) |
| --- | ---: | ---: | ---: | ---: |
| 5-player | 1 | **5/8** (62.5%) | **2/8** (25.0%) | **3/8** (37.5%) |
| 5-player | 2 | **1/8** (12.5%) | **0/8** (0.0%) | **3/8** (37.5%) |
| 7-player | 1 | **3/12** (25.0%) | **3/13** (23.1%) | **6/15** (40.0%) |
| **Total** | — | **9/28** (32.1%) | **5/29** (17.2%) | **12/31** (38.7%) |

*(Correction note: the earlier report mistakenly listed `5/8` instead of `2/8` for Round 2 5-player seed 1. Round 1 logs: `20261230_223422_p5_s1.jsonl`, `20261230_223455_p5_s2.jsonl`, `20261230_223526_p7_s1.jsonl`. Round 2 logs: `20261230_225628_p5_s1.jsonl`, `20261230_225702_p5_s2.jsonl`, `20261230_225729_p7_s1.jsonl`. Round 3 logs: `20261230_230728_p5_s1.jsonl`, `20261230_230759_p5_s2.jsonl`, `20261230_230818_p7_s1.jsonl`.)*

Because these are separate runs, model outputs and game paths differ across rounds (e.g., speaking-turn denominators vary with ties and deaths), so pass-rate differences are descriptive.

## Per-game stats (Round 2 active code, and Round 3 reverted experiment)

### Round 2 (active code)
| Setup | Seed | Passed turns | Attempts | Retries | Median reply | Slowest | Raw log (gitignored) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 5-player | 1 | 2/8 | 20 | 2 | 0.90s | 7.68s | `logs/20261230_225628_p5_s1.jsonl` |
| 5-player | 2 | 0/8 | 20 | 2 | 0.83s | 1.35s | `logs/20261230_225702_p5_s2.jsonl` |
| 7-player | 1 | 3/13 | 40 | 8 | 0.84s | 2.35s | `logs/20261230_225729_p7_s1.jsonl` |
| **Total** | — | **5/29** | **80** | **12** | — | — | — |

Checks fired: `repeat=12`, `self_id_slip=6` (`self_id_kept=2`), `illegal_target=3` (`vote_engine_fallback=1`), `speech_impersonation=0`, `empty=0`, `cutoff=0`, `thinking=0`, `invalid_json=0`, `bad_evidence=0`, `client_error=0`. Outcomes: `accepted=60`, `retry=12`, `pass_turn=5`, `kept_self_id_slip=2`, `engine_fallback=1`.

### Round 3 (reverted wording experiment)
| Setup | Seed | Passed turns | Attempts | Retries | Median reply | Slowest | Raw log (gitignored) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 5-player | 1 | 3/8 | 26 | 8 | 0.79s | 7.70s | `logs/20261230_230728_p5_s1.jsonl` |
| 5-player | 2 | 3/8 | 23 | 5 | 0.81s | 1.46s | `logs/20261230_230759_p5_s2.jsonl` |
| 7-player | 1 | 6/15 | 41 | 7 | 0.98s | 1.39s | `logs/20261230_230818_p7_s1.jsonl` |
| **Total** | — | **12/31** | **90** | **20** | — | — | — |

Checks fired: `repeat=27`, `self_id_slip=10` (`kept_self_id_slip=2`), `bad_evidence=2` (`kept_bad_evidence=1`), `illegal_target=1`. Outcomes: `accepted=55`, `retry=20`, `pass_turn=12`, `kept_self_id_slip=2`, `kept_bad_evidence=1`.

## Hidden-information audit (`tests/test_hidden_info.py`)

`pytest -v` passed **`59 passed, 1 warning in 1.57s`**, including:
- `test_hidden_information_audit_all_prompts_including_retries_and_dead_players[5]` and `[7]` in `tests/test_hidden_info.py` — captures every prompt sent to every player across speeches, votes, night actions, and forced `attempt == 1` retries (`""` speech, `"not-valid-json"` vote, `"P99"` night target), confirming:
  - Dead players are never prompted after death (both day elimination and night kill occurred in the audited games).
  - No prompt leaks another player's hidden role, private detective result, private mafia night choice, or engine-only `illegal_action` event (except mafia teammates for mafia).
  - Contiguous visible event numbering `[Event 1..N]` with zero hidden-event gaps.
- `test_human_mode_screen_output_audit_all_roles` in `tests/test_hidden_info.py` — runs full human-mode games across all 3 roles (`villager`, `detective`, `mafia`) in both 5- and 7-player setups with an injected `illegal_action`, confirming nothing hidden prints before `=== Post-game Reveal ===`.
- Temporary role-leak proof: temporarily inserting `"TEMP_LEAK_TEST: P1 is mafia"` in `ai/prompts.py` caused both `[5]` and `[7]` prompt audit tests to fail immediately (`2 failed, 1 passed`); removing that line restored `59 passed, 1 warning in 1.57s`. No real leaks were found.

## Known limitations (`qwen3:1.7b` at Week 2)

- **Unsupported claims / invented facts:** In both Round 2 and Round 3, `qwen3:1.7b` still invented out-of-game claims not present in the event log — e.g., Round 2 Game 1 Day 1 *"P2 just bought a new car"*, Round 2 Game 2 Day 1 *"avoiding eye contact around the village hall"*, and Round 3 Game 2 Day 1 *"I privately know that P2 has been avoiding eye contact with P3"*. Later players echoed those invented claims. Automated checks do not verify whether a free-text claim is supported by the event record.
- **Repetition and echoing:** Cross-player repetition and paraphrasing remained frequent across all rounds (`repeat=22` in Round 1, `12` in Round 2, `27` in Round 3), causing passed speaking turns (`9/28`, `5/29`, `12/31`). Paraphrased echoes below the `0.85` `SequenceMatcher` threshold still slip through (e.g., chaining *"plans for the day"* or repeating the previous question).
- **Self-identity slips and vague reasons:** Occasional third-person self-references still occurred (and were kept & flagged after retry if non-repeating). Mechanically valid `evidence` numbers can still accompany generic or backwards vote reasons, and mafia players occasionally voted teammates.

## Full transcript (Round 2 active code, Game 2: 5 players, seed 2)

```text
The Last Vote | Players: 5 | Seed: 2 | Model: qwen3:1.7b
Mode: all-AI (only public events shown until game end).

[Day 1] P1: P2 has been acting suspiciously around the village hall, avoiding eye contact with the villagers.
[Day 1] P2: P1's statement suggests P2 is acting strangely. What is P1's motive for making this accusation?
[Day 1] P3: P2's question seems to imply they are trying to uncover the truth behind P1's accusations. What is P4's motive for avoiding the village hall?
[Day 1] P4: P3's motive for avoiding the village hall is unclear, but their avoidance may be linked to their own suspicions about P1's intentions.
[Day 1] P5: P3's avoidance of the village hall may be motivated by a desire to protect their own interests, but their lack of transparency raises questions about their true intentions.
[Day 1] P1 voted for P2
[Day 1] P2 voted for P3
[Day 1] P3 voted for P4
[Day 1] P4 voted for P3
[Day 1] P5 voted for P3
[Day 1] P3 was eliminated (3 votes).
[Night 1] P4 was eliminated during the night.
[Day 2] P1: P2's avoidance of the village hall may be motivated by a desire to avoid scrutiny or protect their own interests.
[Day 2] P2: I heard P1 and P2 discussing P2's suspicious behavior, and P5 also mentioned P3's motives. What is P1's real motive for accusing P2?
[Day 2] P5: P2's avoidance of the village hall may be a strategic move to test the loyalty of others, but their reluctance to share information could be a sign of deeper motives.
[Day 2] P1 voted for P5
[Day 2] P2 voted for P5
[Day 2] P5 voted for P2
[Day 2] P5 was eliminated (2 votes).
[Game Over] Winner: village

=== Post-game Reveal ===
  P1: villager (Consensus Builder)
  P2: detective (Evidence Tracker)
  P3: villager (Quiet Observer)
  P4: villager (Sharp Questioner)
  P5: mafia (Cautious Skeptic)

Result: village | Days: 2 | Living: P1, P2
AI checks: retries=2, fallbacks=0, self_id_kept=2, bad_evidence_kept=0, median_reply=0.83s
Raw log (gitignored): logs\20261230_225702_p5_s2.jsonl
```
