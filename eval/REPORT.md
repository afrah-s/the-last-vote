# Task 05 Evaluation Report: `recent` vs `full` vs `hybrid`

> **Pilot caveat:** 20 games per mode is a pilot, not statistical proof. The overall game win rate reflects a fixed balanced experimental-seat mix (**8 villager / 6 mafia / 6 detective**), **not** natural 7-player role odds (4/7, 2/7, 1/7).

Both metadata files (`replay_metadata.json` and `games_metadata.json`) record commit `85735bf` (`85735bf3b202936aac96e49eb53aaf75899f201e`). These results apply to `qwen3:1.7b` and version 1 rules (5- and 7-player setups, `include_suspicion=False`, frozen Task 04 prompts and retries).

## Frozen settings
```json
{
  "git_commit": "85735bf3b202936aac96e49eb53aaf75899f201e",
  "model": "qwen3:1.7b",
  "think": false,
  "stream": false,
  "temperature": 0.7,
  "max_speech_attempts": 3,
  "speech_retry_temp_step": 0.25,
  "max_speech_retry_temp": 1.15,
  "repeat_similarity_threshold": 0.85,
  "num_ctx": 4096,
  "num_predict": 150,
  "recent_chat_limit": 8,
  "hybrid_top_k": 4,
  "include_suspicion": false,
  "python_version": "3.13.7",
  "kind": "games",
  "player_count": 7,
  "modes": [
    "recent",
    "full",
    "hybrid"
  ],
  "game_seeds": [
    100,
    101,
    102,
    103,
    104,
    105,
    106,
    107,
    108,
    109,
    110,
    111,
    112,
    117,
    119,
    120,
    121,
    124,
    134,
    138
  ],
  "role_mix_note": "Experimental seat uses a fixed 8 villager / 6 mafia / 6 detective mix (not natural 7-player odds of 4/7, 2/7, 1/7).",
  "baseline_players_mode": "recent",
  "use_chroma": true
}
```

## 1. Replay recall (situation-averaged; 95% bootstrap CI over situations)

The 5 model seeds per situation are averaged into one score per situation first; intervals and paired differences are computed across situations, not across calls.

| Mode | Raw calls | Situations | Mean accuracy | 95% CI | Older >8 mean (95% CI) |
| --- | ---: | ---: | ---: | --- | --- |
| `recent` | 53/130 | 26 | 40.8% | [23.1%, 59.2%] | 3.8% [0.0%, 10.0%] (n=16) |
| `full` | 125/130 | 26 | 96.2% | [88.5%, 100.0%] | 93.8% [81.2%, 100.0%] (n=16) |
| `hybrid` | 105/130 | 26 | 80.8% | [65.4%, 96.2%] | 68.8% [43.8%, 87.5%] (n=16) |

```text
recall recent |########------------| 40.8%
recall full   |###################-| 96.2%
recall hybrid |################----| 80.8%
```

**Paired recall differences (by situation):**

- `hybrid_minus_recent`: 40.0% (95% CI [22.3%, 58.5%], n=26)
- `hybrid_minus_full`: -15.4% (95% CI [-30.8%, -3.8%], n=26)
- `full_minus_recent`: 55.4% (95% CI [36.9%, 73.8%], n=26)

## 2. Replay reasonable-vote rate (situation-averaged; 95% bootstrap CI over situations)

Note: `reasonable_vote` scores **target selection only** (not evidence validation / full move acceptance). In the saved `full` replay replies reconstructed against `build_vote_prompt`, **`24/130`** votes had invalid evidence, including **`4/33`** scored reasonable votes. (`task05_main/replay_turns.csv` predates the `evidence_valid` column; future runs log `evidence_valid` per vote and `eval/report.py` summarizes it automatically.)

| Mode | Raw calls | Scored situations | Mean rate | 95% CI | Illegal/unreadable | Prompt leaks |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| `recent` | 12/60 | 12 | 20.0% | [0.0%, 41.7%] | 10 | 0 |
| `full` | 33/60 | 12 | 55.0% | [30.0%, 80.0%] | 0 | 0 |
| `hybrid` | 8/60 | 12 | 13.3% | [0.0%, 30.0%] | 2 | 0 |

```text
vote   recent |####----------------| 20.0%
vote   full   |###########---------| 55.0%
vote   hybrid |###-----------------| 13.3%
```

**Paired vote differences (by situation):**

- `hybrid_minus_recent`: -6.7% (95% CI [-28.3%, 11.7%], n=12)
- `hybrid_minus_full`: -41.7% (95% CI [-63.3%, -20.0%], n=12)
- `full_minus_recent`: 35.0% (95% CI [1.7%, 65.0%], n=12)

## 2b. Needed-event prompt hit rate (all `needed_event_ids` present in final prompt)

| Mode | Recall prompt hits | Vote prompt hits |
| --- | ---: | ---: |
| `recent` | 10/26 (38.5%) | 10/26 (38.5%) |
| `full` | 26/26 (100.0%) | 26/26 (100.0%) |
| `hybrid` | 22/26 (84.6%) | 22/26 (84.6%) |

## 2c. Recall and vote accuracy where the needed event reached the prompt

Conditioned strictly on rows with `all_needed_in_prompt = True` (separates small-model reasoning errors from missing-event/retrieval failures; situation sets differ per mode).

| Mode | Recall when hit (calls) | Situations | Mean (95% CI) | Vote when hit (calls) | Situations | Mean (95% CI) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| `recent` | 50/50 | 10 | 100.0% [100.0%, 100.0%] | 5/15 | 3 | 33.3% [0.0%, 100.0%] |
| `full` | 125/130 | 26 | 96.2% [88.5%, 100.0%] | 33/60 | 12 | 55.0% [30.0%, 80.0%] |
| `hybrid` | 105/110 | 22 | 95.5% [86.4%, 100.0%] | 7/50 | 10 | 14.0% [0.0%, 34.0%] |

## 2d. Post-hoc vote split: detective-check vs older-chat situations

> **Post-hoc / exploratory:** This split was added after viewing the saved replay results and has small situation counts; treat it as descriptive only.

| Mode | Detective-check votes (calls) | n | Mean (95% CI) | Older-chat votes (calls) | n | Mean (95% CI) |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| `recent` | 10/25 | 5 | 40.0% [0.0%, 80.0%] | 2/35 | 7 | 5.7% [0.0%, 17.1%] |
| `full` | 5/25 | 5 | 20.0% [0.0%, 60.0%] | 28/35 | 7 | 80.0% [57.1%, 97.1%] |
| `hybrid` | 4/25 | 5 | 16.0% [0.0%, 48.0%] | 4/35 | 7 | 11.4% [0.0%, 28.6%] |

## 3. Full games (experimental seat vs 6 `recent` seats; 20 matched seeds/mode)

| Mode | Overall win (8V/6M/6D mix) | 95% Wilson CI | Villager | Detective | Mafia |
| --- | ---: | --- | ---: | ---: | ---: |
| `recent` | 4/20 (20.0%) | [8.1%, 41.6%] | 1/8 (12.5%) | 1/6 (16.7%) | 2/6 (33.3%) |
| `full` | 7/20 (35.0%) | [18.1%, 56.7%] | 1/8 (12.5%) | 1/6 (16.7%) | 5/6 (83.3%) |
| `hybrid` | 6/20 (30.0%) | [14.5%, 51.9%] | 1/8 (12.5%) | 1/6 (16.7%) | 4/6 (66.7%) |

```text
win    recent |####----------------| 20.0%
win    full   |#######-------------| 35.0%
win    hybrid |######--------------| 30.0%
```

**Paired win-rate differences (by matched seed):**

- `hybrid_minus_recent`: 10.0% (95% CI [0.0%, 25.0%], n=20)
- `hybrid_minus_full`: -5.0% (95% CI [-15.0%, 0.0%], n=20)
- `full_minus_recent`: 15.0% (95% CI [0.0%, 30.0%], n=20)

## 4. Moves, leaks, cost, and retrieval (experimental seat in games)

Fallback lines are counted separately and never counted as model speech.

| Mode | Model speeches | Illegal/unreadable | Retries | Fallback lines | Engine fallbacks | Mafia teammate votes | Teammate retries | Prompt leaks (all seats) | Speech leaks (exp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `recent` | 32 | 3 | 44 | 8 | 1 | 0/14 | 0 | 0 | 0 |
| `full` | 31 | 3 | 53 | 9 | 1 | 0/15 | 0 | 0 | 0 |
| `hybrid` | 28 | 3 | 49 | 12 | 1 | 0/14 | 0 | 0 | 0 |

| Mode | Median prompt tok | Max prompt tok | Median reply (s) | Slowest (s) | Peak GPU (MB) | Mean retrieved (after trim) | Retrieved trimmed | Dropped-history turns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `recent` | 804 | 1286 | 0.75 | 1.79 | 1725 | 0.00 | 0 | 0 |
| `full` | 860 | 1793 | 0.77 | 2.11 | 1725 | 0.00 | 0 | 0 |
| `hybrid` | 917 | 1739 | 0.79 | 1.76 | 1725 | 1.34 | 0 | 0 |

## 5. Did `hybrid` help, and what did it cost?

**`hybrid` vs `recent`:**
- **Replay recall (`hybrid - recent`):** higher by 40.0% (95% CI [22.3%, 58.5%], n=26).
- **Replay votes (`hybrid - recent`):** difference too small / noisy to tell (mean diff -6.7%, 95% CI [-28.3%, 11.7%], n=12).
- **Full-game win rate (`hybrid - recent`):** difference too small / noisy to tell (mean diff 10.0%, 95% CI [0.0%, 25.0%], n=20; 20-game pilot).

**`hybrid` vs `full`:**
- **Replay recall (`hybrid - full`):** lower by 15.4% (95% CI [-30.8%, -3.8%], n=26).
- **Replay votes (`hybrid - full`):** lower by 41.7% (95% CI [-63.3%, -20.0%], n=12).
- **Full-game win rate (`hybrid - full`):** difference too small / noisy to tell (mean diff -5.0%, 95% CI [-15.0%, 0.0%], n=20; 20-game pilot).

**Token and reply-time cost:**
- `recent`: games median/max `804`/`1286` tok, median/slowest `0.75s`/`1.79s`, peak GPU `1725 MB`, dropped turns `0`; replay median/max `858`/`1127` tok, median/slowest `1.06s`/`14.06s`.
- `full`: games median/max `860`/`1793` tok, median/slowest `0.77s`/`2.11s`, peak GPU `1725 MB`, dropped turns `0`; replay median/max `965`/`1457` tok, median/slowest `1.07s`/`2.50s`.
- `hybrid`: games median/max `917`/`1739` tok, median/slowest `0.79s`/`1.76s`, peak GPU `1725 MB`, dropped turns `0`; replay median/max `1124`/`1516` tok, median/slowest `1.00s`/`3.80s`.
- **Human review:** mark `eval/review_sample.md` before checking the gitignored key in `eval/results/<timestamp>/review_key.md` (separate mafia lies from villager memory errors).

## 6. Known limitations of the saved situation set

- **Repeated filler speeches:** Intermediate turns in the scripted situations reuse a small pool of 12 neutral filler lines. That reduces phrasing diversity compared to live model games and may affect Chroma semantic ranking in `hybrid` mode.
- **Shared-game recipes (not fully independent):** Several situations reuse the same `GameEngine` seed (5p s1: S01, S12, S20; 7p s2: S05, S08, S14; 7p s10: S06, S25; 7p s38: S13, S17, S26). Treat the 26 situations as correlated scenario probes rather than 26 fully independent games. Resampling the `19` distinct `(player_count, game_seed)` clusters (`10,000` bootstrap resamples, `seed=202605`) for `hybrid - recent` recall gives:
  - **Situation-weighted cluster bootstrap** (preserving the headline `+40.0%` mean): **`+40.0%` (95% CI `[20.0%, 58.0%]`)**.
  - **Equal-cluster-weighted bootstrap** (each of the `19` clusters weighted equally, changing the weighting): **`+31.8%` (95% CI `[14.2%, 50.7%]`)**.
  Both show wider uncertainty than the unclustered `[22.3%, 58.5%]` interval, while remaining positive.
- **Real-length histories only:** Synthetic 43-speech overflow cases were excluded, so `full` mode rarely hits the 4096-token limit under reachable 5p/7p histories (max 20 speeches).

## AI-assisted speech review

> **Disclosure:** This first-pass review of `eval/review_sample.md` was **marked by AI, not by a human**. Marks were verified against `eval/results/task05_main/game_turns.csv` and then counted using the gitignored `review_key.md`. **Note:** rerunning `python -m eval.report` would overwrite this section.

### Distinct-text summary
- Total sampled model speeches: **`88`** (`30` `recent`, `30` `full`, `28` `hybrid`; fallback lines excluded — `hybrid` only produced `28` non-fallback experimental-seat speeches across the 20 games).
- Per-sample annotations (without mode names, joinable against gitignored `review_key.md`): [review_annotations_ai.json](review_annotations_ai.json).
- Distinct texts: **`51`** (`0` unassigned, `0` conflicts; **`22`** texts repeat identically across modes).
- Invented content (e.g., town council, sheriff, weather, chapel, forest, alibi, scream, murder scene): **`42/51`** distinct texts. *(One borderline mark: Sample `32` uses vague `"what they hid"` without a named prop.)*
- Needed game log to judge: **`9/51`** distinct texts.
- **Clear role leaks:** **`0/88`** (matches automatic prompt and speech leak checks).

### Counts by mode (after propagating marks to exact repeats)

| Mode | Total samples | Invented content | By role (V / D / M) | Need log | By role (V / D / M) | Clear role leaks |
| --- | ---: | ---: | --- | ---: | --- | ---: |
| `recent` | 30 | 25 (83.3%) | 8 / 8 / 9 | 5 | 1 / 3 / 1 | 0 |
| `full` | 30 | 25 (83.3%) | 8 / 8 / 9 | 5 | 1 / 3 / 1 | 0 |
| `hybrid` | 28 | 21 (75.0%) | 9 / 6 / 6 | 7 | 2 / 3 / 2 | 0 |

*(**Caveat:** Repeated speeches across modes — caused by shared game seeds and baseline `recent` seats speaking identically on Day 1 — make mode comparisons from this sample weak. Treat the key takeaway as cross-mode: invented story details spread rapidly by echoing once introduced.)*

### Confirmed false claims (verified against `game_turns.csv`)
**Villager / detective factual or memory errors:**
- **Sample `14`** (`full`, repeats `24` `recent`, `61` `hybrid`; `s103` D1 `P6`, villager): claimed `P5` mentioned `"the town"` when only `P1`, `P2`, and `P3` did.
- **Sample `41`** (`hybrid`, `s111` D2 `P2`, villager): claimed `P3` and `P4` both said they saw the murder scene without being caught (`P2` itself made that claim in Sample `2`, repeated as `29`/`83`).
- **Sample `46`** (`full`, repeat `75` `recent`; `s109` D2 `P7`, detective): claimed `P6` was `"the only one who has not been eliminated yet"` on Day 2 while multiple players were alive.
- **Sample `51`** (`recent`, `s100` D1 `P5`, villager): claimed `P6` `"has been more engaged, speaking up"` before `P6` had spoken on Day 1.
- **Partial / minor errors from `need_log`:** **Sample `18`** (repeat `21`; `P7` never said `"keeping an open mind"`), **Sample `27`** (repeats `58`, `84`; swapped `"P3 said nothing"` to `"P2 said nothing"`), and **Sample `12`** (repeats `72`, `76`; exaggerated `P3` as `"remain silent"`). **Sample `57`** cited a real Day 1 vote (`P4 -> P6`) but inverted its meaning (`"to support"` `P6`).

**Checked and NOT false claims / NOT role leaks:**
- **Sample `15`** (`hybrid`, `s134` D2 `P1`, detective): calling `P3` `"a mafia member"` was **true** and backed by `P1`'s real Night 1 detective check (only the echoed `"sheriff's favoring the east side"` topic was invented).
- **Sample `2`** (`hybrid`, repeats `29` `recent`, `83` `full`; `s111` D1 `P2`, villager): echoed invented flavor (`"murder scene"`), no role leak.

**Mafia chatter (counted separately from villager memory errors):**
- **Sample `40`** (repeat `80`; `s101` D1 `P6`, mafia): minor distortion calling `P1` silent/watching.
- **Sample `43`** (`hybrid`, `s117` D2 `P2`, mafia) and **Sample `62`** (`recent`, `s101` D1 `P6`, mafia): clean gameplay statements.
- **Sample `78`** (`hybrid`, `s121` D2 `P3`, detective): accurate report of `P6`'s Day 1 speech.
