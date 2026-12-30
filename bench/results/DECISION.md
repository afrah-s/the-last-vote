# Model Selection Decision (TASK-02)

**Chosen model:** `qwen3:1.7b` (overriding the automated verdict of `qwen3:4b` in [REPORT.md](REPORT.md)).

## Why `qwen3:1.7b` instead of `qwen3:4b`
1. **Unusable speech replies from `qwen3:4b`:** All 20 measured `qwen3:4b` speech calls (`10/10` `speak_short` and `10/10` `speak_long` in `20261230_215333_replies.jsonl`) hit the `num_predict=150` token limit (`done_reason=length`) while recapping the prompt in third-person preamble (e.g., `"We are playing Mafia as P3 (villager)..."` / `"First, I need to understand the current situation..."`), never producing an in-character statement. (On `vote` JSON calls, `qwen3:4b` finished cleanly with `100.0%` legal votes.)
2. **Unstable `qwen3:4b` latency across identical runs:** With unchanged settings (`num_ctx=4096`, `num_predict=150`, `temperature=0.7`, `seed=42`, `think=false`, `34%/66% CPU/GPU` split), `qwen3:4b`'s `speak_long` median swung from **`30.35s`** (run `20261230_212622`, FAIL) to **`13.61s`** (run `20261230_215333`, PASS; slowest `16.08s`).
3. **`qwen3:1.7b` headroom and stability:** Fits `100% GPU` (`1719–1723 MB` peak VRAM), `0` failed calls, `0` OOM errors, `0` cutoffs, `0` thinking text, `100.0%` valid and legal votes, and `speak_long` median `2.31s` on `20261230_215333` (`3.14s` on `20261230_212622`). Approximate game time: ~36s (5-player) / ~1m 2s (7-player) vs. ~3m 8s / ~5m 23s for `qwen3:4b` on the faster run.

## Known `qwen3:1.7b` weaknesses to address in Week 2
- **Self-identity slips:** Refers to its own player ID (`P3`) in the third person (e.g., asking to *"hear more from P3 and P5"* or saying *"P4 and P3 remain neutral"* / *"P3, you have the last vote"*).
- **Repetitive speeches:** Reuses very similar openings and sentence patterns across calls.
- **Vague vote reasons:** Gives generic explanations instead of citing concrete statements or voting evidence.
