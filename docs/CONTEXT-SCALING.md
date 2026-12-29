# Context scaling: Muse-Glimmer on an RTX 4080 16 GB — 128K / 512K / 1M measured

**Date:** 2026-12-28/29 · **Engine:** native-Windows Tundra build (sm_89 SASS — see
[TUNDRA-WINDOWS.md](TUNDRA-WINDOWS.md)) · **Model:** Muse-Glimmer-1.5-30B GSQ-RCO IQ3_XXS +
DFlash Q4_K drafter · int8 KV, `kv-spill-dir` enabled · Windows 11, driver 610.88, 32 GB RAM.

Interactive charts: [context-scaling-dashboard.html](context-scaling-dashboard.html) (self-contained, open in a browser).

## Method

Harness: [`scripts/bench_ctx_scaling.py`](../scripts/bench_ctx_scaling.py) (paths inside are machine-specific).

- **Prompt:** deterministic filler prose (~4.3 chars/token, calibrated from the engine itself) with two hidden
  `CODE-<tag>-A` / `CODE-<tag>-B` access codes injected at **10% and 90% depth** — a needle-in-haystack that cannot
  be answered from the prompt's beginning alone.
- **TTFT** = first streamed token (content or reasoning). **Decode** = output tokens ÷ (total − TTFT).
- **VRAM / RAM** sampled every 2 s by a sampler thread (`nvidia-smi` + `GlobalMemoryStatusEx`); peaks reported.
- One request per size, temperature 0.2, output budget 256–400 tokens (reasoning included).

## Results

| Context | Prompt tokens | Prefill (avg) | TTFT | Decode at full ctx | VRAM peak | RAM peak | Recall 10%/90% |
|---|---|---|---|---|---|---|---|
| **128K** | 125,164 | ~1,880 tok/s | **70 s** | **164 tok/s** | 13.7 GB | ~16 GB | ⚠️ quirk (below) |
| **512K** | 500,373 | ~803 tok/s | **623 s (10.4 min)** | **84 tok/s** | 15.8 GB | 13.6 GB | ✅ both codes |
| **1M** | 1,000,784 | 24.8 tok/s (318 → 25, spill-bound) | **40,373 s (11 h 13 m)** | 2.7 tok/s | 15.7 GB | **22.3 of 32 GB** | ✅ both codes |
| 128K, fp16-KV discriminator | 125,164 | — | 66.5 s | ~158 tok/s | 12.9 GB | — | ⚠️ same quirk |

## Findings

- **Sweet spot: 128K–512K.** A minute to read 128K, then the model talks *faster* than its short-prompt baseline —
  the drafter loves the structured context (164 tok/s vs 78–85 on small prompts).
- **512K is the biggest no-compromise setting:** entire context resident on the card, 84 tok/s decode at full
  context, perfect hidden-detail recall.
- **1M works — "can, not should" on 16 GB.** KV streams to system RAM via `kv-spill-dir`; prefill decays
  318 → 25 tok/s as spill grows; 11 h 13 m to read 1M tokens. The remarkable part: recall is still exact
  — both codes found in a 1,000,784-token context.
- **Right-size the server per deployment.** A 1M-configured server collapses prefill for smaller prompts
  (~200 tok/s for a 125K prompt). Set `--ctx` to your real ceiling.
- **Default changed to 512K** (2026-12-29): `glimmer.json` `--ctx 524288`. Costs nothing at idle — KV is
  allocated as the context fills, spilling only when VRAM is exhausted.

## The 128K recall quirk (non-monotonic; upstream report pending)

At exactly 128K the model's reasoning echoes the document's beginning instead of answering — while 10K,
512K and 1M all pass. A discriminator run with **fp16 KV** (instead of int8) fails identically (66.5 s TTFT,
~158 tok/s, `codes_ok=false`), which rules out KV quantization as the cause. The failure is non-monotonic in
context size and looks like an engine/model interaction at this specific configuration.

## Receipts

- Raw per-run usage: `ctxscale_{128K,512K,1M}_raw.json` · final harness lines: `harness_1M.log`
- Server logs: `ctxserve_{128K,128K_fp16,512K,1M}.log` (fp16 run = `ctxscale_results.json` last write)
- Dashboard source: `ctx_bench_dashboard.html` (copied into this repo as `docs/context-scaling-dashboard.html`)
