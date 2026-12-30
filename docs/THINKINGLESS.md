# Thinkingless: −36% thinking tokens, same quality — merged into our GGUF

**2026-12-30.** Muse-Glimmer-1.5-30B got a community upgrade — and instead of waiting for a
compatible build, we merged it into our own quantized GGUF ourselves and measured it.

## The upstream work

[@Ash_Eriga](https://x.com/Ash_Eriga) published
[`Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless`](https://huggingface.co/Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless)
(Apache 2.0): a **zero-training, closed-form rank-1 edit** (`W + u·vᵀ`, scale = α/r = 1.0) applied to
**11 sites** — the `o_proj` of the ten global-attention layers (3, 7, …, 39) plus the layer-51
attention `gate_proj`. Effect at `high`/`xhigh` reasoning effort: **~33–35% fewer reasoning tokens
with equal or slightly better accuracy** (GPQA-Diamond + LiveCodeBench v6, n=373, paired seeds,
McNemar-tested), truncations at the 64K cap 8 → 1. The release ships a norm-matched orthogonal
**control adapter** that shows zero effect — proper causal methodology, rare for hobby releases.

## The problem: nothing on our stack can apply it

- Tundra has **no `--lora`** — runtime adapters don't exist in this engine.
- The merged BF16 checkpoint is **55.5 GB** — useless for a 16 GB card (our Muse runs
  `GSQ-RCO IQ3_XXS`, a 3-bit imatrix mixture quant).
- The adapter targets HF tensor names; our GGUF uses `blk.N.attn_output.weight` /
  `blk.N.attn_gate.weight` (the L51 "gate_proj" is the *attention* gate, not the FFN gate).

## The merge (`scripts/patch_gguf.py`)

Pure-Python GGUF v3 reader/writer + the local `gguf-py` numpy dequantizers
(IQ1_S, IQ2_S, IQ3_XXS, IQ3_S, Q2_K, Q3_K, IQ4_XS — all seven types that appear among the targets):

1. dequantize each of the 11 target tensors → f32,
2. add `B·A` (rank-1, α/r = 1.0),
3. requantize those 11 tensors to **Q8_0** (upcast, +195 MB total),
4. rebuild the GGUF with every other tensor **byte-identical** (verified),
5. build a second file — **upcast-only, no delta** — as the causal control.

**Correctness receipt:** the per-site max|Δ| from our merge matches the author's published
`merge_fidelity.json` to three decimals (e.g. L3: 0.02608 vs 0.026001; L11: 0.03004 vs 0.030273) —
the orientation, scale, and site mapping are exactly the upstream edit. Q8_0 round-trip error
on the patched tensors: ~0.5% relative.

## Measurement: patched vs control, same engine, same tasks

Four coding-bake-off tasks (spanning the thinking-token range), Tundra sm_89 native build,
`xhigh` default effort, temp 0.4, max_tokens 49,152, identical prompts:

| Task | Think tokens (ctrl) | Think tokens (TL) | Δ | Wall time ctrl → TL | Artifact verify |
|---|---|---|---|---|---|
| hexagon | 8,025 | 4,920 | **−38.7%** | 103.7 → 81.3 s (−22%) | 0 errors, DOM all-pass |
| json | 10,006 | 6,188 | **−38.2%** | 149.4 → 104.8 s (−30%) | 0 errors, DOM all-pass |
| cloth | 16,165 | 7,406 | **−54.2%** | 202.3 → 120.1 s (−41%) | 0 errors, DOM all-pass |
| pathfinder | 11,165 | 10,611 | −5.0% | 151.7 → 151.2 s (flat) | 0 errors, DOM all-pass |
| **Total** | **45,361** | **29,125** | **−35.8%** | 607 s → 457 s (−25%) | **4/4 clean** |

- **−35.8% thinking tokens vs control** — the author claims −35%. Confirmed on our hardware.
- Decode throughput unchanged (120–146 tok/s, drafter untouched).
- All four generated artifacts pass headless-Chromium verification (0 JS errors, all DOM checks,
  animations running) — quality held while thinking dropped.
- vs the *original* production baseline (pre-upcast): −43.9% total thinking tokens; part of that
  gap is run-to-run sampling variance, which is exactly why the control run exists.

## Caveats, priced honestly

- Test coverage is small: our 4 tasks + the author's 2 benchmarks. Not months of daily use.
- Only beneficial at `high`/`xhigh` (upstream data shows hard-coding regressions at `low`/`medium`
  effort) — our Muse defaults to `xhigh`, so this is the sweet spot.
- Per-task effect varies (pathfinder barely moved; upstream saw a similar spread).
- The original unpatched GGUF is untouched on disk — rollback is one config line.

## Using it

- Production config now points at the patched file:
  `glimmer.json` → `--model Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS-Thinkingless.gguf` (port 8085,
  colliding no longer with the Swift wrapper's 8080).
- Rebuild the patched file from source GGUF + adapter: `python scripts/patch_gguf.py --gguf <src.gguf>
  --adapter <thinkingless_lora.safetensors> --out <out.gguf>` (needs `gguf-py`; set `GGUF_PY_PATH`
  if it isn't on the default path). Control file: add `--no-delta`.
- Receipts: `results/thinkingless/` (`coding_bench_ctrl.jsonl`, `coding_bench_tl.jsonl`,
  `coding_verify_tl.json`).
