# Receipts — every number in this repo, with provenance

Hardware for everything below: one RTX 4080 16 GB (320 W, sm_89), 32 GB RAM.
Raw files live in `results/`; nothing here is asserted without a file.

## sdraft quality + speed gates (Muse-Glimmer-1.5-30B, GSQ-RCO IQ3_XXS)

Gate: 20 math problems (ids from a community head-to-head subset), temp 1.0, top_p 0.95,
top_k 64, graded exact-match. Script: `results/sdraft/math20_strata_sdraft.py`.

| Run | Score | Wrong items | File |
|---|---|---|---|
| memcpy-bug era (drafts auto-accepted) | 10/20 | 10 items | `results/sdraft/math20_sdraft_memcpybug_10of20.json` |
| **sdraft final (serial-parity verifier)** | **18/20** | 23, 71 | `results/sdraft/math20_sdraft_final_t1.0.json` |
| earlier draft-temp gate (T0.35) | 18/20 | 23, 71 | `results/sdraft/math20_drafttemp_t0.35.json` |
| serial (no drafting), same items | 18/20 | same two | (rerun overwrote the JSON; score + log preserved here) |

The two persistent wrong items are wrong in **every** honest configuration — a model
limit at 3.1 bpw, not a drafting artifact. Note the pre-fix run failed with 10/20 and
the memcpy-bug diagnosis (see PATCHES.md §2).

Speed (`results/probes/`, 4-prompt probe, 800 tok each):

| Config | essay | code | list | math | mean |
|---|---|---|---|---|---|
| serial greedy (temp 0) | — | — | — | — | 253.8 tok/s |
| sdraft greedy (temp 0) | — | — | — | — | 260.6 tok/s |
| serial pooled t1.0 | — | — | — | — | 40 tok/s |
| **sdraft pooled t1.0** | — | — | — | — | **161 tok/s** |

Draft-temperature decoupling sweep (essay prompt, chat temp 0.8, greedy-vs-probabilistic
verify): greedy 57.4 → probabilistic 78.5 (+37%); sweep T0.65 134.6 / T0.50 118.9 /
T0.35 141.2 (repeatable 136-139) vs greedy 129.3. Long-reasoning gate item: 5,353
tokens / 104 s to completion post-fix (previously truncated).

## Drafter-temperature + sm_89 on the same card (context)

`results/probes/probe_strata_sdraft_t08_tk50.json` — shipped-chat profile at temp 0.8
with the decoupled drafter (T0.35, n_max 15): essay 62-71, code 89-109, list 94-107,
math ~290, mean 136-139 tok/s.

## Host-side engine A/B on the same machine (Basalt fork, the family server)

Same pack (Qwen4-35B-A3B STQ 3.0bpw), same official harness (8K/16K/32K prefill +
conv/struct/prose decode, 3 passes, seed 1, warm averages). Engine upgrade v0.3.12 →
v0.3.19, full tables in `results/basalt_upgrade/`:

| Metric | v0.3.12 | v0.3.19 | Δ |
|---|---|---|---|
| pp8192 | 7411.7 | 7887.6 | +6.4% |
| pp16384 | 9233.7 | 9821.0 | +6.4% |
| pp32768 | 9208.6 | 9873.5 | +7.2% |
| chat decode | 240.2 ±9.5 | 270.3 ±15.5 | +12.5% |
| structured/JSON | 535.3 ±8.2 | 601.8 ±5.9 | +12.4% |
| prose decode | 195.3 ±5.3 | 220.8 ±10.9 | +13.1% |

Draft acceptance 59.2% → 61.5%. Included as a receipt for the "what a 16 GB card
actually does" record, not as part of this engine.

## 1M-context + vision on 16 GB (same card, same day)

Qwen4-35B-A3B STQ pack, `--max-context 1048576 --kv-resident 20480 --vision dynamic`:
loads in ~40 s, 4.3 GiB RAM free, 15.3 GiB VRAM; needle-in-haystack 3/3 FOUND at
27,066 / 54,123 / 107,079 prompt tokens; probe mean 294.5 tok/s (probe4, table in
`results/probes/probe_stq_1m.json`).

## What is NOT included and why

- Family-server ops (watchdog, launchers, tailnet config): ops hygiene, nothing novel.
- X/Twitter tooling: unrelated to this engine, kept private.
- The distilled selector checkpoint: falsified at the gate (see DISTILLATION.md);
  the pipeline to rebuild it ships instead.
