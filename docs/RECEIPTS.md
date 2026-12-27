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

Speed (4-prompt probe, 800 tok each):

| Config | mean |
|---|---|
| serial greedy (temp 0) | 253.8 tok/s |
| sdraft greedy (temp 0) | 260.6 tok/s |
| serial pooled t1.0 | 40 tok/s |
| **sdraft pooled t1.0** | **161 tok/s** |

Long-reasoning gate item: 5,353 tokens / 104 s to completion post-fix (previously
truncated).

## Drafter-temperature decoupling (shipped-chat profile)

Essay probe at chat temp 0.8: greedy verify 57.4 → probabilistic 78.5 tok/s (+37%).
Sweep T0.65 134.6 / T0.50 118.9 / T0.35 141.2 (repeatable 136-139) vs greedy 129.3.
Shipped profile with the decoupled drafter (T0.35, n_max 15), temp 0.8:
essay 62-71 / code 89-109 / list 94-107 / math ~290, mean 136-139 tok/s
(`results/probes/probe_strata_sdraft_t08_tk50.json`).

## Related, on the same box (separate repo)

The Qwen4-35B-A3B serving recipe for the same card — 1M context + vision, ~294 tok/s,
engine-upgrade A/B receipts — lives in
[qwen4-35b-a3b-16gb-recipe](https://github.com/MrFadiAi/qwen4-35b-a3b-16gb-recipe).

## What is NOT included and why

- Ops hygiene (watchdogs, launchers, network config): nothing novel, kept private.
- X/Twitter tooling: unrelated to this engine, kept private.
- The distilled selector checkpoint: falsified at the gate (see DISTILLATION.md);
  the pipeline to rebuild it ships instead.
