# What this tree changes vs base bf17265

Base: `alesha-pro/Strata`, branch `muse-glimmer15-sm86`, commit `bf17265`
("Add native GSQ-RCO GGUF inference with DFlash-2 to Glimmer 1.5").
Diff: 9 files, +2358 / −1844 lines. Everything below is also in the code as comments.

## 1. Sampled speculative drafting ("sdraft") — `runner/glimmer_runner.cu`

Upstream drafts only for greedy verification (argmax-match). This tree implements
full **rejection-sampling verification** for *sampled* requests:

- After each verify window, the host reads the target's true sampled distribution `p`
  and the drafter's candidate pool `q`, then walks positions:
  accept draft token `d` with probability `min(1, p(d)/q(d))`; on reject, emit one
  token from the residual `(p − q)+`.
- **Serial-parity verifier**: the host verifier replicates the serial sampler's exact
  semantics — top_k filter (guarded), min_p cutoff, descending sort, top-p boundary =
  first CDF entry ≥ `total*top_p` **included with full mass**, normalizer
  `Z = cdf[boundary]` (not the cut mass). No host-side logit softcap: the window head
  emits raw logits and the serial sampler consumes the same raw logits.
- **Residual restricted to serial support** `[0..bidx]`: drafter candidates outside the
  serial support get no add-back mass (they would emit tokens serial sampling can
  never produce).
- **Temp-0 greedy path**: if temperature ≤ 0, accept the draft iff it is the argmax,
  else emit the argmax. (The old path hit `exp((x−peak)/0) = inf` and stopped after
  one round.)
- **Empty-residual fallback**: when `(p − q)+` is empty (only reachable via float
  rounding — P(reject)=0 in exact arithmetic), re-accept the draft instead of
  exiting without `commit_sampled`+`publish`. The old `stop+break` leaked the
  target's pending KV rows and surfaced as a mid-request 503 "commit state mismatch".

## 2. Walk-time mirror — `glimmer/draft/*`, `selector/selector_sm86.cu`

The live candidate buffer (`buf->candidates`) is clobbered between draft time and
verify time, so the host verifier read garbage. This tree adds a `WalkMirror` device
symbol (candidate pool + chain ids + `qd` + epoch/stage), written at draft time and
read at verify time — a snapshot of exactly what the walk selected.

**The bug this uncovered**: the host snapshot did
`memcpy(cands.data(), wsnap.c, sizeof(cands))` — 24 bytes (the `std::vector` object),
not the 1920 bytes of pool data. Symptom: "3 valid candidates + zeros", every draft
auto-accepted, MATH-20 10/20. The fix is `cands.size() * sizeof(d::Candidate)`.
The pool itself was never corrupted — three instrumentation layers proved it:

- `WATCH` checkpoints: 6x64-byte in-graph device-symbol snapshots taken at draft
  exit, verify entry, post-verify, post-graph (capture-safe — no sync during graph
  capture; `cudaMemcpyFromSymbolAsync` must live in the same TU as the `__device__`
  symbol).
- `GLIMMER_HEADDUMP`: head-exit pool dump (`d::head_cands_snapshot`) + epoch/stage
  stderr lines, showing the head writes 240/240 valid candidates every round.
- `GLIMMER_SDUMP*` meta dumps: walk-time pools/chain vs qd rows (the analyzers in
  the wild call this the "3 valid + zeros ghost").

## 3. Drafter-temperature decoupling — `GLIMMER_DRAFT_TEMP`

Upstream drafts at the request's temperature. Under probabilistic verify that is
self-defeating: a flat proposal drafts flat tokens that a peaked target keeps
rejecting. `GLIMMER_DRAFT_TEMP` decouples the two. Exactness is preserved by the
theorem (rejection sampling is exact for ANY proposal `q`). Measured on the essay
probe at chat temp 0.8: 57.4 → 78.5 tok/s (+37%); sweep T0.65 134.6 / T0.50 118.9 /
**T0.35 141.2** (136-139 repeatable) vs greedy 129.3. Quality gate held 18/20 at
T0.35 with the same wrong items as every baseline.

## 4. Serving-layer strictness fixes — `glimmer_protocol.py`, `glimmer_serve.py`

Two pre-existing framing checks rejected malformed native framing that the IQ3_XXS
quant emits at temp>0 on long prompts (short prompts rarely). Fixed so the drafted
path survives real chat traffic.

## 5. sm_89 build target — `CMakeLists.txt`, `tests/test_block_de.cu`

`GLIMMER_GGUF=ON`, `CMAKE_CUDA_ARCHITECTURES=89` build (`build89/`) for RTX
40-series. BF16 MMA reduction-order differences vs the upstream sm_86 validation
are noted in the gate history; the quality gate is the arbiter, and it holds.

## Diagnostic env surface (all off by default)

`GLIMMER_SDUMP`, `GLIMMER_SDUMP2`, `GLIMMER_SDUMP3`, `GLIMMER_SDUMP6`,
`GLIMMER_HEADDUMP`, `GLIMMER_NO_JOUT`, `GLIMMER_NO_SAMPLED_DRAFT`,
`GLIMMER_DRAFT_TEMP`, `LLAMA_DFLASH_DEV`. `scripts/serve_glimmer.sh` groups them
into `serial | sdraft | gate | serial-dump | sdraft-dump` modes.
