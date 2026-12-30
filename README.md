# strata-sm89-sdraft

**Exact sampled speculative drafting for Muse-Glimmer-1.5-30B on RTX 40-class (sm_89) GPUs —
plus the tooling and receipts behind it.**

This is a modified tree of the [Strata engine](https://github.com/alesha-pro/Strata)
(MIT, base commit `bf17265`, branch `muse-glimmer15-sm86`) that adds **"sdraft"**:
speculative drafting whose accept/reject step reproduces *sampled* decoding exactly —
not just greedy. Verified gates show the drafted path produces the same answers as
serial sampling (18/20 = 18/20 on a math gate) while running up to **4x faster** at
chat temperatures.

> Mirrors: GitHub (this repo) · [Hugging Face](https://huggingface.co/MrFadiAi/strata-sm89-sdraft) ·
> sibling repo for the Swift/Qwen serving recipe:
> [GitHub](https://github.com/MrFadiAi/qwen4-35b-a3b-16gb-recipe) ·
> [Hugging Face](https://huggingface.co/MrFadiAi/qwen4-35b-a3b-16gb-recipe)

## Headline results (RTX 4080 16GB, Muse-Glimmer-1.5-30B GSQ-RCO IQ3_XXS + DFlash Q4_K drafter)

| Metric | Serial (no drafting) | **sdraft (this repo)** |
|---|---|---|
| MATH-20 quality gate, temp 1.0 | 18/20 | **18/20 — identical, same wrong items** |
| Long-reasoning item completion | truncated/crashed | **runs to completion (5353 tok)** |
| Pooled decode speed, temp 1.0 | 40 tok/s | **161 tok/s (4x)** |
| Greedy decode speed | 253.8 tok/s | 260.6 tok/s (never slower) |
| Prose speed at temp 0.8 (draft-temp decoupling) | 57.4 tok/s | **78.5 tok/s (+37%)** |

Exactness proof sketch: with target distribution `p` and drafter distribution `q`,
accept the draft with `min(1, p/q)` and add the residual `(p − q)+` to the proposal —
the standard speculative-sampling construction (Leviathan et al. 2023). The work here
is making a fused CUDA-graph engine actually honor it end to end: raw-logit parity,
top-k/min_p/top-p boundary semantics identical to the serial sampler, residuals
restricted to the serial support, a correct temp-0 path, and a walk-time mirror so the
verify step reads the *draft-time* candidate pool. See [PATCHES.md](PATCHES.md).

## New: Muse on native Windows via Tundra — 85 tok/s, no WSL

The released Tundra Windows binaries are broken on RTX 40-series (sm_86 cubins on an sm_89 card →
garbage decode, all-zero tokens with the drafter). Building Tundra **natively for sm_89**
(v0.2.0-dev `main` + Realmagnum's Ada PRs #5–#8) fixes it completely: Muse-Glimmer IQ3_XXS + DFlash
serves **coherent, needle-exact output at 78.6–85.1 tok/s** on an RTX 4080 — native Windows, 262K
context, vision on, nearly 2× the WSL fork. Full recipe, receipts, and the build-time traps
(`-DTUNDRA_MODULAR=OFF`, the explicit `strata-glimmer` target) in
[docs/TUNDRA-WINDOWS.md](docs/TUNDRA-WINDOWS.md). Upstream contributions:
[issue #15](https://github.com/alesha-pro/Tundra/issues/15) (bug report + resolution),
[PR #19](https://github.com/alesha-pro/Tundra/pull/19) (`GLIMMER_DISABLE_SOLO_GRAPHS` recovery hatch).

## Context scaling measured: 128K / 512K / 1M on 16 GB

The same native build was pushed through a full context-scaling bench — TTFT, decode throughput, VRAM/RAM
peaks, and needle recall at 10%/90% depth. Highlights: **512K is the biggest no-compromise setting**
(623 s to read 500K tokens, 84 tok/s decode at full context, perfect recall, entirely on-card);
**1M works via KV spill to RAM** (11 h 13 m to read 1,000,784 tokens, recall still exact, 22.3/32 GB RAM);
and decode at a *full* 128K context runs **164 tok/s — above the short-prompt baseline**, because the
drafter likes structured context. One quirk found: non-monotonic recall failure at exactly 128K,
reproduced with fp16 KV → not a KV-quantization artifact (upstream report pending). Numbers, method and
receipts in [docs/CONTEXT-SCALING.md](docs/CONTEXT-SCALING.md); charts in
[docs/context-scaling-dashboard.html](docs/context-scaling-dashboard.html).

**Head-to-head with Swift** (Qwen4-35B-A3B on the same card — speed, quality, memory, every Muse engine
we measured, in one page): [docs/swift-vs-muse.html](docs/swift-vs-muse.html).

## Thinkingless: −36% thinking tokens, same quality — merged into our own GGUF (2026-12-30)

The community's [Muse-Glimmer-1.5-30B-Thinkingless](https://huggingface.co/Ash-Eriga/Muse-Glimmer-1.5-30B-Thinkingless)
(zero-training rank-1 edit, 11 attention sites, Apache 2.0) claims ~35% fewer reasoning tokens at
high/xhigh effort with equal accuracy. Our Tundra build has no `--lora` and the merged BF16
checkpoint is 55.5 GB — so `scripts/patch_gguf.py` merges the adapter **directly into our
GSQ-RCO IQ3_XXS GGUF** (11 tensors dequantized → delta added → requantized Q8_0, everything else
byte-identical; per-site delta magnitudes match upstream's `merge_fidelity.json` to 3 decimals).
Measured against an upcast-only control build on 4 bake-off tasks: **−35.8% thinking tokens,
−25% wall time, decode speed unchanged, and all 4 artifacts pass headless verification with zero
errors.** Muse's production config now boots this file by default (rollback = one line, the
original GGUF is untouched). Numbers, method, caveats and receipts in
[docs/THINKINGLESS.md](docs/THINKINGLESS.md).

## The debugging story (why this repo might save you a week)

The engine originally scored 10/20 with a mysterious "3 valid + zeros" candidate pool
that looked like GPU memory corruption. It was not. The host-side snapshot did:

```c
memcpy(cands.data(), wsnap.c, sizeof(cands));   // sizeof(std::vector) = 24 bytes!
```

`sizeof` of a C++ container object is 24 bytes (three pointers), not the 1920 bytes
of pool data behind it. The GPU was right the whole time; the host read almost none of
it, every draft got silently auto-accepted, and quality collapsed. In-engine
capture-safe checkpoint kernels (see the `WATCH` machinery) isolated the fault to this
one line. Full story + instrumentation in [PATCHES.md](PATCHES.md).

## Repository map

```
engine/          full modified glimmer15 tree (C++/CUDA + serve scripts), vs base bf17265
tools/           gguf_replay.py + the drafter distillation pipeline (dump -> project -> train)
scripts/         build_glimmer.sh, serve_glimmer.sh (serial | sdraft | gate | *-dump modes)
results/         raw gate/benchmark receipts (JSON + official bench tables)
docs/            DISTILLATION.md, IMATRIX_GAP.md, RECEIPTS.md
```

## Quickstart (WSL2, user-level CUDA)

Prereqs: an x86_64 box with an RTX 40-series GPU, WSL2 Ubuntu, user-level CUDA 13
(`~/cuda13`), OpenSSL 3.4.1 (`~/openssl-local`), a Python venv with the engine's pinned
deps. Models are public and not included here — one package holds everything
(refusal vector, all GSQ-RCO GGUF quants + DFlash drafter + mmproj, packed-int4
weight packs; ~30 GiB):

```bash
MODEL="$HOME/models/glimmer"
hf download alesha-pro/Muse-Glimmer-1.5-30B-Uncensored-Strata --local-dir "$MODEL"
```

`scripts/serve_glimmer.sh` hardcodes the pack path (`~/models/strata_pack`) and the
two GGUF paths (`~/models/gsq-rco-gguf/`) — symlink to match, or edit those lines:

```bash
mkdir -p ~/models/gsq-rco-gguf
ln -sfn "$MODEL" ~/models/strata_pack
ln -sfn "$MODEL/gsq-rco-gguf" ~/models/gsq-rco-gguf
```

Alternative source for the GGUF quants + drafter only:
[ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)
(same files, quant-only repo).

```bash
bash scripts/build_glimmer.sh          # cmake+ninja, GLIMMER_GGUF=ON, sm_89
bash scripts/serve_glimmer.sh gate     # exact sampled drafting, gate-clean config
# or: serial | sdraft | serial-dump | sdraft-dump
```

Then hit the OpenAI-compatible endpoint on port 8090 (`model: muse-glimmer`).
Environment knobs: `GLIMMER_DRAFT_TEMP` (decouple drafter temperature from the
request; 0.35 recommended), `GLIMMER_NO_SAMPLED_DRAFT=1` (serial mode),
`GLIMMER_SDUMP*`/`GLIMMER_HEADDUMP` (diagnostics), plus the `WATCH` checkpoints
compiled in (see PATCHES.md).

## Honest limitations

- Speed gain at greedy/temp-0 is small (+2.7%) — argmax-match is the worst case for
  a drafter; the big win is at sampled temperatures.
- The distillation attempt (tools/) **did not beat the stock drafter** at the real
  gate — it ships as tooling + a negative result, not a win. See docs/DISTILLATION.md.
- Single-request engine (continuous batching exists upstream; untested here).

## Attribution

- Strata engine: **alesha-pro** (MIT) — the fused-pass design and GSQ-RCO GGUF path.
- Muse-Glimmer-1.5-30B: Meta (Apache 2.0). Qwen4 backbone lineage per model card.
- DFlash2 drafter lineage: z-lab / incoai (MIT tooling, Apache 2.0 weights); the
  drafter GGUF used here ships in alesha-pro's GSQ-RCO pack.
- Speculative sampling math: Leviathan et al. 2023, Chen et al. 2023.
- Everything in `engine/` beyond base `bf17265`, all of `tools/`, `scripts/`,
  `docs/`, `results/`: this project (MIT).

## License

MIT — see [LICENSE](LICENSE).
