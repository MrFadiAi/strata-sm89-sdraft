# Upstream gap: llama.cpp cannot build i-quants for Muse-Glimmer's gated attention

Repro summary (llama.cpp, Dec 2026): requesting any i-quant (`IQ2_*/IQ3_*/Q3_K_S`
family needs an imatrix) for Muse-Glimmer-1.5-30B fails during imatrix collection —
the collector cannot gather statistics for the architecture's **gated-attention
tensors (`attn_gate`)**, so no i-quant of this architecture can be produced upstream
until the collector learns those tensors. That is why (as of Dec 2026) nobody ships
an IQ-quant of this model.

What works instead:

- **K-quants without imatrix**: `Q3_K_S` collects fine and runs fully resident on a
  16 GB card (`-ngl 99`, 12.6 GB VRAM) — measured 46 tok/s steady-state decode.
- **Vendor GSQ-RCO packs** (ISTA-DASLab): per-tensor mixed-precision IQ3_XXS (3.0
  bpw) with a per-pack calibration — this is what our engine tree consumes.

Suggested upstream fix: teach `imatrix`'s collector to treat `attn_gate`-style
gated-attention tensors either as pass-through (exclude from stats) or as their own
collection domain, so i-quants stop being structurally impossible for this family.

Provenance: observed while porting the engine to sm_89 and attempting a local
IQ3_XXS requant; the imatrix route was abandoned in favor of the vendor pack after
confirming the collector limitation is in llama.cpp, not in our invocation.
