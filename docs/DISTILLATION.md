# Drafter distillation: the pipeline, the insight, and the honest negative result

Goal: train a better drafter for Muse-Glimmer-1.5-30B on our own quant, using the
target's *actual serving distribution* — not the HF checkpoint's (the served GGUF and
the HF safetensors are different networks; see `tools/gguf_replay.py`).

## Pipeline (all in tools/)

1. **Feature dumps.** `GLIMMER_DFLASH_DUMP` (engine patch, host-copy inject path):
   per-position `(seq, pos, token, 5-layer features fp32)`.
   `GLIMMER_PDIST_DUMP`: per verify position `(n_topk, draft_tok, sampled_tok,
   final_tok, accepted, q_x, p_x, top-64 target candidate ids/probs)` — the target's
   true sampling distribution `p` and the drafter's `q`, straight from the
   accept/reject loop.
2. **Corpus.** 3,756 prompts (2,845 UltraChat + 800 GSM8K + 60 code + 51 essay),
   streaming postprocess into bf16 memmaps (~13.3 KB/position, 4M-position cap).
3. **Weight replay.** `gguf_replay.py` dequantizes the *serving* GGUF into the
   floating-point training model (81 tensors, strict shape checks; `fc`/`hidden_norm`
   kept intact; raw 33,280-wide features) so training weights == serving weights.
4. **Trainer.** `train_a2.py`/`train_v2..v4.py`: selector-only distillation
   (freeze backbone + head, teacher-forced training over top-16 candidates).

## The key insight

Under probabilistic verify, the right objective is **distribution matching (q → p)**,
not sampled-token cross-entropy: the draft token is accepted via `min(1, p/q)`, so the
argmax-rank of the sampled token is irrelevant. Our first eval measured argmax-rank,
read 0.00, and looked like a model bug — it was a metric bug. The revised objective:
soft-label CE over the top-16 candidate distribution plus an `E[min(1,p/q)]` eval from
the pdump.

## Results (honest)

- A2 selector-only distillation reached **+0.053 proxy acceptance** (train_v4,
  GGUF-replayed weights, raw features).
- The real gate **falsified the swap**: serving the distilled selector did not beat
  the stock pack drafter end to end. The baseline drafter stays in production.
- What survived: the dump/dump tooling, the replay technique, the distribution-
  matching objective, and a clean measurement harness — all in `tools/` for the next
  person to push further (full-model LoRA distillation, longer training, better
  corpus mix).

If you pick this up: the 300-quest math says doubling drafter acceptance (~0.24 →
~0.5) roughly doubles accepted-block length, which is the single biggest lever on
end-to-end speed at sampled temperatures.
