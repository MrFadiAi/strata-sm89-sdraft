"""A2: selector-only distillation of the DFlash2 drafter onto Q3_K_S features.

Frozen: backbone (5 Qwen3 layers + fc + norms) + target output head + token_embd.
Trained: CandidateSelector (predecessor/successor codebooks + hidden projection),
teacher-forced CE over the top-16 candidate scores with the true trajectory path.

Modes:
  --eval-only          baseline metrics of the shipped selector on held-out data
  --train [steps]      train + periodic eval; checkpoints selector state

Run: python C:/AI/_work/dflash2_train/train_a2.py --eval-only
"""
import argparse
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

BASE = r"C:\AI\_work\dflash2_train"
HF = r"C:\AI\_downloads\dflash2_hf"
CTX = 512          # training context length (window is 2048; subset is fine for A2)
BLOCK = 16         # anchor + 15 draft positions
MASK_ID = 201818
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    from dflash.model import DFlash2DraftModel
    model = DFlash2DraftModel.from_pretrained(HF, torch_dtype=torch.bfloat16)
    model.eval().to(DEV)
    # features_proj.pt already contains hidden_norm(fc(x)) — bypass the internal
    # projection so forward(target_hidden=proj) is exact for the frozen backbone.
    model.fc = torch.nn.Identity()
    model.hidden_norm = torch.nn.Identity()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_data():
    import numpy as np
    meta = json.load(open(rf"{BASE}\meta.json"))
    n = meta["n_total"]
    # NOTE: open_memmap(mode='r') returns the file's CREATED shape (the NMAX cap),
    # not the written length — always slice to the valid prefix.
    f16 = np.lib.format.open_memmap(rf"{BASE}\features_proj.bin", mode="r")[0:n]
    feats = torch.from_numpy(np.ascontiguousarray(f16)).view(torch.bfloat16)
    toks = torch.from_numpy(np.lib.format.open_memmap(
        rf"{BASE}\tokens.bin", mode="r")[0:n].copy()).long()
    poss = torch.from_numpy(np.lib.format.open_memmap(
        rf"{BASE}\positions.bin", mode="r")[0:n].copy()).long()
    return feats, toks, poss


def valid_ranges(N, poss, n_val_frac=0.05):
    """Returns (train_end, N). Runs are split by pos resets; the held-out slice
    is the tail of the last run (or of the whole stream when positions unknown)."""
    n_val = max(int(N * n_val_frac), BLOCK + CTX + 16)
    return N - n_val, N


@torch.no_grad()
def selector_scores(model, block_hidden, candidates, unary, anchors, prev_true):
    """Replicates CandidateSelector.select scoring with TRUE predecessors
    (teacher forcing). Returns [B, block, topk] scores."""
    sel = model.candidate_selector
    hproj = sel.hidden_projection(block_hidden)                    # [B, block, rank]
    B, P, K = candidates.shape
    scores = torch.empty(B, P, K, device=block_hidden.device, dtype=torch.float32)
    pred = anchors.clone()                                          # [B]
    for p in range(P):
        pc = sel.predecessor_codebook(pred)                         # [B, rank]
        sc = sel.successor_codebook(candidates[:, p])               # [B, K, rank]
        pair = torch.einsum("br,bkr->bk", pc * hproj[:, p], sc)
        scores[:, p] = unary[:, p].float() + pair.float()
        pred = prev_true[:, p]                                      # teacher forcing
    return scores


def build_batch(feats, toks, starts, ctx=CTX):
    B = len(starts)
    # context features end at s-1 (block anchor is tokens[s-1]); block tokens s..s+15
    ctx_idx = torch.stack([torch.arange(s - ctx, s) for s in starts])
    tgt_hidden = feats[ctx_idx.reshape(-1)].reshape(B, ctx, -1).to(DEV)
    anchor = toks[[s - 1 for s in starts]].to(DEV)
    true_blk = torch.stack([toks[s:s + BLOCK - 1] for s in starts]).to(DEV)   # 15 draft targets
    pos0 = torch.tensor([s - 1 for s in starts], device=DEV)                  # anchor position
    return tgt_hidden, anchor, true_blk, pos0


@torch.no_grad()
def eval_metrics(model, head, embd, feats, toks, ranges, n_batches=8, bs=8, seed=999):
    import random
    rng = random.Random(seed)
    t0, t1 = ranges
    cover = torch.zeros(BLOCK - 1)
    path_ok = torch.zeros(BLOCK - 1)
    n_seen = torch.zeros(BLOCK - 1)
    for _ in range(n_batches):
        starts = [rng.randint(t0 + CTX, t1 - BLOCK) for _ in range(bs)]
        tgt_hidden, anchor, true_blk, pos0 = build_batch(feats, toks, starts)
        B = len(starts)
        pos_ids = torch.arange(CTX + BLOCK, device=DEV).unsqueeze(0).expand(B, -1)
        noise_ids = torch.cat([anchor[:, None], torch.full((B, BLOCK - 1), MASK_ID, device=DEV)], dim=1)
        noise = embd[noise_ids]                                       # [B, 16, 6656] bf16
        hidden = model.forward(position_ids=pos_ids, noise_embedding=noise,
                               target_hidden=tgt_hidden)              # [B, 16, 6656]
        logits = model.compute_logits(hidden, head)                   # [B, 16, V]  (row 0 = anchor)
        unary, candidates = torch.topk(logits[:, 1:], 16, dim=-1, sorted=False)
        # score with TRUE predecessors (teacher forcing)
        prev_true = torch.cat([anchor[:, None], true_blk[:, :-1]], dim=1)        # [B, 15]
        scores = selector_scores(model, hidden[:, 1:], candidates, unary, anchor, prev_true)
        true_idx = (candidates == true_blk[:, :, None]).int().argmax(dim=-1)     # [B, 15]
        present = (candidates == true_blk[:, :, None]).any(dim=-1)               # [B, 15]
        pick = scores.argmax(dim=-1)
        for p in range(BLOCK - 1):
            n_seen[p] += B
            cover[p] += present[:, p].sum()
            path_ok[p] += ((pick[:, p] == true_idx[:, p]) & present[:, p]).sum()
    cov = (cover / n_seen).tolist()
    acc = (path_ok / n_seen).tolist()
    # expected accepted draft length = sum over k of P(first k path tokens correct)
    prod, exp_acc = 1.0, 0.0
    for a in acc:
        prod *= a
        exp_acc += prod
    return {"coverage_per_pos": [round(x, 4) for x in cov],
            "path_acc_per_pos": [round(x, 4) for x in acc],
            "mean_coverage": round(sum(cov) / len(cov), 4),
            "mean_path_acc": round(sum(acc) / len(acc), 4),
            "expected_accepted_len": round(exp_acc, 3)}


def train(steps=6000, bs=8, lr=2e-4, log_every=100, ckpt_every=500):
    model = load_model()
    head = torch.load(rf"{BASE}\output_head.pt", weights_only=True).to(DEV)   # [V, 6656] bf16
    embd = torch.load(rf"{BASE}\token_embd.pt", weights_only=True).to(DEV)
    feats, toks, poss = load_data()
    N = feats.shape[0]
    ranges = valid_ranges(N, poss)
    print(f"data: {N} positions | train [{0},{ranges[0]}) val [{ranges[0]},{ranges[1]})", flush=True)

    head_fn = lambda h: h @ head.t()
    sel_params = [p for p in model.candidate_selector.parameters() if p.requires_grad]
    for p in sel_params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(sel_params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 200) * (0.5 ** (s / steps * 2)))

    import random
    rng = random.Random(20261220)
    print("BASELINE:", json.dumps(eval_metrics(model, head_fn, embd, feats, toks, ranges)), flush=True)

    model.train()
    for step in range(steps):
        starts = [rng.randint(CTX, ranges[0] - BLOCK) for _ in range(bs)]
        tgt_hidden, anchor, true_blk, _ = build_batch(feats, toks, starts)
        B = len(starts)
        pos_ids = torch.arange(CTX + BLOCK, device=DEV).unsqueeze(0).expand(B, -1)
        noise_ids = torch.cat([anchor[:, None], torch.full((B, BLOCK - 1), MASK_ID, device=DEV)], dim=1)
        noise = embd[noise_ids]
        hidden = model.forward(position_ids=pos_ids, noise_embedding=noise, target_hidden=tgt_hidden)
        logits = model.compute_logits(hidden, head_fn)
        unary, candidates = torch.topk(logits[:, 1:], 16, dim=-1, sorted=False)
        prev_true = torch.cat([anchor[:, None], true_blk[:, :-1]], dim=1)
        scores = selector_scores(model, hidden[:, 1:], candidates, unary, anchor, prev_true)
        present = (candidates == true_blk[:, :, None]).any(dim=-1)
        true_idx = torch.where(present, (candidates == true_blk[:, :, None]).int().argmax(dim=-1),
                               torch.zeros_like(present, dtype=torch.long))
        loss = F.cross_entropy(scores.reshape(-1, 16), true_idx.reshape(-1),
                               reduction="none")
        mask = present.reshape(-1).float()
        loss = (loss * mask).sum() / mask.sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % log_every == 0:
            with torch.no_grad():
                cov = present.float().mean().item()
            print(f"step {step+1}/{steps} loss {loss.item():.4f} batch-coverage {cov:.3f}", flush=True)
        if (step + 1) % ckpt_every == 0 or step + 1 == steps:
            torch.save(model.candidate_selector.state_dict(),
                       rf"{BASE}\selector_a2_step{step+1}.pt")
            print("checkpoint saved", flush=True)
    model.eval()
    print("FINAL:", json.dumps(eval_metrics(model, head_fn, embd, feats, toks, ranges)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--train", type=int, default=0)
    args = ap.parse_args()
    if args.eval_only:
        model = load_model()
        head = torch.load(rf"{BASE}\output_head.pt", weights_only=True).to(DEV)
        embd = torch.load(rf"{BASE}\token_embd.pt", weights_only=True).to(DEV)
        feats, toks, poss = load_data()
        ranges = valid_ranges(feats.shape[0], poss)
        print(json.dumps(eval_metrics(model, lambda h: h @ head.t(), embd, feats, toks, ranges), indent=1))
    elif args.train:
        train(steps=args.train)


if __name__ == "__main__":
    main()
