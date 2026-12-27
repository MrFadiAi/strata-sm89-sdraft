"""A2-v4: selector-only distillation with the SERVING drafter's weights.

Differences from train_v3 (all forced by the 2026-12-20 root cause, see log.md):
  - model weights come from the SERVING GGUF (dequantized), not incoai HF
    safetensors — those are a different network (fc cos 0.0);
  - fc/hidden_norm are bypassed: features_proj.bin is now projected with the
    GGUF fc (postprocess.py);
  - positions are ABSOLUTE (matching serving's RoPE), not arange;
  - per-round unpadded forwards (B=1 inside the step, loss accumulated) — no
    zero-pad rows polluting attention;
  - token_embd stays on CPU (indexed rows transferred per batch);
  - val split is tiny-dataset-safe.

Objective (unchanged): teacher-forced soft CE — the selector learns to rank the
target's captured distribution p (GLIMMER_DFLASH_PDIST_DUMP) over the drafter's
top-16 candidates, temperature T_DRAFT. Eval: E[min(q,p)] acceptance proxy +
mean captured mass.

Run:
  python C:/AI/_work/dflash2_train/train_v4.py --eval-only
  python C:/AI/_work/dflash2_train/train_v4.py --train 4000
"""
import argparse
import json
import random
import sys

import numpy as np
import torch

sys.path.insert(0, r"C:\AI\_work\dflash2_train")
from train_a2 import load_data, BASE, CTX, BLOCK  # noqa: E402  (memmap reader only)
from train_v3 import Aligned, selector_scores  # noqa: E402
from gguf_replay import load_model_gguf  # noqa: E402

T_DRAFT = 0.35
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_model_bypass():
    """GGUF weights + Identity fc/hidden_norm: features_proj.bin already holds
    hidden_norm(fc(x)) projected with the GGUF fc (postprocess.py)."""
    model = load_model_gguf()
    model.fc = torch.nn.Identity()
    model.hidden_norm = torch.nn.Identity()
    return model


def load_head():
    head = torch.load(rf"{BASE}\output_head.pt", weights_only=True).to(DEV).float()
    embd = torch.load(rf"{BASE}\token_embd.pt", weights_only=True)  # stays on CPU
    return head, embd


@torch.no_grad()
def eval_rounds(model, head_fn, embd, feats, toks, ali, round_ids, T=T_DRAFT):
    acc_sum = mass_sum = 0.0
    n = 0
    mask_id = 201818
    for ri in round_ids:
        rows, head_row = ali.window(ri)
        dr, _b = ali.rounds[ri]
        pos0 = int(ali.poss[head_row])
        tgt_hidden = feats[rows].unsqueeze(0).to(DEV)             # [1, L, 6656]
        ctx_pos = torch.from_numpy(ali.poss[rows].astype(np.int64)).unsqueeze(0).to(DEV)
        blk_pos = torch.arange(pos0, pos0 + BLOCK, device=DEV).unsqueeze(0)
        pos_ids = torch.cat([ctx_pos, blk_pos], dim=1)
        anchor = toks[head_row]
        noise_ids = torch.cat([anchor.view(1, 1),
                               torch.full((1, BLOCK - 1), mask_id, dtype=torch.long)], dim=1)
        noise = embd[noise_ids].to(DEV)
        hidden = model.forward(position_ids=pos_ids, noise_embedding=noise,
                               target_hidden=tgt_hidden)[:, -BLOCK:]
        logits = model.compute_logits(hidden, head_fn)
        unary, candidates = torch.topk(logits[:, 1:], 16, dim=-1, sorted=False)
        finals = [int(anchor)] + [int(ali.recs[j]["final"]) for j in dr]
        prev_t = torch.tensor([finals + [0] * (BLOCK - len(finals))], device=DEV)
        hidden_b = hidden[:, 1:]
        scores = selector_scores(model, hidden_b, candidates, unary, prev_t)
        q = torch.softmax(scores / T, dim=-1)
        for k in range(min(len(dr), BLOCK - 1)):
            ids_p = ali.recs[dr[k]]["ids"]
            p_p = ali.recs[dr[k]]["p"]
            pmap = dict(zip(ids_p.tolist(), p_p.tolist()))
            cand = candidates[0, k].tolist()
            pc = np.array([pmap.get(c, 0.0) for c in cand])
            qc = q[0, k].cpu().numpy()
            mass_sum += float(pc.sum())
            acc_sum += float(np.sum(qc * np.minimum(1.0, pc / np.maximum(qc, 1e-9))))
            n += 1
    return {"expected_acceptance_proxy": round(acc_sum / max(n, 1), 4),
            "mean_captured_mass": round(mass_sum / max(n, 1), 4),
            "n_positions": n}


def forward_scores(model, head_fn, embd, feats, toks, ali, ri):
    """One round: returns (scores [1,15,16], candidates, present, p_lists)."""
    rows, head_row = ali.window(ri)
    dr, _b = ali.rounds[ri]
    pos0 = int(ali.poss[head_row])
    tgt_hidden = feats[rows].unsqueeze(0).to(DEV)
    ctx_pos = torch.from_numpy(ali.poss[rows].astype(np.int64)).unsqueeze(0).to(DEV)
    blk_pos = torch.arange(pos0, pos0 + BLOCK, device=DEV).unsqueeze(0)
    pos_ids = torch.cat([ctx_pos, blk_pos], dim=1)
    anchor = toks[head_row]
    mask_id = 201818
    noise_ids = torch.cat([anchor.view(1, 1),
                           torch.full((1, BLOCK - 1), mask_id, dtype=torch.long)], dim=1)
    noise = embd[noise_ids].to(DEV)
    hidden = model.forward(position_ids=pos_ids, noise_embedding=noise,
                           target_hidden=tgt_hidden)[:, -BLOCK:]
    logits = model.compute_logits(hidden, head_fn)
    unary, candidates = torch.topk(logits[:, 1:], 16, dim=-1, sorted=False)
    finals = [int(anchor)] + [int(ali.recs[j]["final"]) for j in dr]
    prev_t = torch.tensor([finals + [0] * (BLOCK - len(finals))], device=DEV)
    scores = selector_scores(model, hidden[:, 1:], candidates, unary, prev_t)
    p_lists = [(ali.recs[j]["ids"], ali.recs[j]["p"]) for j in dr]
    return scores, candidates, p_lists


def train(steps=4000, bs=4, lr=1e-4, log_every=100, ckpt_every=500,
          resume_path=None, start_step=0):
    model = load_model_bypass()
    for p in model.candidate_selector.parameters():
        p.requires_grad_(True)
    head, embd = load_head()
    feats, toks, poss = load_data()
    ali = Aligned()

    n_total = len(ali.valid)
    n_val = min(max(n_total // 20, 32), 1000)
    val_ids = ali.valid[-n_val:]
    train_ids = ali.valid[:-n_val]
    print(f"valid rounds: {n_total} | train {len(train_ids)} val {len(val_ids)}", flush=True)
    head_fn = lambda h: h.float() @ head.t()

    model.eval()
    if resume_path:
        sd = torch.load(resume_path, weights_only=True)
        model.candidate_selector.load_state_dict(sd)
        print(f"RESUMED selector from {resume_path} at step {start_step}", flush=True)
    else:
        print("BASELINE:", json.dumps(eval_rounds(model, head_fn, embd, feats, toks, ali, val_ids)),
              flush=True)

    sel_params = [p for p in model.candidate_selector.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(sel_params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 150) * (0.5 ** (s / steps * 2)))
    for _ in range(start_step):
        sched.step()
    rng = random.Random(20261220)

    for step in range(steps):
        losses, wsum = [], 0.0
        for _ in range(bs):
            ri = rng.choice(train_ids)
            scores, candidates, p_lists = forward_scores(model, head_fn, embd, feats, toks, ali, ri)
            logq = torch.log_softmax(scores / T_DRAFT, dim=-1)
            for k, (ids_p, p_p) in enumerate(p_lists):
                pmap = {int(t): float(v) for t, v in zip(ids_p, p_p)}
                pc = torch.tensor([pmap.get(int(c), 0.0) for c in candidates[0, k]],
                                  device=DEV, dtype=torch.float32)
                s = pc.sum()
                if s <= 1e-6:
                    continue
                pc_n = pc / s
                losses.append(-(pc_n * logq[0, k]).sum() * float(s))
                wsum += float(s)
        if not losses or wsum <= 0:
            sched.step()
            continue
        loss = torch.stack(losses).sum() / wsum
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % log_every == 0:
            print(f"step {step+1}/{steps} loss {loss.item():.4f}", flush=True)
        if (step + 1) % ckpt_every == 0 or step + 1 == steps:
            torch.save(model.candidate_selector.state_dict(),
                       rf"{BASE}\selector_v4_step{step+1}.pt")
            model.eval()
            print("EVAL:", json.dumps(eval_rounds(model, head_fn, embd, feats, toks, ali, val_ids)),
                  flush=True)
            model.train()
    print("DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--train", type=int, default=0)
    ap.add_argument("--resume", default=None, help="selector .pt to resume from")
    ap.add_argument("--start-step", type=int, default=0, help="step offset for the LR schedule")
    args = ap.parse_args()
    if args.train:
        train(steps=args.train, resume_path=args.resume, start_step=args.start_step)
        return
    model = load_model_bypass()
    for p in model.candidate_selector.parameters():
        p.requires_grad_(True)
    head, embd = load_head()
    feats, toks, poss = load_data()
    ali = Aligned()
    n_total = len(ali.valid)
    n_val = min(max(n_total // 20, 32), 1000)
    val_ids = ali.valid[-n_val:]
    if args.eval_only:
        print(json.dumps(eval_rounds(model, lambda h: h.float() @ head.t(),
                                     embd, feats, toks, ali, val_ids), indent=1))
    elif args.train:
        train(steps=args.train)


if __name__ == "__main__":
    main()
