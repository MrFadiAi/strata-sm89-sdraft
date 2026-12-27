"""A2-v2: selector distillation with the DISTRIBUTION-MATCHING objective.

Under probabilistic verify, acceptance = E_q[min(1, p/q)] — the drafter's sampled
path is accepted in proportion to how well q matches the target's sampling
distribution p. Objective: soft-label CE  -Σ_t p_cand(t)·log q(t)  over the
drafter's 16 candidates, with p restricted to them (renormalized), where
q = softmax(selector_scores / T_draft) at the serving walk temperature.

Examples = pdump rounds: (context features, anchor, the 15 draft positions'
target distributions). Loss applied only at positions where p was recorded
(the verify broke at the first rejection; later positions have no p).

Eval: E[min(1, p/q)] per position + captured target mass, baseline vs trained.

Run:
  python train_v2.py --eval-only
  python train_v2.py --train 4000
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from train_a2 import load_model, load_data, BASE, CTX, BLOCK, MASK_ID

T_DRAFT = 0.35   # serving walk temperature (GLIMMER_DRAFT_TEMP)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


ROW_MAP = None  # trajectory position -> feature row (from align_v2)


def load_pdump_aligned():
    global ROW_MAP
    recs = align_records()
    # v2 alignment: trajectory position == pdump record index; rows from the map
    rm_path = rf"{BASE}\row_for_traj.npy"
    ROW_MAP = np.load(rm_path) if os.path.exists(rm_path) else None
    usable = min(len(recs), len(ROW_MAP) if ROW_MAP is not None else len(recs))
    recs = recs[:usable]
    rounds = []
    cur = []
    for j, r in enumerate(recs):
        if r["draft"] == -1:
            if cur:
                rounds.append((cur, j))   # cur = draft records, j = correction idx
            cur = []
        else:
            cur.append(j)
    return recs, rounds, 0


def align_records():
    from align_pdump import read_pdump
    return read_pdump()


def build_round_batch(feats, toks, poss, recs, rounds, start, round_ids, ctx=CTX,
                      row_for_traj=None):
    """Assembles a batch of rounds via the aligner's trajectory->row map.
    Round (draft_recs, corr_idx): the round's first draft record index = the
    trajectory position of draft slot 1; the anchor = that position - 1."""
    B = len(round_ids)
    anchors = []
    p_lists = []
    ctx_rows = []
    for rid in round_ids:
        draft_recs, corr = rounds[rid]
        first = draft_recs[0]
        anchor_pos = first - 1                    # trajectory position of the anchor
        if row_for_traj is not None:
            a_row = int(row_for_traj[anchor_pos])
            lo = max(0, anchor_pos - ctx + 1)
            rows = np.array([row_for_traj[p] for p in range(lo, anchor_pos + 1)])
            rows = rows[rows >= 0]
        else:
            a_row = anchor_pos
            rows = np.arange(max(0, anchor_pos - ctx + 1), anchor_pos + 1)
        ctx_rows.append(rows)
        anchors.append(int(toks[a_row]) if a_row >= 0 else 0)
        p_lists.append([(recs[j]["ids"], recs[j]["p"]) for j in draft_recs])
    maxlen = max(len(r) for r in ctx_rows) if ctx_rows else 1
    ctx_idx = np.full((B, maxlen), -1, dtype=np.int64)
    for i, r in enumerate(ctx_rows):
        ctx_idx[i, maxlen - len(r):] = r
    tgt_hidden = torch.zeros(B, maxlen, 6656, dtype=torch.bfloat16)
    valid = torch.tensor(ctx_idx >= 0)
    ctx_idx_c = np.clip(ctx_idx, 0, None)
    tgt_hidden[valid] = feats[torch.from_numpy(ctx_idx_c[valid.numpy()])].to(torch.bfloat16).cpu()
    tgt_hidden = tgt_hidden.to(DEV)
    anchor_t = torch.tensor(anchors, device=DEV)
    return tgt_hidden, anchor_t, p_lists, maxlen


def selector_scores_fn(model, block_hidden, candidates, unary, anchors, prev_true):
    sel = model.candidate_selector
    hproj = sel.hidden_projection(block_hidden)
    B, P, K = candidates.shape
    scores = torch.empty(B, P, K, device=block_hidden.device, dtype=torch.float32)
    pred = anchors.clone()
    for p in range(P):
        pc = sel.predecessor_codebook(pred)
        sc = sel.successor_codebook(candidates[:, p])
        pair = torch.einsum("br,bkr->bk", pc * hproj[:, p], sc)
        scores[:, p] = unary[:, p].float() + pair.float()
        pred = prev_true[:, p]
    return scores


@torch.no_grad()
def eval_model(model, head, embd, feats, toks, poss, recs, rounds, start, val_ids, bs=8, n_batches=6):
    import random as _r
    rng = _r.Random(4242)
    acc_sum = 0.0
    acc_n = 0
    mass_sum = 0.0
    for _ in range(n_batches):
        ids = rng.sample(val_ids, min(bs, len(val_ids)))
        tgt_hidden, anchor_t, p_lists, maxlen = build_round_batch(
            feats, toks, poss, recs, rounds, start, ids, row_for_traj=ROW_MAP)
        B = len(ids)
        pos_ids = torch.arange(maxlen + BLOCK, device=DEV).unsqueeze(0).expand(B, -1)
        noise_ids = torch.cat([anchor_t[:, None],
                               torch.full((B, BLOCK - 1), MASK_ID, device=DEV)], dim=1)
        noise = embd[noise_ids]
        hidden = model.forward(position_ids=pos_ids, noise_embedding=noise,
                               target_hidden=tgt_hidden)[:, -BLOCK:]
        logits = model.compute_logits(hidden, lambda h: h @ head.t())
        unary, candidates = torch.topk(logits[:, 1:], 16, dim=-1, sorted=False)
        prev_true = torch.cat([anchor_t[:, None],
                               candidates.new_zeros(B, BLOCK - 2)], dim=1)
        # teacher-force with the pdump's own final tokens? use candidate walk (greedy) as serving
        # for eval simplicity: greedy walk
        scores = selector_scores_fn(model, hidden[:, 1:], candidates, unary, anchor_t, prev_true)
        q = torch.softmax(scores / T_DRAFT, dim=-1)          # [B, 15, 16]
        for b in range(B):
            plist = p_lists[b]
            for k in range(min(len(plist), 15)):
                ids_p, p_p = plist[k]
                cand = candidates[b, k].tolist()
                pmap = dict(zip(ids_p.tolist(), p_p.tolist()))
                pc = np.array([pmap.get(c, 0.0) for c in cand])
                qc = q[b, k].cpu().numpy()
                mass_sum += float(pc.sum())
                acc_sum += float(np.sum(qc * np.minimum(1.0, pc / np.maximum(qc, 1e-9))))
                acc_n += 1
    return {"expected_acceptance_proxy": round(acc_sum / max(acc_n, 1), 4),
            "mean_captured_mass": round(mass_sum / max(acc_n, 1), 4),
            "n_positions": acc_n}


def train(steps=4000, bs=6, lr=1e-4, log_every=100, ckpt_every=500):
    model = load_model()
    head = torch.load(rf"{BASE}\output_head.pt", weights_only=True).to(DEV)
    embd = torch.load(rf"{BASE}\token_embd.pt", weights_only=True).to(DEV)
    feats, toks, poss = load_data()
    recs, rounds, start = load_pdump_aligned()
    print(f"rounds: {len(rounds)}, pdump span rows [{start},{start+len(recs)})", flush=True)

    n_total = len(rounds)
    n_val = max(n_total // 20, 64)
    val_ids = list(range(n_total - n_val, n_total))
    train_ids = list(range(0, n_total - n_val))

    head_fn = lambda h: h @ head.t()
    sel_params = [p for p in model.candidate_selector.parameters() if p.requires_grad]
    for p in sel_params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(sel_params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 150) * (0.5 ** (s / steps * 2)))

    rng = random.Random(20261220)
    print("BASELINE:", json.dumps(eval_model(model, head_fn, embd, feats, toks, poss,
                                             recs, rounds, start, val_ids)), flush=True)

    model.train()
    for step in range(steps):
        ids = rng.sample(train_ids, min(bs, len(train_ids)))
        tgt_hidden, anchor_t, p_lists, maxlen = build_round_batch(
            feats, toks, poss, recs, rounds, start, ids, row_for_traj=ROW_MAP)
        B = len(ids)
        pos_ids = torch.arange(maxlen + BLOCK, device=DEV).unsqueeze(0).expand(B, -1)
        noise_ids = torch.cat([anchor_t[:, None],
                               torch.full((B, BLOCK - 1), MASK_ID, device=DEV)], dim=1)
        noise = embd[noise_ids]
        hidden = model.forward(position_ids=pos_ids, noise_embedding=noise,
                               target_hidden=tgt_hidden)[:, -BLOCK:]
        logits = model.compute_logits(hidden, head_fn)
        unary, candidates = torch.topk(logits[:, 1:], 16, dim=-1, sorted=False)
        prev_true = torch.cat([anchor_t[:, None], candidates.new_zeros(B, BLOCK - 2)], dim=1)
        scores = selector_scores_fn(model, hidden[:, 1:], candidates, unary, anchor_t, prev_true)
        logq = torch.log_softmax(scores / T_DRAFT, dim=-1)   # [B, 15, 16]

        losses, wsum = [], 0.0
        for b in range(B):
            plist = p_lists[b]
            for k in range(min(len(plist), 15)):
                ids_p, p_p = plist[k]
                cand = candidates[b, k]
                pmap = {int(t): float(v) for t, v in zip(ids_p, p_p)}
                pc = torch.tensor([pmap.get(int(c), 0.0) for c in cand],
                                  device=DEV, dtype=torch.float32)
                psum = pc.sum()
                if psum <= 1e-6:
                    continue
                pc_n = pc / psum
                losses.append(-(pc_n * logq[b, k]).sum() * float(psum))
                wsum += float(psum)
        if not losses or wsum <= 0:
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
                       rf"{BASE}\selector_v2_step{step+1}.pt")
            model.eval()
            print("EVAL:", json.dumps(eval_model(model, head_fn, embd, feats, toks, poss,
                                                 recs, rounds, start, val_ids)), flush=True)
            model.train()
    print("DONE", flush=True)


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
        recs, rounds, start = load_pdump_aligned()
        n_total = len(rounds)
        val_ids = list(range(max(0, n_total - max(n_total // 20, 64)), n_total))
        print(json.dumps(eval_model(model, lambda h: h @ head.t(), embd, feats, toks,
                                    poss, recs, rounds, start, val_ids), indent=1))
    elif args.train:
        train(steps=args.train)


if __name__ == "__main__":
    main()
