"""A2-v3: selector distillation on the clean dump (v8-aligned).

Data model (from align_v8):
  runs.npy  [R,4]  (head_row, has_lead, n_rec, request_epoch) per round; the
            head row = the verify batch's anchor row (x_{r-1} or y0) with label
            poss[head]; the accepted slot rows = head+1+ord.
  traj_row  [T]    record index -> feature row (finals only).
  prompt_blocks [n,2] the prefill stretches (labels 0..len-1 of their request).

Round example: anchor = head row (token + features); ctx = the last CTX labels
of the request assembled from a (epoch,label)->row map built from traj_row rows
(+ the prompt block); noise = [anchor, mask x15]; the recorded slots carry the
target's post-chain distributions (p). Objective: soft-label CE
- sum p_norm log q over the drafter's 16 candidates at T_DRAFT, weighted by
captured mass. Eval: E[min(1, p/q)] + mean captured mass, baseline vs trained.

Run:
  python train_v3.py --eval-only
  python train_v3.py --train 4000
"""
import argparse
import json
import os
import random

import numpy as np
import torch

from train_a2 import load_model, load_data, BASE, CTX, BLOCK, MASK_ID

T_DRAFT = 0.35   # serving walk temperature (GLIMMER_DRAFT_TEMP)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LABEL_BACK = 15   # a head-label drop larger than this starts a new request


def group_rounds(recs):
    rounds = []
    cur = []
    for j, r in enumerate(recs):
        if r["draft"] == -1:
            if cur:
                rounds.append((cur, j))
            cur = []
        else:
            cur.append(j)
            if not r["accepted"]:
                rounds.append((cur, None))
                cur = []
    if cur:
        rounds.append((cur, None))
    return rounds


class Aligned:
    def __init__(self):
        meta = json.load(open(rf"{BASE}\meta.json"))
        n = meta["n_total"]
        self.poss = np.lib.format.open_memmap(rf"{BASE}\positions.bin", mode="r")[0:n].astype(np.int64)
        self.runs = np.load(rf"{BASE}\runs.npy")
        self.traj_row = np.load(rf"{BASE}\traj_row.npy")
        self.blocks = np.load(rf"{BASE}\prompt_blocks.npy")
        from align_pdump import read_pdump
        self.recs = read_pdump()
        self.rounds = group_rounds(self.recs)
        assert len(self.rounds) == len(self.runs), \
            f"rounds {len(self.rounds)} != runs {len(self.runs)} (re-align needed)"

        # per-request epochs: a head-label drop > MAX_LABEL_BACK starts a request
        heads = self.runs[:, 0]
        self.epoch = np.full(len(self.runs), -1, dtype=np.int64)
        cur = -1
        prev = None
        for i in range(len(self.runs)):
            if heads[i] < 0:
                continue
            L = int(self.poss[heads[i]])
            if prev is None or L < prev - MAX_LABEL_BACK:
                cur += 1
            self.epoch[i] = cur
            prev = L
        self.n_epochs = cur + 1

        # (epoch, label) -> row, from assigned finals + head rows
        self.label_map = {}
        for i, (dr, _b) in enumerate(self.rounds):
            if heads[i] < 0:
                continue
            e = int(self.epoch[i])
            self.label_map[(e, int(self.poss[heads[i]]))] = int(heads[i])
            for j in dr:
                r = int(self.traj_row[j])
                if r >= 0:
                    self.label_map[(e, int(self.poss[r]))] = r
        # prompt blocks: labels 0..len-1 of the epoch whose first head follows them
        bstarts = [(int(b[0]), int(b[1])) for b in self.blocks]
        self.epoch_block = {}
        first_heads = {}
        for i in range(len(self.runs)):
            if heads[i] < 0:
                continue
            e = int(self.epoch[i])
            if e not in first_heads:
                first_heads[e] = int(heads[i])
        for e, h in first_heads.items():
            cand = [bs for bs in bstarts if bs[0] < h]
            if cand:
                self.epoch_block[e] = cand[-1]
        # fill prompt labels into the map
        for e, (bs, blen) in self.epoch_block.items():
            for L in range(blen):
                self.label_map.setdefault((e, L), bs + L)

        # valid rounds: head present, >= 64 ctx rows, n_rec >= 1
        self.valid = []
        for i, (dr, _b) in enumerate(self.rounds):
            if heads[i] < 0 or not dr:
                continue
            e = int(self.epoch[i])
            a = int(self.poss[heads[i]])
            lo = max(0, a - CTX + 1)
            n_valid = sum(1 for L in range(lo, a + 1) if (e, L) in self.label_map)
            if n_valid >= 64:
                self.valid.append(i)
        print(f"epochs: {self.n_epochs}, valid rounds: {len(self.valid)}/{len(self.runs)}")

    def window(self, ri):
        head = int(self.runs[ri, 0])
        e = int(self.epoch[ri])
        a = int(self.poss[head])
        lo = max(0, a - CTX + 1)
        rows = [self.label_map.get((e, L), -1) for L in range(lo, a + 1)]
        rows = [r for r in rows if r >= 0]
        return rows, int(head)

    def batch(self, feats, toks, rids):
        """Assemble a training batch; returns per-round python structures."""
        ctx_rows, head_rows, p_lists, prevs = [], [], [], []
        for ri in rids:
            rows, head = self.window(ri)
            dr, _b = self.rounds[ri]
            ctx_rows.append(np.array(rows, dtype=np.int64))
            head_rows.append(head)
            p_lists.append([(self.recs[j]["ids"], self.recs[j]["p"]) for j in dr])
            pv = [int(toks[head])] + [int(self.recs[j]["final"]) for j in dr]
            prevs.append(pv + [0] * (BLOCK - len(pv)))   # pad to BLOCK; unused slots carry no loss
        maxlen = max(len(r) for r in ctx_rows)
        B = len(rids)
        ctx_idx = np.full((B, maxlen), -1, dtype=np.int64)
        for i, r in enumerate(ctx_rows):
            ctx_idx[i, maxlen - len(r):] = r
        valid = torch.from_numpy(ctx_idx >= 0)
        ctx_c = np.clip(ctx_idx, 0, None)
        tgt_hidden = torch.zeros(B, maxlen, 6656, dtype=torch.bfloat16)
        tgt_hidden[valid.numpy()] = feats[torch.from_numpy(ctx_c[valid.numpy()])].to(torch.bfloat16).cpu()
        tgt_hidden = tgt_hidden.to(DEV)
        head_t = torch.tensor(head_rows, dtype=torch.int64)   # index on CPU (toks lives there)
        anchor_t = toks[head_t].to(DEV)
        prev_t = torch.tensor(prevs, dtype=torch.int64, device=DEV)   # [B, 1+n_rec]
        return tgt_hidden, anchor_t, prev_t, p_lists, maxlen


def selector_scores(model, block_hidden, candidates, unary, prev_t):
    sel = model.candidate_selector
    hproj = sel.hidden_projection(block_hidden)
    B, P, K = candidates.shape
    scores = torch.empty(B, P, K, device=block_hidden.device, dtype=torch.float32)
    pred = prev_t[:, 0].clone()
    for p in range(P):
        pc = sel.predecessor_codebook(pred)
        sc = sel.successor_codebook(candidates[:, p])
        pair = torch.einsum("br,bkr->bk", pc * hproj[:, p], sc)
        scores[:, p] = unary[:, p].float() + pair.float()
        if p + 1 < prev_t.shape[1]:
            pred = prev_t[:, p + 1]      # teacher-forced verified path
        else:
            pred = candidates[:, p].gather(-1, scores[:, p].argmax(-1, keepdim=True))[:, 0]
    return scores


def forward_round(model, head_fn, embd, tgt_hidden, anchor_t, maxlen):
    B = tgt_hidden.shape[0]
    pos_ids = torch.arange(maxlen + BLOCK, device=DEV).unsqueeze(0).expand(B, -1)
    noise_ids = torch.cat([anchor_t[:, None],
                           torch.full((B, BLOCK - 1), MASK_ID, device=DEV)], dim=1)
    noise = embd[noise_ids]
    hidden = model.forward(position_ids=pos_ids, noise_embedding=noise,
                           target_hidden=tgt_hidden)[:, -BLOCK:]
    logits = model.compute_logits(hidden, head_fn)
    unary, candidates = torch.topk(logits[:, 1:], 16, dim=-1, sorted=False)
    return hidden[:, 1:], unary, candidates


@torch.no_grad()
def eval_model(model, head_fn, embd, feats, toks, ali, val_ids, bs=8, n_batches=8):
    rng = random.Random(4242)
    acc_sum = 0.0
    acc_n = 0
    mass_sum = 0.0
    for _ in range(n_batches):
        ids = rng.sample(val_ids, min(bs, len(val_ids)))
        tgt_hidden, anchor_t, prev_t, p_lists, maxlen = ali.batch(feats, toks, ids)
        hidden, unary, candidates = forward_round(model, head_fn, embd, tgt_hidden, anchor_t, maxlen)
        scores = selector_scores(model, hidden, candidates, unary, prev_t)
        q = torch.softmax(scores / T_DRAFT, dim=-1)
        for b, ri in enumerate(ids):
            plist = p_lists[b]
            for k in range(min(len(plist), BLOCK - 1)):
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
    head = torch.load(rf"{BASE}\output_head.pt", weights_only=True).to(DEV).float()
    embd = torch.load(rf"{BASE}\token_embd.pt", weights_only=True).to(DEV)
    feats, toks, poss = load_data()
    ali = Aligned()

    n_total = len(ali.valid)
    n_val = max(n_total // 20, 64)
    val_ids = ali.valid[-n_val:]
    train_ids = ali.valid[:-n_val]

    head_fn = lambda h: h.float() @ head.t()
    sel_params = [p for p in model.candidate_selector.parameters() if p.requires_grad]
    for p in sel_params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(sel_params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 150) * (0.5 ** (s / steps * 2)))

    rng = random.Random(20261220)
    model.eval()
    print("BASELINE:", json.dumps(eval_model(model, head_fn, embd, feats, toks, ali, val_ids)), flush=True)

    model.train()
    for step in range(steps):
        ids = rng.sample(train_ids, min(bs, len(train_ids)))
        tgt_hidden, anchor_t, prev_t, p_lists, maxlen = ali.batch(feats, toks, ids)
        hidden, unary, candidates = forward_round(model, head_fn, embd, tgt_hidden, anchor_t, maxlen)
        scores = selector_scores(model, hidden, candidates, unary, prev_t)
        logq = torch.log_softmax(scores / T_DRAFT, dim=-1)

        losses, wsum = [], 0.0
        for b in range(len(ids)):
            plist = p_lists[b]
            for k in range(min(len(plist), BLOCK - 1)):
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
                       rf"{BASE}\selector_v3_step{step+1}.pt")
            model.eval()
            print("EVAL:", json.dumps(eval_model(model, head_fn, embd, feats, toks, ali, val_ids)), flush=True)
            model.train()
    print("DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--train", type=int, default=0)
    args = ap.parse_args()
    model = load_model()
    head = torch.load(rf"{BASE}\output_head.pt", weights_only=True).to(DEV).float()
    embd = torch.load(rf"{BASE}\token_embd.pt", weights_only=True).to(DEV)
    feats, toks, poss = load_data()
    ali = Aligned()
    if args.eval_only:
        n_total = len(ali.valid)
        val_ids = ali.valid[-max(n_total // 20, 64):]
        print(json.dumps(eval_model(model, lambda h: h.float() @ head.t(), embd, feats, toks,
                                    ali, val_ids), indent=1))
    elif args.train:
        train(steps=args.train)


if __name__ == "__main__":
    main()
