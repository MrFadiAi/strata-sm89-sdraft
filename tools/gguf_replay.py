"""Replay the dumped trajectory with the SERVING drafter's own weights.

The serving drafter GGUF (dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K) and the HF
safetensors (incoai/Muse-Glimmer-30B-DFlash2) are DIFFERENT NETWORKS (fc cos
~0.0, selector rows unrelated) - the root cause of every 0/16 mismatch.

This script dequantizes the GGUF (Q4_K -> f32, BF16/F32 direct), loads the
weights into the pip DFlash2DraftModel with strict shape checks, keeps
fc/hidden_norm INTACT, feeds RAW 33280-wide dumped features (projection
happens inside forward), and replays the noise-decode rounds the
dflash_generate way (incremental KV cache). Candidates are compared against
the serving lattice. A match validates the whole GGUF->pip mapping.

Run: python C:/AI/_work/dflash2_train/gguf_replay.py
"""
import sys

import numpy as np
import torch
import gguf
from transformers.cache_utils import DynamicCache

sys.path.insert(0, r"C:\AI\_work\dflash2_train")
from dflash.model import DFlash2DraftModel  # noqa: E402
from train_a2 import BASE, BLOCK, MASK_ID  # noqa: E402
from lattice_compare import parse_noise, context_rows  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
TOPK = 16
GGUF = r"C:\AI\_downloads\muse_glimmer\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
HF = r"C:\AI\_downloads\dflash2_hf"
NE = 33280

NAME_MAP = {
    "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
    "selector_predecessor.weight": "candidate_selector.predecessor_codebook.weight",
    "selector_successor.weight": "candidate_selector.successor_codebook.weight",
    "fc.weight": "fc.weight",
    "enc.output_norm.weight": "hidden_norm.weight",
    "output_norm.weight": "norm.weight",
}
BLK_MAP = {
    "attn_norm.weight": "input_layernorm.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_conv_proj.weight": "attention_conv.kernel_projection.weight",
    "attn_conv_base": "attention_conv.base_kernel",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "ffn_conv_proj.weight": "mlp_conv.kernel_projection.weight",
    "ffn_conv_base": "mlp_conv.base_kernel",
}


def gtensor(t):
    """GGUF tensor -> torch float32 [torch shape]."""
    tt = t.tensor_type
    if tt == 0:                                          # F32
        a = np.frombuffer(bytes(t.data), dtype=np.float32)
    elif tt == 1:                                        # F16
        a = torch.frombuffer(bytearray(bytes(t.data)),
                             dtype=torch.float16).float().numpy()
    elif tt == 30:                                       # BF16
        a = torch.frombuffer(bytearray(bytes(t.data)),
                             dtype=torch.uint16).view(torch.bfloat16).float().numpy()
    else:
        a = gguf.dequantize(np.asarray(t.data), tt)
    shape = tuple(reversed(t.shape))
    return torch.from_numpy(np.ascontiguousarray(a)).reshape(shape)


def load_model_gguf():
    ref = DFlash2DraftModel.from_pretrained(HF, torch_dtype=torch.bfloat16)
    ref_sd = ref.state_dict()
    r = gguf.GGUFReader(GGUF)
    td = {t.name: t for t in r.tensors}
    sd = {}
    for gname, hname in NAME_MAP.items():
        x = gtensor(td[gname])
        assert x.shape == tuple(ref_sd[hname].shape), \
            f"{gname}: gguf {tuple(x.shape)} vs hf {tuple(ref_sd[hname].shape)}"
        sd[hname] = x
    for i in range(5):
        for gname, hname in BLK_MAP.items():
            gk, hk = f"blk.{i}.{gname}", f"layers.{i}.{hname}"
            x = gtensor(td[gk])
            assert x.shape == tuple(ref_sd[hk].shape), \
                f"{gk}: gguf {tuple(x.shape)} vs hf {tuple(ref_sd[hk].shape)}"
            sd[hk] = x
    missing, unexpected = ref.load_state_dict(
        {k: v.to(torch.bfloat16) for k, v in sd.items()}, strict=True), None
    model = ref.eval().to(DEV)
    for p in model.parameters():
        p.requires_grad_(False)
    print("GGUF weights loaded: 81 tensors mapped, strict OK")
    return model


def load_raw_feats():
    rec = 16 + 4 * NE
    raw = open(r"D:\AI\_work\dflash2_train\raw_dump.dfeat", "rb").read()
    n = len(raw) // rec
    rows = []
    for k in range(n):
        off = k * rec
        rows.append(np.frombuffer(raw, dtype="<f4", count=NE, offset=off + 16))
    return torch.from_numpy(np.stack(rows))              # [n, 33280] f32


def main():
    rounds = parse_noise(r"D:\AI\_work\dflash2_train\noise.bin")
    _, toks, poss = (None, None, None)
    import json
    meta = json.load(open(rf"{BASE}\meta.json"))
    n = meta["n_total"]
    poss = torch.from_numpy(np.lib.format.open_memmap(
        rf"{BASE}\positions.bin", mode="r")[0:n].copy()).long()
    rawf = load_raw_feats()
    P0 = rounds[0]["pos0"]
    print(f"rounds: {len(rounds)}, prompt len: {P0}, raw feats: {tuple(rawf.shape)}")

    model = load_model_gguf()
    head = torch.load(rf"{BASE}\output_head.pt", weights_only=True).to(DEV).float()
    embd = torch.load(rf"{BASE}\token_embd.pt", weights_only=True).to(DEV)
    head_fn = lambda h: h.float() @ head.t()

    cache = DynamicCache()
    FRESH = "--fresh" in sys.argv
    prev_pos0 = None
    stats = []
    for ri, r in enumerate(rounds):
        pos0, id_last = r["pos0"], r["id_last"]
        produced = pos0 if prev_pos0 is None else pos0 - prev_pos0
        if FRESH:
            rows = context_rows(poss, pos0)            # full context, last-row-wins
            cache = DynamicCache()                     # no carried state
        else:
            rows = (list(range(P0)) if prev_pos0 is None
                    else context_rows(poss, pos0)[-produced:])
        tgt_hidden = rawf[rows].unsqueeze(0).to(DEV, torch.bfloat16)   # [1, prod, 33280]
        ctx_pos = poss[rows].unsqueeze(0).to(DEV)
        blk_pos = torch.arange(pos0, pos0 + BLOCK, device=DEV).unsqueeze(0)
        pos_ids = torch.cat([ctx_pos, blk_pos], dim=1)
        noise_ids = torch.cat([torch.tensor([[id_last]], device=DEV),
                               torch.full((1, BLOCK - 1), MASK_ID, device=DEV)], dim=1)
        noise = embd[noise_ids]

        with torch.no_grad():
            hidden = model.forward(position_ids=pos_ids, noise_embedding=noise,
                                   target_hidden=tgt_hidden, past_key_values=cache,
                                   use_cache=True)[:, -BLOCK:]
            logits = model.compute_logits(hidden, head_fn)
            pip_cand = torch.topk(logits[:, 1:], TOPK, dim=-1, sorted=False)[1][0]
        cache.crop(pos0)

        lat = r["lat"]
        lat_cand = torch.from_numpy(lat[1:, :TOPK].astype(np.int64)).to(DEV)
        S = torch.from_numpy(lat[1:, TOPK:TOPK + TOPK * TOPK].reshape(BLOCK - 1, TOPK, TOPK))
        inter = (pip_cand.unsqueeze(2) == lat_cand.unsqueeze(1)).any(dim=2)
        per_slot = inter.float().mean(dim=1)
        stats.append(per_slot.mean().item())

        if ri < 5 or ri == len(rounds) - 1:
            pred_slot, chain = 0, []
            for s in range(BLOCK - 1):
                pred_slot = int(S[s, pred_slot].argmax())
                chain.append(int(lat_cand[s, pred_slot]))
            print(f"\nround {ri}: pos0={pos0} id_last={id_last}")
            print("  per-slot |pip-x-lat|/16:", [round(x, 2) for x in per_slot.tolist()])
            print("  pip slot1 top5:", pip_cand[0][:5].tolist(),
                  "| lat slot1 best5:", lat_cand[0][torch.argsort(-S[0, 0])[:5]].tolist(),
                  "| lat chain[:3]:", chain[:3])
        prev_pos0 = pos0

    print("\n==== SUMMARY ====")
    print(f"mean |pip top16 x lattice| per slot across rounds: {np.mean(stats):.3f}")


if __name__ == "__main__":
    main()
