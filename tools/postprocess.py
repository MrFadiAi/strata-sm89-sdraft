"""Post-process raw GLIMMER_DFLASH_DUMP records into projected bf16 features.

The frozen backbone applies hidden_norm(fc(target_hidden)) — for selector-only
training (A2) this projection is lossless, shrinking features 5x (133KB -> 13.3KB
per position). Reads new whole records from the raw dump (server may still be
appending), appends to features_proj.npy / tokens.npy memmaps, truncates raw file.

Run: python postprocess.py  (uses paths from config at top)
"""
import json
import os

import numpy as np
import torch
from safetensors import safe_open

BASE = r"C:\AI\_work\dflash2_train"
RAW = r"D:\AI\_work\dflash2_train\raw_dump.dfeat"   # on D: (bigger disk; server writes here)
FEAT = rf"{BASE}\features_proj.bin"   # uint16 (bf16 bit pattern) [NMAX, 6656]
TOKS = rf"{BASE}\tokens.bin"          # int32 [NMAX]
POSS = rf"{BASE}\positions.bin"       # int32 [NMAX]
META = rf"{BASE}\meta.json"
NMAX = 4_194_304                      # 4M positions cap (53GB features)
HID = 6656
# [2026-12-20] MUST project with the SERVING drafter's fc (GGUF, Q4_K) — the HF
# safetensors fc is a DIFFERENT NETWORK's weights (cos 0.0 vs GGUF; see log.md
# root-cause entry). Projecting with HF fc silently poisons all training data.
GGUF = r"C:\AI\_downloads\muse_glimmer\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"

REC_HDR = 16  # seq, pos, tok, n_enc (i32 x4)


def load_proj():
    import gguf
    r = gguf.GGUFReader(GGUF)
    td = {t.name: t for t in r.tensors}

    def gt(name):
        t = td[name]
        if t.tensor_type == 0:
            a = np.frombuffer(bytes(t.data), dtype=np.float32)
        else:
            a = gguf.dequantize(np.asarray(t.data), t.tensor_type)
        return torch.from_numpy(np.ascontiguousarray(a)).reshape(tuple(reversed(t.shape)))

    fc = gt("fc.weight")                       # [6656, 33280] (Q4_K dequant)
    nw = gt("enc.output_norm.weight")          # [6656] F32
    return fc, nw


def rms_norm(x, w, eps=1e-5):
    x32 = x.float()
    var = x32.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(var + eps)
    return w * x.to(x.dtype)


def find_aligned_start(f, cursor, rec_size, n_enc):
    """Self-heal a mid-record boundary (e.g. after a server kill left a partial
    record): scan forward for two consecutive valid headers at stride rec_size."""
    hdr = np.dtype([("seq", "<i4"), ("pos", "<i4"), ("tok", "<i4"), ("n", "<i4")])
    f.seek(cursor)
    data = f.read(rec_size * 3 + 16)
    for off in range(0, max(1, len(data) - 2 * rec_size)):
        s, p, t, n = np.frombuffer(data[off:off + 16], dtype=hdr)[0]
        if n != n_enc or not (0 <= t <= 202047) or not (-1 <= p <= 200000):
            continue
        s2, p2, t2, n2 = np.frombuffer(data[off + rec_size:off + rec_size + 16], dtype=hdr)[0]
        if n2 == n_enc and 0 <= t2 <= 202047 and -1 <= p2 <= 200000:
            return cursor + off, off > 0
    return cursor, False


def main():
    meta = json.load(open(META)) if os.path.exists(META) else {
        "raw_cursor": 0, "n_total": 0, "n_enc": 33280}
    n_enc = meta["n_enc"]
    rec_size = REC_HDR + n_enc * 4
    with open(RAW, "rb") as f:
        aligned, healed = find_aligned_start(f, meta["raw_cursor"], rec_size, n_enc)
    if healed:
        print(f"cursor re-aligned: {meta['raw_cursor']} -> {aligned}", flush=True)
        meta["raw_cursor"] = aligned
        json.dump(meta, open(META, "w"))
    raw_size = os.path.getsize(RAW) if os.path.exists(RAW) else meta["raw_cursor"]
    new_bytes = ((raw_size - meta["raw_cursor"]) // rec_size) * rec_size
    n_new = new_bytes // rec_size
    if n_new == 0:
        print("no new records")
        return
    print(f"new records: {n_new} ({new_bytes/1e6:.0f} MB)")

    fc, nw = load_proj()
    fc = fc.float()
    nw = nw.float()

    hdr = np.dtype([("seq", "<i4"), ("pos", "<i4"), ("tok", "<i4"), ("n", "<i4")])
    n0 = meta["n_total"]
    if n0 + n_new > NMAX:
        raise SystemExit(f"position cap reached: {n0}+{n_new} > {NMAX}")
    if not os.path.exists(FEAT):
        print("preallocating storage...", flush=True)
        np.lib.format.open_memmap(FEAT, mode="w+", dtype="<u2", shape=(NMAX, HID))
        np.lib.format.open_memmap(TOKS, mode="w+", dtype="<i4", shape=(NMAX,))
        np.lib.format.open_memmap(POSS, mode="w+", dtype="<i4", shape=(NMAX,))
    fm = np.lib.format.open_memmap(FEAT, mode="r+", dtype="<u2", shape=(NMAX, HID))
    tm = np.lib.format.open_memmap(TOKS, mode="r+", dtype="<i4", shape=(NMAX,))
    pm = np.lib.format.open_memmap(POSS, mode="r+", dtype="<i4", shape=(NMAX,))

    # stream in sub-batches to bound RAM (raw fp32 for 40K records = 5.3GB)
    SUB = 40_000
    done = 0
    # projection on GPU in bf16 when possible (the 4080 does a 40K-row chunk in
    # ~0.2s vs ~5 min on CPU); small chunks to coexist with the resident server
    dev = "cpu"
    fc_d = fc.float()
    nw_d = nw.float()
    try:
        if torch.cuda.is_available():
            fc_d = fc.to("cuda", torch.bfloat16)
            nw_d = nw.to("cuda")
            dev = "cuda"
    except Exception as e:
        print(f"GPU projection unavailable ({e}); falling back to CPU", flush=True)
        dev = "cpu"
        fc_d = fc.float()
        nw_d = nw.float()
    CH = 512 if dev == "cuda" else 4096
    with open(RAW, "rb") as f:
        f.seek(meta["raw_cursor"])
        with torch.no_grad():
            for s0 in range(0, n_new, SUB):
                n_sub = min(SUB, n_new - s0)
                feats = np.empty((n_sub, n_enc), dtype=np.float32)
                toks = np.empty((n_sub,), dtype=np.int32)
                poss = np.empty((n_sub,), dtype=np.int32)
                for i in range(n_sub):
                    s, pos, tok, n = np.frombuffer(f.read(REC_HDR), dtype=hdr)[0]
                    feats[i] = np.frombuffer(f.read(n * 4), dtype="<f4")
                    toks[i] = tok
                    poss[i] = pos
                    if n != n_enc:
                        raise SystemExit(f"n_enc mismatch: {n} != {n_enc}")
                out = torch.empty((n_sub, fc.shape[0]), dtype=torch.float32)
                x = torch.from_numpy(feats)
                for b in range(0, n_sub, CH):
                    xb = x[b:b + CH]
                    if dev == "cuda":
                        xb_d = xb.to(dev, torch.bfloat16)
                        out[b:b + CH] = rms_norm((xb_d @ fc_d.t()).float(), nw_d).cpu()
                    else:
                        out[b:b + CH] = rms_norm(xb @ fc.t(), nw)
                fm[n0 + s0:n0 + s0 + n_sub] = out.to(torch.bfloat16).view(torch.uint16).cpu().numpy()
                tm[n0 + s0:n0 + s0 + n_sub] = toks
                pm[n0 + s0:n0 + s0 + n_sub] = poss
                done += n_sub
                del feats, out, x
    fm.flush(); tm.flush(); pm.flush()

    meta["raw_cursor"] += new_bytes
    meta["n_total"] += n_new
    json.dump(meta, open(META, "w"))
    # truncate the raw file to the processed boundary (server keeps appending after)
    with open(RAW, "r+b") as f:
        f.truncate(meta["raw_cursor"])
    print(f"total projected positions: {meta['n_total']}")


if __name__ == "__main__":
    main()
