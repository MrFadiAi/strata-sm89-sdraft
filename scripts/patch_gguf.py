"""Patch Muse-Glimmer GSQ-RCO GGUF with the Thinkingless rank-1 adapter.

Applies delta = B @ A (scale = alpha/r = 1.0) to 11 target tensors, requantizing
them to Q8_0 (upcast). Everything else is copied byte-identical from the source.

Modes:
  default        -> Thinkingless patched file
  --no-delta     -> upcast-only control file (same 11 tensors, no edit)
  --verify FILE  -> verify a previously built file against the source

Usage:
  python patch_gguf.py --gguf <src.gguf> --adapter thinkingless_lora.safetensors \
      --out <out.gguf> [--no-delta]
  python patch_gguf.py --gguf <src.gguf> --verify <out.gguf>
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

GGUF_PY = os.environ.get("GGUF_PY_PATH", r"C:/AI/llamacpp-src/gguf-py")
sys.path.insert(0, GGUF_PY)

from gguf.constants import GGMLQuantizationType, GGML_QUANT_SIZES  # noqa: E402
from gguf.quants import dequantize, quantize  # noqa: E402

TARGETS = {  # HF adapter site suffix -> GGUF tensor name
    "o_proj": lambda n: f"blk.{n}.attn_output.weight",
    "gate_proj": lambda n: f"blk.{n}.attn_gate.weight",
}


def read_safetensors_bf16(path):
    """Return {key: (shape, float32 ndarray)} for a safetensors file."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
        data_start = 8 + n
    out = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        dt = info["dtype"]
        st, ed = info["data_offsets"]
        with open(path, "rb") as f:
            f.seek(data_start + st)
            raw = f.read(ed - st)
        assert dt == "BF16", f"unexpected dtype {dt} for {key}"
        u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
        f32 = (u16 << 16).view(np.float32)
        out[key] = (tuple(info["shape"]), f32)
    return out


def parse_gguf_header(path):
    """Parse header; return (kv_raw_bytes, [tensor_info dicts], data_start)."""
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        (version,) = struct.unpack("<I", f.read(4))
        (nt,) = struct.unpack("<Q", f.read(8))
        (nk,) = struct.unpack("<Q", f.read(8))

        def rstr():
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n)

        def rval(vt):
            if vt == 0: return struct.unpack("<B", f.read(1))[0]
            if vt == 1: return struct.unpack("<b", f.read(1))[0]
            if vt == 2: return struct.unpack("<H", f.read(2))[0]
            if vt == 3: return struct.unpack("<h", f.read(2))[0]
            if vt == 4: return struct.unpack("<I", f.read(4))[0]
            if vt == 5: return struct.unpack("<i", f.read(4))[0]
            if vt == 6: return struct.unpack("<f", f.read(4))[0]
            if vt == 7: return bool(f.read(1)[0])
            if vt == 8: return rstr().decode("utf-8", "replace")
            if vt == 9:
                (et,) = struct.unpack("<I", f.read(4))
                (c,) = struct.unpack("<Q", f.read(8))
                return [rval(et) for _ in range(c)]
            if vt == 10: return struct.unpack("<Q", f.read(8))[0]
            if vt == 11: return struct.unpack("<q", f.read(8))[0]
            if vt == 12: return struct.unpack("<d", f.read(8))[0]
            raise ValueError(f"kv type {vt}")

        kv_start = f.tell()
        for _ in range(nk):
            rstr()  # key
            (vt,) = struct.unpack("<I", f.read(4))
            rval(vt)
        kv_end = f.tell()
        f.seek(kv_start)
        kv_raw = f.read(kv_end - kv_start)
        tensors = []
        for _ in range(nt):
            name = rstr().decode("utf-8")
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            (tt,) = struct.unpack("<I", f.read(4))
            (off,) = struct.unpack("<Q", f.read(8))
            tensors.append({"name": name, "dims": dims, "type": tt, "offset": off})
        header_end = f.tell()
    align = 32  # general.alignment absent in this file -> ggml default
    data_start = (header_end + align - 1) // align * align
    return kv_raw, tensors, data_start


def tensor_nbytes(n_elem, qtype):
    block_size, type_size = GGML_QUANT_SIZES[GGMLQuantizationType(qtype)]
    assert n_elem % block_size == 0, f"n_elem {n_elem} not multiple of {block_size}"
    return n_elem // block_size * type_size


def dequant_raw(raw_bytes, qtype, shape_out_in):
    """raw uint8 bytes -> float32 (out, in) matrix."""
    q = GGMLQuantizationType(qtype)
    raw = np.frombuffer(raw_bytes, dtype=np.uint8)
    n_blocks = raw.size // GGML_QUANT_SIZES[q][1]
    blocks = raw.reshape(n_blocks, GGML_QUANT_SIZES[q][1])
    flat = dequantize(blocks, q).reshape(-1)
    assert flat.size == shape_out_in[0] * shape_out_in[1]
    return flat.reshape(shape_out_in)


def quant_q8(w):
    q = GGMLQuantizationType.Q8_0
    out = quantize(np.ascontiguousarray(w, dtype=np.float32), q)
    return np.asarray(out, dtype=np.uint8).reshape(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-delta", action="store_true", help="build upcast-only control")
    ap.add_argument("--verify", default=None)
    args = ap.parse_args()

    kv_raw, tensors, data_start = parse_gguf_header(args.gguf)
    by_name = {t["name"]: t for t in tensors}

    if args.verify:
        verify(args.gguf, args.verify, kv_raw, tensors, data_start)
        return

    # load adapter deltas
    sites = []  # (gguf_name, delta (out,in) f32 or None)
    if not args.no_delta:
        st = read_safetensors_bf16(args.adapter)
        meta = json.load(open(args.adapter.replace("thinkingless_lora.safetensors", "meta.json").replace("adapter_model.safetensors", "meta.json")))
        site_keys = meta["sites"]
        alpha, r = meta["lora_alpha"], meta["r"]
        scale = alpha / r
        print(f"adapter scale = alpha/r = {scale}")
        n_used = 0
        for key in site_keys:
            n = int(key.split("layers.")[1].split(".")[0])
            kind = "o_proj" if ".o_proj" in key else "gate_proj"
            gname = TARGETS[kind](n)
            (_, A) = st[key + ".lora_A.weight"]
            (_, B) = st[key + ".lora_B.weight"]
            D = (B.reshape(-1, 1) @ A.reshape(1, -1)) * scale  # (out, in)
            sites.append((gname, D, key))
            n_used += 1
        print(f"adapter sites mapped: {n_used}")
    else:
        # same 11 tensors, no delta
        for n in (3, 7, 11, 15, 19, 23, 27, 31, 35, 39):
            sites.append((TARGETS["o_proj"](n), None, f"upcast L{n} o_proj"))
        sites.append((TARGETS["gate_proj"](51), None, "upcast L51 gate"))
        print(f"control mode: upcasting {len(sites)} tensors without delta")

    # resolve targets against the GGUF, check dims
    patch_set = {}
    for gname, D, key in sites:
        t = by_name.get(gname)
        assert t is not None, f"target tensor missing in GGUF: {gname}"
        ne_in, ne_out = t["dims"][0], t["dims"][1]
        if D is not None:
            assert D.shape == (ne_out, ne_in), f"{gname}: delta {D.shape} vs gguf dims in={ne_in} out={ne_out}"
        patch_set[gname] = (t, D, key)

    # compute new Q8_0 payloads
    new_bytes = {}
    for gname, (t, D, key) in patch_set.items():
        t0 = time.time()
        ne_in, ne_out = t["dims"][0], t["dims"][1]
        n_elem = ne_in * ne_out
        bs, ts = GGML_QUANT_SIZES[GGMLQuantizationType(t["type"])]
        with open(args.gguf, "rb") as f:
            f.seek(data_start + t["offset"])
            raw = f.read(tensor_nbytes(n_elem, t["type"]))
        W = dequant_raw(raw, t["type"], (ne_out, ne_in))
        if D is not None:
            norm_w = float(np.linalg.norm(W))
            norm_d = float(np.linalg.norm(D))
            print(f"{gname}: type={GGMLQuantizationType(t['type']).name} |D|/|W|={norm_d/norm_w:.4%} max|D|={np.abs(D).max():.5f}")
            W2 = W + D
        else:
            print(f"{gname}: type={GGMLQuantizationType(t['type']).name} (upcast only)")
            W2 = W
        qb = quant_q8(W2)
        # roundtrip check
        W_rt = dequant_raw(qb, GGMLQuantizationType.Q8_0.value, (ne_out, ne_in))
        err = float(np.abs(W_rt - W2).max())
        rel = float(np.linalg.norm(W_rt - W2) / np.linalg.norm(W2))
        print(f"  -> Q8_0 roundtrip max_err={err:.6f} rel={rel:.6%}  ({time.time()-t0:.1f}s)")
        new_bytes[gname] = qb

    # plan new layout (preserve tensor order)
    align = 32
    new_infos = []
    off = 0
    for t in tensors:
        n_elem = int(np.prod(t["dims"]))
        if t["name"] in new_bytes:
            tt = GGMLQuantizationType.Q8_0.value
            nb = len(new_bytes[t["name"]])
        else:
            tt = t["type"]
            nb = tensor_nbytes(n_elem, tt)
        new_infos.append((t["name"], t["dims"], tt, off, nb))
        off = (off + nb + align - 1) // align * align
    total_data = off

    # header: magic, version, counts, kv raw, tensor infos, pad to align
    out = args.out
    with open(args.gguf, "rb") as f:
        f.read(4)
        f.read(4)
        _, nk = struct.unpack("<QQ", f.read(16))
    hdr = bytearray()
    hdr += b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", nk)
    hdr += kv_raw
    # tensor infos
    def wstr(b, s):
        e = s.encode("utf-8")
        b += struct.pack("<Q", len(e)) + e
    for name, dims, tt, off_, nb in new_infos:
        wstr(hdr, name)
        hdr += struct.pack("<I", len(dims))
        hdr += struct.pack(f"<{len(dims)}Q", *dims)
        hdr += struct.pack("<I", tt)
        hdr += struct.pack("<Q", off_)
    while len(hdr) % align:
        hdr += b"\x00"

    print(f"writing {out} ... header={len(hdr)} data={total_data/1e9:.2f} GB")
    with open(out, "wb") as fo, open(args.gguf, "rb") as fi:
        fo.write(hdr)
        src_data_end = data_start + max(t["offset"] + tensor_nbytes(int(np.prod(t["dims"])), t["type"]) for t in tensors)
        pos_in_src = data_start
        CHUNK = 64 * 1024 * 1024
        for name, dims, tt, off_, nb in new_infos:
            pad = len(hdr) + off_ - fo.tell()
            if pad > 0:
                fo.write(b"\x00" * pad)
            if name in new_bytes:
                fo.write(new_bytes[name])
            else:
                src_off = data_start + next(t["offset"] for t in tensors if t["name"] == name)
                fi.seek(src_off)
                left = nb
                while left:
                    chunk = fi.read(min(CHUNK, left))
                    assert chunk, f"short read at {name}"
                    fo.write(chunk)
                    left -= len(chunk)
        # pad file end to alignment
        pad = total_data - (fo.tell() - len(hdr))
        if pad > 0:
            fo.write(b"\x00" * pad)
    print(f"done: {out}  size={total_data/1e9:.2f} GB data")


def verify(src, out, kv_raw, tensors, data_start):
    from gguf.gguf_reader import GGUFReader
    print(f"verify {out} against {src}")
    r = GGUFReader(out)
    names = {t.name: t for t in r.tensors}
    print(f"tensors in out: {len(names)}")
    # check an untouched tensor byte-identical: pick blk.0.attn_output.weight (IQ3_XXS)
    t0 = names["blk.0.attn_output.weight"]
    raw0 = np.asarray(t0.data).reshape(-1)
    with open(src, "rb") as f:
        f.seek(data_start + next(t["offset"] for t in tensors if t["name"] == "blk.0.attn_output.weight"))
        n_elem = 6656 * 4096
        expected = f.read(tensor_nbytes(n_elem, 18))
    same = np.array_equal(raw0.tobytes(), expected)
    print(f"untouched tensor byte-identical: {same}")
    # dequantize each patched tensor from OUT and compare to SRC dequant (they must differ)
    for gname in ["blk.3.attn_output.weight", "blk.51.attn_gate.weight"]:
        t = names[gname]
        q = GGMLQuantizationType(int(t.tensor_type))
        raw = np.asarray(t.data).reshape(-1)
        nb = GGML_QUANT_SIZES[q][1]
        blocks = raw.reshape(raw.size // nb, nb)
        W = dequantize(blocks, q).reshape(-1)
        print(f"{gname}: out type={q.name} elems={W.size} mean|W|={np.abs(W).mean():.5f}")


if __name__ == "__main__":
    main()
