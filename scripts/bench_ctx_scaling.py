"""Context-scaling bench for native Windows Tundra Muse: TTFT, decode tok/s, VRAM/RAM at 128K/512K/1M.
Char->token ratio calibrated from the engine itself; exact prompt_n reported per run from server usage."""
import json, time, threading, ctypes, os, random, sys, urllib.request, subprocess

PORT = 8080
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"
OUT_DIR = r"D:\SynologyDrive\Ai\This_PC\scripts\tundra_attack\logs"
SIZES = [("128K", 131072), ("512K", 524288), ("1M", 1048576)]
import os as _os
_only = _os.environ.get("BENCH_ONLY")
if _only: SIZES = [(l, t) for (l, t) in SIZES if l == _only]
OUT_TOKENS = int(os.environ.get("BENCH_OUT_TOKENS", 256))

# ---------- RAM / VRAM sampling ----------
class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

def sys_ram_gb():
    m = MEMORYSTATUSEX(); m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    total = m.ullTotalPhys / 2**30; avail = m.ullAvailPhys / 2**30
    return round(total - avail, 2), round(total, 2)

def engine_ws_gb():
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command",
                            "(Get-Process tundra-glimmer -ErrorAction SilentlyContinue | "
                            "Measure-Object WorkingSet64 -Sum).Sum / 1GB"],
                           capture_output=True, text=True, timeout=10)
        return round(float(r.stdout.strip() or 0), 2)
    except Exception:
        return 0.0

def vram_used_mib():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        return int(r.stdout.strip().splitlines()[0])
    except Exception:
        return 0

class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop = False
        self.vram_peak = 0; self.ram_peak = 0.0; self.ws_peak = 0.0
    def run(self):
        while not self.stop:
            self.vram_peak = max(self.vram_peak, vram_used_mib())
            used, _ = sys_ram_gb(); self.ram_peak = max(self.ram_peak, used)
            self.ws_peak = max(self.ws_peak, engine_ws_gb())
            time.sleep(2)

# ---------- prompt construction ----------
SENT_TEMPLATES = [
    "The {a} keeper wrote {b} entries about the {c} before dawn.",
    "Across the {a} plateau, surveyors measured {b} stone rows near the {c}.",
    "Every {a} in the archive carried a stamp from the {c} registry of {b}.",
    "A quiet {c} formed above the {a} while the clerks tallied {b} pages.",
    "The guild of {a} smiths debated the {c} ledger for {b} nights.",
    "Somewhere past the {a} ford, a {c} carried {b} sacks of dried {c}.",
    "In spring the {a} council repainted the {c} markers and filed {b} maps.",
    "Between the {a} and the {c} stood a fence with {b} iron rings.",
]
WORDS_A = ["mill", "harbor", "orchard", "granary", "bell", "tanner", "cooper", "weaver", "ferry", "kiln"]
WORDS_C = ["boundary", "ledger", "harvest", "archive", "causeway", "granite", "winter", "harbor", "meadow", "linden"]

def make_prompt(target_chars, tag):
    rng = random.Random(42)
    parts = []
    n = 0
    while n < target_chars:
        t = rng.choice(SENT_TEMPLATES)
        s = t.format(a=rng.choice(WORDS_A), b=rng.randint(12, 480), c=rng.choice(WORDS_C))
        parts.append(s); n += len(s) + 1
    text = " ".join(parts)[:target_chars]
    lo = int(target_chars * 0.10)
    hi = int(target_chars * 0.90)
    text = text[:lo] + f" [ARCHIVE NOTE {tag}: the first access code is CODE-{tag}-A.] " + text[lo:hi] + \
        f" [ARCHIVE NOTE {tag}: the second access code is CODE-{tag}-B.] " + text[hi:]
    question = (f"Two archive notes above mention access codes with tag {tag}. "
                "State both codes exactly, in order, then stop.")
    return text, question, (f"CODE-{tag}-A", f"CODE-{tag}-B")

# ---------- streaming request ----------
def stream_ask(text, question, max_tokens):
    body = json.dumps({"model": "glimmer",
                       "messages": [{"role": "user", "content": text + "\n\n" + question}],
                       "max_tokens": max_tokens, "temperature": 0.2, "stream": True}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    ttft = None; answer = ""; chunks = 0
    final_line = None
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            chunks += 1
            if obj.get("choices"):
                delta = obj["choices"][0].get("delta") or {}
                piece = (delta.get("content") or "") or (delta.get("reasoning_content") or "")
                answer += piece
                if ttft is None and piece:
                    ttft = time.time() - t0
            if obj.get("usage"):
                final_line = obj
    total = time.time() - t0
    return ttft, total, final_line, chunks, answer

# ---------- main ----------
def main():
    used0, total_ram = sys_ram_gb()
    print(f"system RAM in use at start: {used0} GB / {total_ram} GB")
    # calibrate chars per token
    cal_text, cal_q, _ = make_prompt(24000, "CAL")
    ttft, total, fin, _chunks, _ans = stream_ask(cal_text, cal_q, 8)
    u = (fin or {}).get("usage", {})
    prompt_n = u.get("prompt_n") or u.get("prompt_tokens")
    ratio = len(cal_text) / max(prompt_n, 1)
    print(f"calibration: {len(cal_text)} chars -> {prompt_n} tokens => {ratio:.3f} chars/token")

    results = []
    for label, target in SIZES:
        tag = label.replace("K", "K").replace("M", "M")
        text, q, codes = make_prompt(int(target * ratio * 0.985), tag)
        s = Sampler(); s.start()
        ttft, total, fin, _chunks, answer = stream_ask(text, q, OUT_TOKENS)
        s.stop = True; s.join()
        u = (fin or {}).get("usage", {})
        t = u.get("timings", {}) or {}
        codes_ok = all(c in answer for c in codes)
        rec = {
            "label": label, "target_tokens": target,
            "prompt_tokens": u.get("prompt_n") or u.get("prompt_tokens"),
            "out_tokens": u.get("completion_n") or u.get("completion_tokens"),
            "ttft_s": round(ttft, 2) if ttft else None,
            "total_s": round(total, 2),
            "prefill_tok_s": t.get("prompt_per_second"),
            "decode_tok_s": t.get("predicted_per_second"),
            "vram_peak_mib": s.vram_peak,
            "ram_used_peak_gb": s.ram_peak,
            "engine_ws_peak_gb": s.ws_peak,
            "answer_head": answer[:400], "codes_ok": codes_ok,
        }
        results.append(rec)
        json.dump({"request_chars": len(text), "codes": codes, "usage": u, "answer": answer},
                  open(os.path.join(OUT_DIR, f"ctxscale_{label}_raw.json"), "w"))
        print(f"[{label}] prompt_tokens={rec['prompt_tokens']} ttft={rec['ttft_s']}s total={rec['total_s']}s "
              f"decode={rec['decode_tok_s']} tok/s prefill={rec['prefill_tok_s']} tok/s "
              f"vram_peak={rec['vram_peak_mib']}MiB ram_peak={rec['ram_used_peak_gb']}GB ws_peak={rec['engine_ws_peak_gb']}GB "
              f"codes_ok={codes_ok}")
        json.dump(results, open(os.path.join(OUT_DIR, "ctxscale_results.json"), "w"), indent=1)
    print("BENCH_DONE")

if __name__ == "__main__":
    main()
