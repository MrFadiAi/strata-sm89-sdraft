"""Compare think tokens across baseline / ctrl / tl runs.

python analyze_ab.py
"""
import json

LOGS = {
    "baseline (prod muse)": r"D:/SynologyDrive/Ai/This_PC/scripts/tundra_attack/logs/coding_bench_muse.jsonl",
    "ctrl (upcast only)":   r"D:/SynologyDrive/Ai/This_PC/scripts/tundra_attack/logs/coding_bench_ctrl.jsonl",
    "tl (thinkingless)":    r"D:/SynologyDrive/Ai/This_PC/scripts/tundra_attack/logs/coding_bench_tl.jsonl",
}
TASKS = ["hexagon", "json", "cloth", "pathfinder"]


def load(path):
    out = {}
    try:
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            if d.get("task") in TASKS:
                out[d["task"]] = d
    except FileNotFoundError:
        pass
    return out


def main():
    runs = {name: load(p) for name, p in LOGS.items()}
    print(f"{'task':12} {'base_think':>10} {'ctrl_think':>10} {'tl_think':>9} {'tl vs ctrl':>10} {'tl vs base':>10}")
    sums = {"base": 0.0, "ctrl": 0.0, "tl": 0.0}
    for t in TASKS:
        b = runs["baseline (prod muse)"].get(t, {}).get("reasoning_tokens")
        c = runs["ctrl (upcast only)"].get(t, {}).get("reasoning_tokens")
        l = runs["tl (thinkingless)"].get(t, {}).get("reasoning_tokens")
        vsc = f"{(l-c)/c:+.1%}" if (l is not None and c) else "-"
        vsb = f"{(l-b)/b:+.1%}" if (l is not None and b) else "-"
        print(f"{t:12} {str(b):>10} {str(c):>10} {str(l):>9} {vsc:>10} {vsb:>10}")
        for k, v in (("base", b), ("ctrl", c), ("tl", l)):
            if v is not None:
                sums[k] += v
    if sums["ctrl"] and sums["tl"]:
        print(f"\nTOTAL  base={sums['base']:.0f}  ctrl={sums['ctrl']:.0f}  tl={sums['tl']:.0f}  "
              f"tl vs ctrl={sums['tl']/sums['ctrl']-1:+.1%}  tl vs base={sums['tl']/sums['base']-1:+.1%}")
    print()
    print(f"{'task':12} {'base_s':>8} {'ctrl_s':>8} {'tl_s':>8}   decode ctrl/tl (tok/s)")
    for t in TASKS:
        b = runs["baseline (prod muse)"].get(t, {}).get("total_s")
        c = runs["ctrl (upcast only)"].get(t, {})
        l = runs["tl (thinkingless)"].get(t, {})
        print(f"{t:12} {str(b):>8} {str(c.get('total_s')):>8} {str(l.get('total_s')):>8}   "
              f"{c.get('decode_tok_s','-')}/{l.get('decode_tok_s','-')}")


if __name__ == "__main__":
    main()
