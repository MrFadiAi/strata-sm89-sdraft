"""MATH-20 gate for the Strata sampled-drafting build (WSL build89, port 8090).
Same 20 ids, same prompt/grader/sampling (temp 1.0, top_p 0.95, top_k 64) as
muse_math20_gates.py / math20_basalt.py. top_k=64 also engages the sdraft path.
Answer reader: content, falling back to reasoning_content when content is empty.
Baseline: Strata serial t1.0 = 16/20 (Windows port); greedy t0 on this WSL base = 18/20.
"""
import json, sys, time, urllib.request
sys.path.insert(0, r"C:\AI\_work\bench2")
import grade

B = r"C:\AI\_work\bench2"
G = json.load(open(B + r"\results_glm.json"))
ids = sorted(G["math100"].keys(), key=int)[:20]
math_all = [json.loads(l) for l in open(r"C:\AI\_work\_downloads\bench2\math500.jsonl", encoding="utf-8").read().splitlines() if l.strip()]

def call_strata(prompt, max_tokens=12000):
    body = {"model": "muse-glimmer",
            "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 1.0, "top_p": 0.95, "top_k": 64, "stream": False}
    t0 = time.perf_counter()
    req = urllib.request.Request("http://127.0.0.1:8090/v1/chat/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    except urllib.error.HTTPError as e:
        print(f"HTTP {e.code} BODY: {e.read().decode()[:300]}", flush=True)
        raise
    wall = time.perf_counter() - t0
    m = d["choices"][0]["message"]
    txt = m.get("content") or ""
    if not txt.strip():
        txt = m.get("reasoning_content") or ""
    return txt, round(wall, 1), d.get("usage", {}).get("completion_tokens", 0)

out, ok_n = {}, 0
for k, i in enumerate(ids):
    t = math_all[int(i)]
    txt, wall, tok = call_strata(grade.MATH_PROMPT.format(problem=t["problem"]))
    ok, got = grade.math_correct(txt, t["answer"])
    out[i] = {"correct": ok, "got": got, "wall_s": wall, "tok": tok}
    ok_n += ok
    print(f"MATH {k+1}/20 {'OK' if ok else 'WRONG exp=' + t['answer']!r} ({ok_n}/{k+1}) wall={wall}s tok={tok}", flush=True)
json.dump(out, open(B + r"\results_math_strata_sdraft_t10.json", "w"), indent=1)
print(f"=== STRATA-SDRAFT t1.0: {ok_n}/20 ===", flush=True)
