"""For each learning-rate sweep of the new grid (same length and width): the rate leading at a 20% prefix
(current loss) and the rate with the lowest final validation loss, per schedule. Writes runs/leaders.json."""
import json, os, collections, math
import numpy as np

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = [json.loads(l) for l in open(os.path.join(PACK, "runs", "predictions.jsonl"))]
P = [p for p in P if p["src"] == "new" and p["frac"] == 0.2]
g = collections.defaultdict(list)
for p in P:
    g[(p["steps"], p["d"], p["sched"])].append(p)
rows = []
for (T, d, s), v in sorted(g.items()):
    if len({p["lr"] for p in v}) < 4:
        continue
    rows.append(dict(steps=T, d=d, sched=s, n=len(v), leader=min(v, key=lambda p: p["pred"]["last"])["lr"],
                     best=min(v, key=lambda p: p["truth"])["lr"]))
by = {(r["steps"], r["d"], r["sched"]): r for r in rows}
out = dict(rows=rows, vs_const={})
for s in ("wsd", "linear", "cos"):
    lead, best = [], []
    for (T, d, ss), r in by.items():
        c = by.get((T, d, "const"))
        if ss == s and c:
            lead.append(math.log2(r["leader"] / c["leader"])); best.append(math.log2(r["best"] / c["best"]))
    out["vs_const"][s] = dict(n=len(lead), leader_log2_median=float(np.median(lead)), best_log2_median=float(np.median(best)),
                              leader_same_share=round(float(np.mean(np.array(lead) == 0)), 2))
json.dump(out, open(os.path.join(PACK, "runs", "leaders.json"), "w"), indent=1)
for k, v in out["vs_const"].items():
    print(k, v)
