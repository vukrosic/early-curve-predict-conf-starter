"""Collect every finished run with a training-loss trace (32 chunk means) from all starter packs.

Writes runs/curves.jsonl: one row per unique run with config, final validation loss and the trace.
Repeated-data runs, diverged runs and runs with fewer than 32 trace points are left out.
"""
import glob, json, math, os, sys, collections

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEEP = ("d", "layers", "heads", "ff_mult", "qk_norm", "zloss", "seq", "batch", "steps", "lr", "emb_lr",
        "head_lr", "wd", "sched", "warmup", "decay", "min_lr_frac", "momentum", "unique_tokens", "data")


def main():
    files = sorted(set(glob.glob(os.path.join(ROOT, "*-starter/runs/**/*.jsonl"), recursive=True)))
    files = [f for f in files if not f.startswith(PACK)]
    seen, out, why = set(), [], collections.Counter()
    src = collections.Counter()
    for f in files:
        for line in open(f):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if not isinstance(r, dict):
                continue
            tr = (r.get("diag") or {}).get("train_trace") if isinstance(r.get("diag"), dict) else None
            if not tr:
                continue
            c = r.get("config") or {}
            if len(tr) != 32:
                why["trace not 32 points"] += 1; continue
            vl = r.get("val_loss")
            if r.get("diverged") or vl is None or not math.isfinite(vl) or not all(math.isfinite(x) for x in tr):
                why["diverged"] += 1; continue
            if (r["diag"].get("steps_done") or 0) < c.get("steps", 0):
                why["stopped early"] += 1; continue
            if c.get("unique_tokens") or c.get("repeat") or c.get("epochs"):
                why["repeated data"] += 1; continue
            if c.get("steps", 0) < 64:
                why["under 64 steps"] += 1; continue
            if "fineweb" not in str(c.get("data", "fineweb")):
                why["other data"] += 1; continue
            key = (tuple((k, str(c.get(k))) for k in KEEP), round(vl, 4))
            if key in seen:
                why["duplicate"] += 1; continue
            seen.add(key)
            src[os.path.relpath(f, ROOT).split("/")[0]] += 1
            out.append(dict(src=os.path.relpath(f, ROOT), tag=r.get("tag"),
                            config={k: c.get(k) for k in KEEP}, params=r.get("params"),
                            val_loss=vl, train_loss=r.get("train_loss"), trace=tr))
    os.makedirs(os.path.join(PACK, "runs"), exist_ok=True)
    with open(os.path.join(PACK, "runs", "curves.jsonl"), "w") as g:
        for o in out:
            g.write(json.dumps(o) + "\n")
    print(len(out), "unique curves kept;", dict(why))
    print("by pack:", dict(src))
    sc = collections.Counter((o["config"]["sched"], o["config"]["steps"]) for o in out)
    print("by schedule, steps:", sorted(sc.items(), key=lambda x: (str(x[0][0]), x[0][1])))
    print("widths:", sorted(collections.Counter(o["config"]["d"] for o in out).items()))
    print("params range:", min(o["params"] for o in out), max(o["params"] for o in out))


if __name__ == "__main__":
    main()
