"""Score the predictions in runs/predictions.jsonl.

Error: median absolute error and median signed error (prediction - truth) of the final validation loss.
Ranking: inside each sweep (same schedule, length, depth, heads, window, batch, QK-norm, z-loss, wd;
learning rate and width vary) with at least 5 runs, Spearman correlation between predicted and true
final loss, and regret = true loss of the run the predictor picks minus the true best loss.
Writes runs/summary.json and prints tables.
"""
import json, os, collections
import numpy as np

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METHODS = ("last", "power", "tissue", "tissue_ref", "collapse")


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def err_stats(rs):
    out = {}
    for m in METHODS:
        e = np.array([r["pred"][m] - r["truth_train"] for r in rs])
        out[m] = dict(mae=round(float(np.median(np.abs(e))), 4), bias=round(float(np.median(e)), 4))
    return out


def rank_stats(rs, min_n=5, by_width=False):
    groups = collections.defaultdict(list)
    for r in rs:
        groups[tuple(r["group"]) + ((r["d"],) if by_width else ())].append(r)
    groups = {k: v for k, v in groups.items() if len(v) >= min_n}
    out = dict(n_sweeps=len(groups), n_runs=sum(len(v) for v in groups.values()))
    for m in METHODS:
        rho, reg, hit = [], [], []
        for v in groups.values():
            t = np.array([r["truth"] for r in v])
            p = np.array([r["pred"][m] for r in v])
            s = spearman(p, t)
            if s == s:
                rho.append(s)
            reg.append(float(t[np.argmin(p)] - t.min()))
            hit.append(float(np.argmin(p) == np.argmin(t)))
        out[m] = dict(spearman=round(float(np.median(rho)), 3) if rho else None,
                      regret=round(float(np.median(reg)), 4), regret_mean=round(float(np.mean(reg)), 4),
                      top1=round(float(np.mean(hit)), 3))
    return out


def overshoot_stats(rs, min_n=4):
    """Inside each learning-rate sweep (fixed width), log2(rate the method ranks first / rate with the lowest
    final validation loss). Positive = the method picks a rate that is too high. 'interior' keeps only sweeps
    whose true best rate is neither the smallest nor the largest rate swept."""
    groups = collections.defaultdict(list)
    for r in rs:
        groups[tuple(r["group"]) + (r["d"],)].append(r)
    out = {}
    for m in METHODS:
        allv, inner = [], []
        for v in groups.values():
            if len(v) < min_n or len({r["lr"] for r in v}) < min_n:
                continue
            t = np.array([r["truth"] for r in v]); p = np.array([r["pred"][m] for r in v])
            lrs = np.array([r["lr"] for r in v])
            x = float(np.log2(lrs[np.argmin(p)] / lrs[np.argmin(t)]))
            allv.append(x)
            if lrs.min() < lrs[np.argmin(t)] < lrs.max():
                inner.append(x)
        out[m] = dict(n=len(allv), median=round(float(np.median(allv)), 2) if allv else None,
                      mean=round(float(np.mean(allv)), 2) if allv else None,
                      share_high=round(float(np.mean(np.array(allv) > 0)), 2) if allv else None,
                      n_interior=len(inner), share_high_interior=round(float(np.mean(np.array(inner) > 0)), 2) if inner else None, median_interior=round(float(np.median(inner)), 2) if inner else None,
                      mean_interior=round(float(np.mean(inner)), 2) if inner else None)
    return out


def main():
    import sys
    P = [json.loads(l) for l in open(os.path.join(PACK, "runs", "predictions.jsonl"))]
    out = "summary.json"
    if "--smooth" in sys.argv:
        P = [p for p in P if p["smooth"]]
        out = "summary_smooth.json"
    if "--new" in sys.argv:          # the matched new grid: 4 schedules x same widths and rates
        P = [p for p in P if p["src"] == "new"]
        out = "summary_new.json"
    elif "--reused" in sys.argv:     # the reused cosine sweeps from other packs
        P = [p for p in P if p["src"] != "new"]
    S = dict(n_runs=len({(p["tag"], p["src"]) for p in P}), by_frac={}, by_sched={}, by_steps={}, by_width={},
             rank_by_frac={}, rank_by_sched={}, rank_by_steps={})
    FR = sorted({p["frac"] for p in P})
    for f in FR:
        rs = [p for p in P if p["frac"] == f]
        S["by_frac"][str(f)] = dict(n=len(rs), **err_stats(rs))
        S["rank_by_frac"][str(f)] = rank_stats(rs)
        S.setdefault("rank_lr_by_frac", {})[str(f)] = rank_stats(rs, min_n=4, by_width=True)
        S.setdefault("rank_lr_by_sched", {})[str(f)] = {s: rank_stats(v, min_n=4, by_width=True) for s, v in _split(rs, "sched").items()}
        S["by_sched"][str(f)] = {s: dict(n=len(v), **err_stats(v)) for s, v in _split(rs, "sched").items()}
        S["rank_by_sched"][str(f)] = {s: rank_stats(v) for s, v in _split(rs, "sched").items()}
        S.setdefault("overshoot_by_sched", {})[str(f)] = {s: overshoot_stats(v) for s, v in _split(rs, "sched").items()}
        S.setdefault("overshoot_by_steps", {})[str(f)] = {str(s): overshoot_stats(v) for s, v in _split(rs, "steps").items()}
        S["by_steps"][str(f)] = {str(s): dict(n=len(v), **err_stats(v)) for s, v in _split(rs, "steps").items()}
        S["rank_by_steps"][str(f)] = {str(s): rank_stats(v) for s, v in _split(rs, "steps").items()}
        S["by_width"][str(f)] = {str(s): dict(n=len(v), **err_stats(v)) for s, v in _split(rs, "d").items()}
    json.dump(S, open(os.path.join(PACK, "runs", out), "w"), indent=1)
    for f in ("0.1", "0.2", "0.4"):
        if "--quiet" in sys.argv: break
        print(f"== prefix {f}: error (MAE / median bias)  n={S['by_frac'][f]['n']}")
        _row("all", S["by_frac"][f])
        for s, v in S["by_sched"][f].items():
            _row(s, v)
        for s, v in sorted(S["by_steps"][f].items(), key=lambda x: int(x[0])):
            _row(f"T{s}", v)
        print(f"   ranking (median Spearman / median regret / top-1)")
        for k, v in [("all", S["rank_by_frac"][f])] + list(S["rank_by_sched"][f].items()) + [("lr-only " + a, b) for a, b in S["rank_lr_by_sched"][f].items()]:
            if v["n_sweeps"]:
                print(f"   {k:10s} sweeps={v['n_sweeps']:3d} runs={v['n_runs']:4d} " + "  ".join(
                    f"{m}={v[m]['spearman']}/{v[m]['regret']}/{v[m]['top1']}" for m in METHODS))
        print("   lr overshoot log2 (median / mean / share too high / interior median, n)")
        for k, v in S["overshoot_by_sched"][f].items():
            print(f"   {k:10s} " + "  ".join(f"{m}={v[m]['median']}/{v[m]['mean']}/{v[m]['share_high']}/{v[m]['median_interior']},{v[m]['n']}" for m in ("last", "power", "tissue_ref", "collapse")))


def _split(rs, key):
    d = collections.defaultdict(list)
    for r in rs:
        d[r[key]].append(r)
    return dict(sorted(d.items(), key=lambda x: str(x[0])))


def _row(name, v):
    print(f"   {name:10s} n={v['n']:5d} " + "  ".join(f"{m}={v[m]['mae']:.3f}/{v[m]['bias']:+.3f}" for m in METHODS))


if __name__ == "__main__":
    main()
