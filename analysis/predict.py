"""Predict each run's final validation loss from the first 10-80% (headline: 20%) of its training-loss trace.

Input: runs/curves.jsonl (reused traces, from collect_curves.py) and runs/new.jsonl (new runs).
Each trace is 32 chunk means of the training loss, chunk j covering steps [j*T/32, (j+1)*T/32).

Predictors (all fitted per run on the prefix only):
  last      the mean training loss of the last chunk in the prefix (what successive halving uses)
  power     L(t) = E + A * t^-a in steps, extrapolated to the last step
  tissue    Tissue et al. 2024: L(s) = L0 + A * S1^-a - C * S2, S1 = lr area, S2 = annealing area,
            all four parameters fitted on the prefix (C >= 0)
  tissue_ref  same form, but C is the median C from full-curve fits of other runs with the same schedule
            and length and a different width (as if a few reference runs were trained to the end)
  collapse  current loss times the median ratio (final loss / loss at the same share) of those same
            reference runs, the shape-collapse idea of Bergsma et al. 2025

Target of the error: the mean training loss over the last 1/32 of the run (truth_train), the same
measurement as the prefix. Ranking uses the final validation loss (truth).
Writes runs/predictions.jsonl (one row per run and prefix) and runs/summary.json.
"""
import json, math, os, sys, collections
import numpy as np

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRACS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8)
ALPHAS = np.concatenate([np.linspace(0.02, 0.5, 25), np.linspace(0.55, 3.0, 25)])
LAM = 0.999   # Tissue et al. momentum factor for the annealing area


def lr_mult(step, c):
    T = c["steps"]
    w = int(round((c.get("warmup") if c.get("warmup") is not None else 0.05) * T))
    mlf = c.get("min_lr_frac") or 0.0
    if step < w:
        return (step + 1) / w
    s = c.get("sched", "cos")
    if s == "const":
        return 1.0
    if s == "cos":
        p = (step - w) / max(1, T - w)
        return mlf + (1 - mlf) * 0.5 * (1 + math.cos(math.pi * p))
    d0 = T - int(round((c.get("decay") if c.get("decay") is not None else 0.2) * T))
    if step < d0:
        return 1.0
    return 1.0 - (1.0 - mlf) * (step - d0 + 1) / max(1, T - d0)


def sched_name(c):
    s = c.get("sched", "cos")
    if s == "wsd":
        return "linear" if (c.get("decay") or 0.2) >= 0.99 else "wsd"
    return s


def areas(c):
    """Per-step S1 (lr area) and S2 (annealing area), in units of whole runs (divided by T)."""
    T = c["steps"]
    eta = np.array([lr_mult(i, c) for i in range(T)])
    S1 = np.cumsum(eta) / T
    d = np.concatenate([[0.0], eta[:-1] - eta[1:]])   # eta_{k-1} - eta_k
    w = int(round((c.get("warmup") if c.get("warmup") is not None else 0.05) * T))
    d[:w + 1] = 0.0   # Tissue et al. leave warmup out of the annealing area
    m = np.zeros(T)
    acc = 0.0
    for i in range(T):
        acc = acc * LAM + d[i]
        m[i] = acc
    S2 = np.cumsum(m) / T
    return S1, S2


def chunk_mean(x, T):
    return np.array([x[idx].mean() for idx in np.array_split(np.arange(T), 32)])


def _ls(X, y):
    """Batched least squares: X (k, n, p), y (n,) -> coefficients (k, p) and residual sums (k,)."""
    XtX = np.einsum("kni,knj->kij", X, X) + 1e-12 * np.eye(X.shape[2])
    Xty = np.einsum("kni,n->ki", X, y)
    b = np.linalg.solve(XtX, Xty[..., None])[..., 0]
    r = ((np.einsum("knp,kp->kn", X, b) - y) ** 2).sum(1)
    return b, r


def _fit(cols, y, nonneg):
    """Least squares over every alpha at once, with sign constraints by trying each active set.

    cols: list of (k, n) arrays (one row per alpha). Returns coefficient array (k, p) of the best
    feasible active set per alpha and its residual sum (k,).
    """
    k, p = cols[0].shape[0], len(cols)
    best_b, best_r = np.zeros((k, p)), np.full(k, np.inf)
    for mask in range(1 << p):
        keep = [j for j in range(p) if not (mask >> j) & 1]
        if not keep or any(j not in keep for j in range(p) if not nonneg[j]):
            continue
        X = np.stack([cols[j] for j in keep], 2)
        b, r = _ls(X, y)
        full = np.zeros((k, p))
        full[:, keep] = b
        ok = np.all(full[:, [j for j in range(p) if nonneg[j]]] >= -1e-12, 1) if any(nonneg) else np.ones(k, bool)
        upd = ok & (r < best_r)
        best_b[upd], best_r[upd] = full[upd], r[upd]
    return best_b, best_r


def fit_power(t, y, t_end):
    A = ALPHAS[:, None]
    cols = [np.ones((len(ALPHAS), len(t))), t[None, :] ** -A]
    b, r = _fit(cols, y, [False, True])
    i = int(np.argmin(r))
    return float(b[i, 0] + b[i, 1] * t_end ** -ALPHAS[i])


def fit_tissue(S1c, S2c, y, S1e, S2e, C=None):
    A = ALPHAS[:, None]
    k = len(ALPHAS)
    one = np.ones((k, len(S1c)))
    pw = S1c[None, :] ** -A
    if C is None:
        b, r = _fit([one, pw, np.tile(-S2c, (k, 1))], y, [False, True, True])
    else:
        b, r = _fit([one, pw], y + C * S2c, [False, True])
    i = int(np.argmin(r))
    c = b[i, 2] if C is None else C
    return float(b[i, 0] + b[i, 1] * S1e ** -ALPHAS[i] - c * S2e), float(c)


def load():
    rows = []
    for name in ("curves.jsonl", "new.jsonl"):
        p = os.path.join(PACK, "runs", name)
        if not os.path.exists(p):
            continue
        for line in open(p):
            r = json.loads(line)
            if "trace" not in r:
                if r.get("diverged") or "diag" not in r:
                    continue
                r = dict(src="new", tag=r["tag"], config=r["config"], params=r["params"],
                         val_loss=r["val_loss"], trace=r["diag"]["train_trace"])
            if len(r["trace"]) != 32 or (r.get("params") or 0) > 20_000_000:
                continue
            rows.append(r)
    return rows


def group_key(c):
    return (sched_name(c), c["steps"], c.get("layers"), c.get("heads"), c.get("seq"), c.get("batch"),
            c.get("qk_norm"), c.get("zloss"), c.get("wd"))


def main():
    rows = load()
    for r in rows:
        c = r["config"]
        T = c["steps"]
        S1, S2 = areas(c)
        r["_S1c"], r["_S2c"] = chunk_mean(S1, T), chunk_mean(S2, T)
        r["_t"] = chunk_mean(np.arange(1, T + 1, dtype=float), T)
        # target point: the last chunk (mean training loss over the last 1/32 of the run)
        r["_S1e"], r["_S2e"], r["_te"] = r["_S1c"][-1], r["_S2c"][-1], r["_t"][-1]
        y = np.array(r["trace"])
        # full-curve Tissue fit, for the reference C
        r["_C_full"] = fit_tissue(r["_S1c"], r["_S2c"], y, r["_S1e"], r["_S2e"])[1]
    # reference runs: same schedule and length, another width (fallback: same schedule, any length, another width)
    byg = collections.defaultdict(list)
    bys = collections.defaultdict(list)
    for r in rows:
        byg[(sched_name(r["config"]), r["config"]["steps"])].append(r)
        bys[sched_name(r["config"])].append(r)

    def refs(r):
        c = r["config"]
        o = [x for x in byg[(sched_name(c), c["steps"])] if x["config"]["d"] != c["d"]]
        return o or [x for x in bys[sched_name(c)] if x["config"]["d"] != c["d"]]

    out = []
    for r in rows:
        c = r["config"]
        y = np.array(r["trace"])
        R = refs(r)
        Cref = float(np.median([o["_C_full"] for o in R]))
        for f in FRACS:
            n = int(round(f * 32))
            yy = y[:n]
            ratio = float(np.median([o["trace"][-1] / o["trace"][n - 1] for o in R]))
            pred = dict(last=float(yy[-1]),
                        power=fit_power(r["_t"][:n], yy, r["_te"]),
                        tissue=fit_tissue(r["_S1c"][:n], r["_S2c"][:n], yy, r["_S1e"], r["_S2e"])[0],
                        tissue_ref=fit_tissue(r["_S1c"][:n], r["_S2c"][:n], yy, r["_S1e"], r["_S2e"], C=Cref)[0],
                        collapse=float(yy[-1] * ratio))
            out.append(dict(tag=r["tag"], src=r["src"], sched=sched_name(c), steps=c["steps"], d=c["d"],
                            lr=c["lr"], params=r["params"], group=list(map(str, group_key(c))) + ["new" if r["src"] == "new" else "reused"], frac=f,
                            truth=r["val_loss"], truth_train=r["trace"][-1], pred={k: round(v, 5) for k, v in pred.items()},
                            C_full=round(r["_C_full"], 5), C_ref=round(Cref, 5),
                            smooth=bool((y - np.minimum.accumulate(y)).max() <= 0.3)))
    with open(os.path.join(PACK, "runs", "predictions.jsonl"), "w") as g:
        for o in out:
            g.write(json.dumps(o) + "\n")
    print(len(rows), "runs,", len(out), "predictions")


if __name__ == "__main__":
    main()
