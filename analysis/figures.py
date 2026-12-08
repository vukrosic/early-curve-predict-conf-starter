"""Figures from runs/summary.json (reused cosine runs), runs/summary_new.json (new 4-schedule grid)
and the traces (predict.load).

fig1.png  main result: (a) one constant-rate sweep, (b) share of rate sweeps whose early leader used a
          too-high rate, by schedule and prefix share, (c) error of the predicted final loss by method
fig2.png  ranking: regret of the picked setting against prefix share, wide reused sweeps and new grid
fig3.png  value error by model width on the reused runs
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PACK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PACK, "analysis"))
NAMES = {"last": "current loss (no fit)", "power": "power law in steps",
         "tissue_ref": "Tissue et al. form", "collapse": "reference ratio"}
COL = {"last": "#222222", "power": "#1f77b4", "tissue_ref": "#d62728", "collapse": "#2ca02c"}
SCH = ("const", "wsd", "linear", "cos")
SLAB = {"const": "constant", "wsd": "WSD (decay in last 20%)", "linear": "linear decay", "cos": "cosine"}
SCOL = {"const": "#d62728", "wsd": "#ff7f0e", "linear": "#2ca02c", "cos": "#1f77b4"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    return json.load(open(os.path.join(PACK, "runs", name)))


def fracs(S, key):
    return sorted(S[key], key=float)


def fig1():
    import predict as P
    A, N = load("summary.json"), load("summary_new.json")
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.35), gridspec_kw=dict(width_ratios=[1.05, 1, 1]))
    # (a) constant-rate sweep, width 32, 200 steps
    rows = [r for r in P.load() if r["src"] == "new" and r["config"]["steps"] == 200 and r["config"]["d"] == 32
            and P.sched_name(r["config"]) == "const"]
    rows = sorted(rows, key=lambda r: r["config"]["lr"])
    best = min(rows, key=lambda r: r["val_loss"])
    yb = np.array(best["trace"])
    cm = plt.cm.viridis(np.linspace(0, 0.85, len(rows)))
    x = (np.arange(32) + 0.5) / 32
    for r, col in zip(rows, cm):
        y = np.array(r["trace"]) - yb
        lab = f"rate {r['config']['lr']}" + (" (best at end)" if r is best else "")
        ax[0].plot(x, y, color=col, lw=1.2, label=lab)
        ax[0].plot(x[5], y[5], "o", color=col, ms=3)
    ax[0].axvline(x[5], color="#888", lw=0.6, ls=":")
    ax[0].axhline(0, color="#888", lw=0.5)
    ax[0].set_ylim(-0.25, 0.25)
    ax[0].set_xlabel("share of the run")
    ax[0].set_ylabel("training loss minus best run's")
    ax[0].set_title("(a) constant rate, width 32", fontsize=8)
    ax[0].legend(frameon=False, fontsize=6, loc="lower right")
    # (b) share of rate sweeps whose leader has a too-high rate, current loss, by schedule
    for s in SCH:
        fr = fracs(N, "overshoot_by_sched")
        v = [N["overshoot_by_sched"][f][s]["last"]["share_high"] for f in fr]
        ax[1].plot([100 * float(f) for f in fr], v, "o-", ms=3, color=SCOL[s], label=SLAB[s])
    fr = fracs(A, "overshoot_by_sched")
    ax[1].plot([100 * float(f) for f in fr], [A["overshoot_by_sched"][f]["cos"]["last"]["share_high"] for f in fr],
               "s--", ms=2.5, color=SCOL["cos"], alpha=0.6, label="cosine, reused sweeps")
    ax[1].set_xlabel("share of the run seen (%)")
    ax[1].set_ylabel("share of sweeps, leader rate too high")
    ax[1].set_ylim(-0.03, 1.03)
    ax[1].set_title("(b) picking the rate by current loss", fontsize=8)
    ax[1].legend(frameon=False, fontsize=6)
    # (c) value error by method against prefix share, new grid
    fr = fracs(N, "by_frac")
    for m in NAMES:
        ax[2].plot([100 * float(f) for f in fr], [N["by_frac"][f][m]["mae"] for f in fr], "o-", ms=3, color=COL[m], label=NAMES[m])
    ax[2].set_yscale("log")
    ax[2].set_xlabel("share of the run seen (%)")
    ax[2].set_ylabel("median |predicted - final| loss")
    ax[2].set_title("(c) predicting the final loss", fontsize=8)
    ax[2].legend(frameon=False, fontsize=6)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(PACK, "figs", "fig1.png"), dpi=200)


def fig2():
    A, N = load("summary.json"), load("summary_new.json")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3))
    fr = fracs(A, "rank_by_frac")
    for m in NAMES:
        ax[0].plot([100 * float(f) for f in fr], [A["rank_by_frac"][f][m]["regret"] for f in fr], "o-", ms=3, color=COL[m], label=NAMES[m])
    ax[0].set_title("(a) reused cosine sweeps (rate and width vary)", fontsize=8)
    ax[0].set_ylabel("median regret of the picked setting")
    ax[0].legend(frameon=False, fontsize=6)
    w = 0.2
    for i, m in enumerate(NAMES):
        xs = np.arange(len(SCH)) + (i - 1.5) * w
        ax[1].bar(xs, [N["rank_lr_by_sched"]["0.2"][s][m]["regret_mean"] for s in SCH], w, color=COL[m])
    ax[1].set_xticks(range(len(SCH)))
    ax[1].set_xticklabels([SLAB[s].split(" (")[0] for s in SCH])
    ax[1].set_ylabel("mean regret, 20% seen")
    ax[1].set_title("(b) new grid, rate sweeps at fixed width", fontsize=8)
    ax[0].set_xlabel("share of the run seen (%)")
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(PACK, "figs", "fig2.png"), dpi=200)


def fig3():
    A = load("summary.json")
    W = sorted(A["by_width"]["0.2"], key=int)
    W = [w for w in W if A["by_width"]["0.2"][w]["n"] >= 30]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for m in NAMES:
        ax.plot([int(w) for w in W], [A["by_width"]["0.2"][w][m]["mae"] for w in W], "o-", ms=3, color=COL[m], label=NAMES[m])
    ax.set_xscale("log", base=2)
    ax.set_xticks([16, 32, 64, 128, 256, 512]); ax.set_xticklabels(["16", "32", "64", "128", "256", "512"])
    ax.set_xlabel("model width")
    ax.set_ylabel("median error of final loss, 20% seen")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(PACK, "figs", "fig3.png"), dpi=200)


if __name__ == "__main__":
    fig1(); fig2(); fig3()
    print("wrote figs/fig1.png fig2.png fig3.png")
