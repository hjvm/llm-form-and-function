"""Predicted vs empirical D×N overlap, own empirical bias; top row Zipf α=1 (paper), bottom row fitted OLS α.
Reads results/own_alpha/{humans_per_speaker,models_child_and_mother_sites}.csv."""
import sys, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ttest_rel
sys.path.insert(0, "src"); from determiner.analytical_metrics import jzs_bf01

R = "results/own_alpha/"
h = pd.read_csv(R + "humans_per_speaker.csv")
h = h[h.corpus.isin(["Manchester", "Providence, 2;0-3;0.10", "Yang's 6"])]
m = pd.read_csv(R + "models_child_and_mother_sites.csv")
STY = {"Manchester": ("#0072B2", "o"), "Providence, 2;0-3;0.10": ("#E69F00", "s"), "Yang's 6": ("#009E73", "^")}
ROWS = [("pred_a1", "p_a1", "Paper: Zipf α = 1, own bias"), ("pred_ols", "p_fit", "Fitted α (OLS), own bias")]
COLS = [("Children", "child"), ("Caretakers", "mother"), ("Models, child sites", "child"), ("Models, mother sites", "mother")]

def stats(e, p):
    t, pv = ttest_rel(e, p); return f"gap {np.mean(e - p):+.3f}, p {('<.001' if pv < .001 else f'{pv:.3f}')}, BF01 {jzs_bf01(t, len(e)):.2f}"

fig, ax = plt.subplots(2, 4, figsize=(16, 8.6), sharex=True, sharey=True)
for i, (pc, pcol, rlab) in enumerate(ROWS):
    for j, (title, sp) in enumerate(COLS):
        a = ax[i, j]; a.plot([0, .7], [0, .7], ls="--", c="0.5", lw=1, zorder=0)
        if j < 2:
            d = h[h.speaker == sp]
            for corp, (c, mk) in STY.items():
                g = d[d.corpus == corp]
                a.scatter(g[pc], g.emp, c=c, marker=mk, s=46, edgecolor="white", lw=.8, label=f"{corp} (n={len(g)})")
            txt = "\n".join(f"{k.split(',')[0]}: {stats(d[d.corpus == k].emp.values, d[d.corpus == k][pc].values)}" for k in STY)
            a.set_title(title, fontsize=12)
        else:
            d = m[m.sites == sp]; pm = "pred_fit" if pc == "pred_ols" else "pred_a1"
            ok = d[pcol] > .05
            a.scatter(d[pm][ok], d.emp[ok], s=42, c="#0072B2", edgecolor="white", lw=.8, label="passes (p > .05)")
            a.scatter(d[pm][~ok], d.emp[~ok], s=42, facecolor="none", edgecolor="0.45", lw=1, label="fails (p ≤ .05)")
            a.set_title(f"{title}: {ok.sum()}/{len(d)} pass", fontsize=12)
            txt = "one point per model\n(mean over 12 dyads)"
        a.text(.03, .97, txt, transform=a.transAxes, va="top", fontsize=7.5, color="0.25")
        a.set_xlim(0, .7); a.set_ylim(0, .7); a.set_aspect("equal"); a.grid(alpha=.25, lw=.5)
        for s in ("top", "right"): a.spines[s].set_visible(False)
        if j == 0: a.set_ylabel(f"{rlab}\n\nEmpirical overlap")
        if i == 1: a.set_xlabel("Predicted overlap")
        if i == 1 and j in (0, 2): a.legend(loc="lower right", fontsize=8, frameon=False)
fig.suptitle("D×N overlap: empirical vs predicted (dashed = identity; above the line = more overlap than predicted)", fontsize=13)
fig.tight_layout(); fig.savefig("figures/own_alpha/fitted_alpha_scatter.png", dpi=200)
