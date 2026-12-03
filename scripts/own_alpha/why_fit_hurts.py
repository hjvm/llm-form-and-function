"""Why fitting α hurts the mothers: compare α fits (OLS, MLE, OLS on top-50 head) with the α that zeroes the gap,
and a plug-in prediction using the speaker's observed noun proportions (no Zipf at all). Manchester."""
import sys; sys.path.insert(0, "src"); import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.stats import ttest_rel
from scipy.optimize import minimize_scalar
from baselines.common import counts_overlap
def fit_alpha(f):  # MLE, as in own_alpha_dxn.py
    lr = np.log(np.arange(1, len(f) + 1)); S = f.sum(); A = (f * lr).sum()
    return minimize_scalar(lambda a: a * A + S * np.log(np.exp(-a * lr).sum()), bounds=(0.01, 4), method="bounded").x
def ols_alpha(f): return -np.polyfit(np.log(np.arange(1, len(f) + 1)), np.log(f), 1)[0]
def yang(N, S, b, a=1.0):
    p = np.arange(1, N + 1, dtype=float) ** -a; p /= p.sum(); return eo(p, S, b)

def eo(p, S, b): return float((1 - (p*b + 1 - p)**S - (p*(1-b) + 1 - p)**S + (1 - p)**S).mean())
sites = pd.read_csv("results/site_inventory/manchester_det_noun_locations.csv").dropna(subset=["noun"])
sites = sites[sites.speaker_type.isin(["child", "mother"])]
rows = []
for (c, sp), g in sites.groupby(["child_name", "speaker_type"]):
    emp, _, b, _ = counts_overlap(g.noun.values, (g.det == "the").values)
    f = np.sort(g.noun.value_counts().values.astype(float))[::-1]; N, S = len(f), f.sum()
    a_ols, a_mle = ols_alpha(f), fit_alpha(f)
    a_head = -np.polyfit(np.log(np.arange(1, 51)), np.log(f[:50]), 1)[0]
    try: a_star = brentq(lambda a: yang(N, S, b, a) - emp, 0.05, 3)
    except ValueError: a_star = np.nan
    rows.append(dict(child=c, speaker=sp, N=N, S=S, bias=b, emp=emp, a_ols=a_ols, a_mle=a_mle, a_head=a_head, a_star=a_star,
                     pred_a1=yang(N, S, b), pred_ols=yang(N, S, b, a_ols), pred_mle=yang(N, S, b, a_mle),
                     pred_head=yang(N, S, b, a_head), pred_plugin=eo(f / S, S, b)))
d = pd.DataFrame(rows); d.to_csv("results/own_alpha/why_fit_hurts.csv", index=False)
for sp, g in d.groupby("speaker"):
    print(f"\n{sp}: emp {g.emp.mean():.3f}  α: ols {g.a_ols.mean():.2f} mle {g.a_mle.mean():.2f} head {g.a_head.mean():.2f} star {g.a_star.mean():.2f} (range {g.a_star.min():.2f}-{g.a_star.max():.2f})")
    for k in ["pred_a1", "pred_ols", "pred_mle", "pred_head", "pred_plugin"]:
        t, p = ttest_rel(g.emp, g[k]); print(f"  {k:12s} {g[k].mean():.3f} gap {(g.emp-g[k]).mean():+.3f} p {p:.3g}")
