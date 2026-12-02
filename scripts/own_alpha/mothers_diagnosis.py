"""Why the mothers fail under the fitted exponent (alpha = -OLS log-log slope, own bias), and the 49 models
scored at the mothers' sites under alpha = 1 and the fitted alpha. Run from the repo root."""
import sys, glob; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
from determiner.analytical_metrics import jzs_bf01
from baselines.common import counts_overlap

def p_rank(N, a): p = np.arange(1, N + 1, dtype=float) ** -a; return p / p.sum()
def eo(p, S, b): return 1 - (p * b + 1 - p) ** S - (p * (1 - b) + 1 - p) ** S + (1 - p) ** S
def ols(f): f = np.sort(f)[::-1]; return -np.polyfit(np.log(np.arange(1, len(f) + 1)), np.log(f), 1)[0]

man = pd.read_csv("results/site_inventory/manchester_det_noun_locations.csv").dropna(subset=["noun"])
BINS = [(1, 10), (11, 50), (51, 200), (201, 10 ** 6)]
rows = []
for (c, sp), g in man[man.speaker_type.isin(["child", "mother"])].groupby(["child_name", "speaker_type"]):
    k = g.groupby("noun").det.agg(f="size", t=lambda d: (d == "the").sum()).sort_values("f", ascending=False)
    f = k.f.values.astype(float); N, S = len(f), int(f.sum()); _, _, b, _ = counts_overlap(g.noun.values, (g.det == "the").values)
    a = ols(f); both = ((k.t > 0) & (k.t < k.f)).values; r = np.arange(1, N + 1)
    lr, lf = np.log(r), np.log(f)
    head = -np.polyfit(lr[:50], lf[:50], 1)[0]; tail = -np.polyfit(lr[50:], lf[50:], 1)[0]
    d = dict(child=c, speaker=sp, N=N, S=S, alpha_ols=a, slope_top50=head, slope_rest=tail, hapax=(f == 1).mean(), le2=(f <= 2).mean(),
             top10_obs=f[:10].sum() / S, top10_a1=p_rank(N, 1)[:10].sum(), top10_fit=p_rank(N, a)[:10].sum())
    e1, ef = eo(p_rank(N, 1), S, b), eo(p_rank(N, a), S, b)
    for lo, hi in BINS:  # share of ALL N types that overlap, contributed by each rank bin
        m = (r >= lo) & (r <= hi)
        d[f"emp_{lo}"] = both[m].sum() / N; d[f"a1_{lo}"] = e1[m].sum() / N; d[f"fit_{lo}"] = ef[m].sum() / N
    rows.append(d)
D = pd.DataFrame(rows); D.to_csv("results/own_alpha/mothers_diagnosis.csv", index=False)
pd.set_option("display.width", 250)
print(D.groupby("speaker")[["N", "S", "alpha_ols", "slope_top50", "slope_rest", "hapax", "le2", "top10_obs", "top10_a1", "top10_fit"]].mean().round(3).to_string())
print(D.groupby("speaker")[[f"{k}_{lo}" for lo, _ in BINS for k in ["emp", "a1", "fit"]]].mean().round(3).to_string())

# ---- models at mother sites
fc = {k: g.noun.value_counts().values for k, g in man.groupby(["child_name", "speaker_type"])}
res = []
for fpath in sorted(glob.glob("results/overlap/*/*/analytical_overlap_summary.csv")):
    d = pd.read_csv(fpath); name = f"{d.model_name.iloc[0]} [{d.model_type.iloc[0]}]"
    for sp in ["child", "mother"]:
        x = d[d.speaker == sp]
        pf = [eo(p_rank(n, ols(fc[(c, sp)])), s, bb).mean() for c, n, s, bb in zip(x.child_name, x.N, x.S, x.emp_bias)]
        t1, p1 = ttest_rel(x.empirical, x.naive_predicted); t2, p2 = ttest_rel(x.empirical, pf)
        res.append(dict(model=name, sites=sp, emp=x.empirical.mean(), pred_a1=x.naive_predicted.mean(), p_a1=p1, bf01_a1=jzs_bf01(t1, len(x)),
                        pred_fit=np.mean(pf), p_fit=p2, bf01_fit=jzs_bf01(t2, len(x))))
M = pd.DataFrame(res); M.to_csv("results/own_alpha/models_child_and_mother_sites.csv", index=False)
for sp, g in M.groupby("sites"):
    print(sp, "pass a1", (g.p_a1 > .05).sum(), "pass fit", (g.p_fit > .05).sum(), "| BF01>1 a1", (g.bf01_a1 > 1).sum(), "fit", (g.bf01_fit > 1).sum(),
          "| mean gap a1 %+.3f fit %+.3f" % ((g.emp - g.pred_a1).mean(), (g.emp - g.pred_fit).mean()))
w = M.pivot(index="model", columns="sites", values=["p_a1", "p_fit"])
for k in ["p_a1", "p_fit"]: print(k, "pass at both child and mother sites:", ((w[k].child > .05) & (w[k].mother > .05)).sum(), list(w[(w[k].child > .05) & (w[k].mother > .05)].index) if k == "p_fit" else "")
print(M[M.model.str.contains("ltg-bert-bnc|roberta-base \\[|t5-base \\[|gpt2 \\[")].round(3).to_string())
