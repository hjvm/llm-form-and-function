"""Pure-Zipf exponent per speaker by maximum likelihood with rank and frequency from independent halves
(Piantadosi 2014: per-noun binomial split, p = .5), truncated at the speaker's N noun types, averaged over K splits.
The exponent is plugged into Yang's closed form (own empirical bias, observed N and S) for children, caretakers and the
49 models (Manchester sites), compared with alpha = 1 and the OLS log-log slope. Run from the repo root."""
import sys, glob; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import ttest_rel
from determiner.analytical_metrics import jzs_bf01
from baselines.common import counts_overlap

K, rng = 20, np.random.default_rng(0)
def yang(N, S, b, a=1.0):
    p = np.arange(1, N + 1, dtype=float) ** -a; p /= p.sum()
    return float((1 - (p * b + 1 - p) ** S - (p * (1 - b) + 1 - p) ** S + (1 - p) ** S).mean())
def ols(f): f = np.sort(f)[::-1]; return -np.polyfit(np.log(np.arange(1, len(f) + 1)), np.log(f), 1)[0]
def mle(k):  # k[r-1] = tokens observed at rank r (ranks 1..N); multinomial log-lik of a Zipf truncated at N
    lr = np.log(np.arange(1, len(k) + 1)); A, S = (k * lr).sum(), k.sum()
    return minimize_scalar(lambda a: a * A + S * np.log(np.exp(-a * lr).sum()), bounds=(0.01, 4), method="bounded").x
def split_alpha(f):
    out = []
    for _ in range(K):
        ka = rng.binomial(f, .5); kb = f - ka                      # half A ranks, half B counts
        order = np.lexsort((rng.random(len(f)), -ka))              # rank by A count, ties (incl. zeros) at random
        out.append(mle(kb[order].astype(float)))
    return float(np.mean(out)), float(np.std(out))
assert abs(mle(np.round(1e6 * np.arange(1, 501.) ** -1.0)) - 1.0) < .01  # recovers a known exponent

man = pd.read_csv("results/site_inventory/manchester_det_noun_locations.csv").dropna(subset=["noun"])
man = man[man.speaker_type.isin(["child", "mother"])]
H, A = [], {}
for (c, sp), g in man.groupby(["child_name", "speaker_type"]):
    f = g.noun.value_counts().values; N, S = len(f), int(f.sum())
    emp, _, b, _ = counts_overlap(g.noun.values, (g.det == "the").values)
    a_s, a_sd = split_alpha(f); a_o = ols(f.astype(float)); A[(c, sp)] = dict(split=a_s, ols=a_o)
    H.append(dict(child=c, speaker=sp, N=N, S=S, bias=b, emp=emp, alpha_mle_same=mle(np.sort(f)[::-1].astype(float)),
                  alpha_split=a_s, alpha_split_sd=a_sd, alpha_ols=a_o,
                  pred_a1=yang(N, S, b), pred_split=yang(N, S, b, a_s), pred_ols=yang(N, S, b, a_o)))
H = pd.DataFrame(H); H.to_csv("results/own_alpha/split_half_humans.csv", index=False)

def test(e, p): t, pv = ttest_rel(e, p); return np.mean(e - p), pv, jzs_bf01(t, len(e))
rows = []
for sp, g in H.groupby("speaker"):
    for k in ["a1", "split", "ols"]:
        gap, p, bf = test(g.emp.values, g[f"pred_{k}"].values)
        rows.append(dict(group=f"Manchester {sp}", fit=k, alpha=1.0 if k == "a1" else g[f"alpha_{k}"].mean(),
                         pred=g[f"pred_{k}"].mean(), emp=g.emp.mean(), gap=gap, p=p, bf01=bf))
M = []
for fpath in sorted(glob.glob("results/overlap/*/*/analytical_overlap_summary.csv")):
    d = pd.read_csv(fpath); name = f"{d.model_name.iloc[0]} [{d.model_type.iloc[0]}]"
    for sp in ["child", "mother"]:
        x = d[d.speaker == sp]; r = dict(model=name, sites=sp, emp=x.empirical.mean())
        for k in ["a1", "split", "ols"]:
            pr = [yang(n, s, bb, 1.0 if k == "a1" else A[(c, sp)][k]) for c, n, s, bb in zip(x.child_name, x.N, x.S, x.emp_bias)]
            r[f"pred_{k}"] = np.mean(pr); _, r[f"p_{k}"], r[f"bf01_{k}"] = test(x.empirical.values, np.array(pr))
        M.append(r)
M = pd.DataFrame(M); M.to_csv("results/own_alpha/split_half_models.csv", index=False)
for sp, g in M.groupby("sites"):
    for k in ["a1", "split", "ols"]:
        rows.append(dict(group=f"Models, {sp} sites", fit=k, pred=g[f"pred_{k}"].mean(), emp=g.emp.mean(),
                         n_pass=int((g[f"p_{k}"] > .05).sum()), n_bf01_gt1=int((g[f"bf01_{k}"] > 1).sum()), n=len(g)))
T = pd.DataFrame(rows); T.to_csv("results/own_alpha/split_half_tests.csv", index=False)
pd.set_option("display.width", 200); print(T.round(3).to_string())
print(H.groupby("speaker")[["alpha_mle_same", "alpha_split", "alpha_split_sd", "alpha_ols"]].agg(["mean", "min", "max"]).round(3).to_string())
