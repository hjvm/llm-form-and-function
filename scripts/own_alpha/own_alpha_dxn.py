"""D×N test with a self-referential prediction: Yang's (2013) expected overlap with each speaker's own bias b
AND each speaker's own fitted Zipf exponent alpha, p_r = r^-alpha / H_{N,alpha}, instead of alpha = 1.

alpha fit: maximum likelihood for a discrete power law over ranks 1..N (the speaker's N attested noun types):
each of the S tokens falls on rank r with probability r^-alpha / H_{N,alpha}; the observed counts sorted in
descending order give the rank of each type. log L = -alpha * sum_r f_r log r - S log H_{N,alpha}.
Models and coins do not choose nouns (sites are the child's), so their alpha is the child's; the memory model
draws its own nouns, so alpha is fitted to each draw.
Columns: emp; pred_a1 (the paper, alpha = 1); pred_own (MLE alpha); pred_ols (alpha = minus the OLS log-log
rank-frequency slope, the conventional fit, as robustness); C_own_bias (nouns held at their
observed counts, own b: mean over nouns of 1 - b^f - (1-b)^f). Paired t across speakers + JZS BF01 (r = .707).
Run from the repo root."""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, glob, os
from scipy.optimize import minimize_scalar
from scipy.stats import ttest_rel
from determiner.analytical_metrics import jzs_bf01
from baselines.common import Scorer, load_sites, conditional_overlap, counts_overlap
from baselines.memory import adult_pool

OUT = "results/own_alpha"; os.makedirs(OUT, exist_ok=True)

def fit_alpha(f):
    f = np.sort(np.asarray(f, float))[::-1]; lr = np.log(np.arange(1, len(f) + 1)); S = f.sum(); A = (f * lr).sum()
    nll = lambda a: a * A + S * np.log(np.exp(-a * lr).sum())
    return minimize_scalar(nll, bounds=(0.01, 4), method="bounded").x

def ols_alpha(f):
    f = np.sort(np.asarray(f, float))[::-1]; return -np.polyfit(np.log(np.arange(1, len(f) + 1)), np.log(f), 1)[0]

def yang(N, S, b, a=1.0):
    p = np.arange(1, N + 1, dtype=float) ** -a; p /= p.sum()
    return float((1 - (p * b + 1 - p) ** S - (p * (1 - b) + 1 - p) ** S + (1 - p) ** S).mean())

def score(f, emp, b):
    """f: the speaker's noun counts; emp, b: empirical overlap and bias (realised or analytical)."""
    N, S, a = len(f), int(round(np.sum(f))), fit_alpha(f)
    return dict(N=N, S=S, alpha=a, bias=b, emp=emp, pred_a1=yang(N, S, b), pred_own=yang(N, S, b, a),
                alpha_ols=ols_alpha(f), pred_ols=yang(N, S, b, ols_alpha(f)), C_own_bias=conditional_overlap(f, np.full(N, b)))

def test(g, label, **kw):
    r = dict(group=label, n=len(g), alpha=g.alpha.mean(), bias=g.bias.mean(), emp=g.emp.mean(), **kw)
    for c in ["pred_a1", "pred_own", "pred_ols", "C_own_bias"]:
        t, p = ttest_rel(g.emp, g[c])
        r.update({c: g[c].mean(), f"gap_{c}": (g.emp - g[c]).mean(), f"p_{c}": p, f"bf01_{c}": jzs_bf01(t, len(g)),
                  f"over_{c}": f"{int((g.emp > g[c]).sum())}/{len(g)}"})
    return r

# ---------------- humans
age = lambda fn: (lambda s: int(s[:2]) * 12 + int(s[2:4]) + int(s[4:6]) / 30)(str(fn).split("/")[-1][:6].zfill(6))
man = pd.read_csv("results/site_inventory/manchester_det_noun_locations.csv").dropna(subset=["noun"])
prov = pd.read_csv("results/baselines/all_children/tpr6_det_noun_locations.csv.gz").dropna(subset=["noun"])
prov = prov[prov.child_name != "lara"]; prov["age"] = prov.filename.map(age)
HI = man.filename.map(age).max()  # Manchester's oldest session, 3;0.10
sets = {"Manchester": man, "Providence, all ages": prov, "Providence, 2;0-3;0.10": prov[(prov.age >= 24) & (prov.age <= HI + 1e-9)]}
H = []
for corpus, inv in sets.items():
    for (c, sp), g in inv[inv.speaker_type.isin(["child", "mother"])].groupby(["child_name", "speaker_type"]):
        emp, _, b, _ = counts_overlap(g.noun.values, (g.det == "the").values)
        H.append(dict(corpus=corpus, child_name=c, speaker=sp, **score(g.noun.value_counts().values, emp, b)))
H = pd.DataFrame(H); H.to_csv(f"{OUT}/humans_per_speaker.csv", index=False)
rows = [test(g, f"{corpus} {'children' if sp == 'child' else 'mothers'}", kind="human") for (corpus, sp), g in H.groupby(["corpus", "speaker"], sort=False)]

# ---------------- models + coins + n-grams: analytical, Manchester sites
sites = load_sites().dropna(subset=["noun"]); sites = sites[sites.speaker.isin(["child", "mother"])]
fcounts = {k: g.noun.value_counts().values for k, g in sites.groupby(["child_name", "speaker"])}
alpha_cache = {}
def score_rows(ov, label, kind):
    out = []
    for _, x in ov.iterrows():
        f = fcounts[(x.child_name, x.speaker)]
        if (x.child_name, x.speaker) not in alpha_cache: alpha_cache[(x.child_name, x.speaker)] = fit_alpha(f)
        a = alpha_cache[(x.child_name, x.speaker)]; N, S = len(f), int(f.sum())
        out.append(dict(model=label, kind=kind, child_name=x.child_name, speaker=x.speaker, N=N, S=S, alpha=a, bias=x.bias, emp=x.emp,
                        pred_a1=yang(N, S, x.bias), pred_own=yang(N, S, x.bias, a),
                        alpha_ols=ols_alpha(f), pred_ols=yang(N, S, x.bias, ols_alpha(f)), C_own_bias=conditional_overlap(f, np.full(N, x.bias))))
    return out
P = []
bl = {"Fair coin (P(the)=.5)": np.full(len(sites), .5), "0.82 coin": np.full(len(sites), .82), "Noun-level coin": sites.noun_pthe.values}
for m, lab in [("aochildes-kn5", "5-gram, AO-CHILDES"), ("wikipedia-kenlm5", "5-gram, Wikipedia")]:
    bl[lab] = pd.read_csv(f"results/baselines/ngram/{m}_cac_predictions.csv.gz").set_index("sentence_id").P_the.reindex(sites.sentence_id).values
for lab, p in bl.items():
    ov = Scorer.overlap_rows(sites.assign(P_the=p)).rename(columns={"empirical": "emp"})
    P += score_rows(ov, lab, "baseline")
for f in sorted(glob.glob("results/overlap/*/*/analytical_overlap_summary.csv")):
    d = pd.read_csv(f).rename(columns={"empirical": "emp", "emp_bias": "bias"})
    P += score_rows(d[d.speaker == "child"], f"{d.model_name.iloc[0]} [{d.model_type.iloc[0]}]", "model")

# ---------------- memory model (draws nouns from the Manchester adult pool; alpha fitted per draw)
pool = adult_pool(); pn, pt = pool.noun.values, pool.the.values
rng = np.random.default_rng(13); NDRAW = 200
for (c, sp), S in sites.groupby(["child_name", "speaker"]).size().items():
    acc = []
    for _ in range(NDRAW):
        i = rng.integers(0, len(pn), S); emp, _, b, _ = counts_overlap(pn[i], pt[i])
        acc.append(score(pd.Series(pn[i]).value_counts().values, emp, b))
    P.append(dict(model=f"Memory model (mean of {NDRAW} draws)", kind="baseline", child_name=c, speaker=sp, **pd.DataFrame(acc).mean().to_dict()))
P = pd.DataFrame(P); P.to_csv(f"{OUT}/models_baselines_per_dyad.csv", index=False)
for (m, sp), g in P.groupby(["model", "speaker"], sort=False):
    rows.append(test(g, f"{m} ({sp} sites)", kind=g.kind.iloc[0]))
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/tests.csv", index=False)

pd.set_option("display.width", 320); pd.set_option("display.max_rows", 300)
cols = ["group", "n", "alpha", "bias", "emp"] + [f"{k}_{c}" for c in ["pred_a1", "pred_own", "pred_ols", "C_own_bias"] for k in ["gap", "p", "bf01"]]
print(H.groupby(["corpus", "speaker"], sort=False)[["alpha", "alpha_ols"]].agg(["mean", "min", "max"]).round(3))
print(R[cols].round(3).to_string())
m = R[R.kind == "model"]
for c in ["pred_a1", "pred_own", "pred_ols", "C_own_bias"]:
    print(c, "models passing p>.05:", int((m[f"p_{c}"] > .05).sum()), "BF01>1:", int((m[f"bf01_{c}"] > 1).sum()), "of", len(m))
