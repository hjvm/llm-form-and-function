"""Yang (2013)'s Brown Corpus sample and the Brown (CHILDES) families, under alpha = 1 and the fitted exponent
(alpha = -OLS log-log slope), each sample's own empirical bias; plus every mother's empirical bias.
Brown Corpus = Kucera & Francis (1967) written corpus, tagged Form C in data/brown (NLTK copy): a/an/the tagged
`at` directly followed by a singular common noun tagged `nn` (variant: one `jj` adjective allowed in between);
noun lower-cased. One sample (as in Yang 2013), plus its 15 genres as separate samples for a paired test.
Run from the repo root."""
import sys, glob, os, re; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
from determiner.analytical_metrics import jzs_bf01
from baselines.common import counts_overlap
def ols(f): f = np.sort(f)[::-1]; return -np.polyfit(np.log(np.arange(1, len(f) + 1)), np.log(f), 1)[0]
def yang(N, S, b, a=1.0):
    p = np.arange(1, N + 1, dtype=float) ** -a; p /= p.sum()
    return float((1 - (p * b + 1 - p) ** S - (p * (1 - b) + 1 - p) ** S + (1 - p) ** S).mean())
def stats(nouns, the, **kw):
    nouns = np.asarray(nouns); emp, _, b, N = counts_overlap(nouns, np.asarray(the)); f = pd.Series(nouns).value_counts().values; a = ols(f)
    return dict(**kw, S=len(nouns), N=N, r=len(nouns) / N, bias=b, alpha_ols=a, emp=emp, pred_a1=yang(N, len(nouns), b),
                pred_fit=yang(N, len(nouns), b, a), pred_b23=yang(N, len(nouns), 2 / 3), pred_b82=yang(N, len(nouns), .82))

# ---- Brown written corpus
pairs = {0: [], 1: []}
for fn in sorted(glob.glob("data/brown/c[a-r][0-9][0-9]")):
    toks = [t.rsplit("/", 1) for t in open(fn).read().split() if "/" in t]
    for i, (w, tg) in enumerate(toks[:-2]):
        if tg == "at" and w.lower() in ("a", "an", "the"):
            d = "the" if w.lower() == "the" else "a"
            if toks[i + 1][1] == "nn": pairs[0].append((fn[-3], d, toks[i + 1][0].lower())); pairs[1].append((fn[-3], d, toks[i + 1][0].lower()))
            elif toks[i + 1][1] == "jj" and toks[i + 2][1] == "nn": pairs[1].append((fn[-3], d, toks[i + 2][0].lower()))
rows = []
for gap, lab in [(0, "det+noun adjacent"), (1, "<=1 adjective between")]:
    P = pd.DataFrame(pairs[gap], columns=["genre", "det", "noun"])
    rows.append(stats(P.noun, P.det == "the", sample="Brown Corpus, whole", extraction=lab))
    for g, h in P.groupby("genre"): rows.append(stats(h.noun, h.det == "the", sample=f"Brown genre {g}", extraction=lab))
W = pd.DataFrame(rows); W.to_csv("results/own_alpha/brown_written.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
print(W[W["sample"] == "Brown Corpus, whole"].round(3).to_string())
for lab, g in W[W["sample"] != "Brown Corpus, whole"].groupby("extraction"):
    for c in ["pred_a1", "pred_fit", "pred_b23", "pred_b82"]:
        t, p = ttest_rel(g.emp, g[c]); print(f"15 genres, {lab:22s} {c:9s} emp {g.emp.mean():.3f} pred {g[c].mean():.3f} gap {(g.emp-g[c]).mean():+.3f} p {p:.4f} BF01 {jzs_bf01(t,15):.2f} over {(g.emp>g[c]).sum()}/15")

# ---- Brown CHILDES families (Adam, Eve, Sarah) + Yang's other three, Yang's age windows (Yang 2011 Table 1, as in all_children.py)
LO = dict(Naomi=13, Eve=18, Sarah=27, Adam=27, Peter=16, Nina=23); HI = dict(Naomi=61, Eve=27, Sarah=61, Adam=58, Peter=34, Nina=47)
yi = pd.read_csv("results/baselines/all_children/yang_det_noun_locations.csv.gz").dropna(subset=["noun"])
yi = yi[yi.speaker_type.isin(["child", "mother"])]
C = []
for win in ["Yang's ages", "all ages"]:
    for (c, sp), g in yi.groupby(["child_name", "speaker_type"]):
        if win == "Yang's ages": g = g[(g.age_months >= LO[c]) & (g.age_months < HI[c] + 1)]
        C.append(stats(g.noun.values, (g.det == "the").values, window=win, child=c, speaker=sp, corpus="Brown" if c in ("Adam", "Eve", "Sarah") else "Yang other"))
C = pd.DataFrame(C); C.to_csv("results/own_alpha/brown_childes.csv", index=False)
print(C[["window", "corpus", "child", "speaker", "S", "N", "bias", "alpha_ols", "emp", "pred_a1", "pred_fit"]].round(3).to_string())
for (win, grp, sp), g in pd.concat([C.assign(grp="Brown 3"), C.assign(grp="Yang's 6")]).groupby(["window", "grp", "speaker"]):
    if grp == "Brown 3": g = g[g.corpus == "Brown"]
    for c in ["pred_a1", "pred_fit"]:
        t, p = ttest_rel(g.emp, g[c]); print(f"{win:12s} {grp:8s} {sp:6s} {c:8s} emp {g.emp.mean():.3f} pred {g[c].mean():.3f} gap {(g.emp-g[c]).mean():+.3f} p {p:.3f} BF01 {jzs_bf01(t,len(g)):.2f} over {(g.emp>g[c]).sum()}/{len(g)}")
