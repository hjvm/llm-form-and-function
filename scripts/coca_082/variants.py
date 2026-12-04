"""Which procedure turns COCA into a determiner bias of .82? Reads the pairs from extract.py and computes the bias
(token-weighted per-noun dominant share, as find_bias in Yang's overlap.py and overlap_list_v2) under candidate
procedures: pooled, per genre, per year file, per passage, consecutive chunks, type weighting, frequency cut-offs,
top-N nouns, and the overall share of 'the'. Run from the repo root."""
import sys, numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1])
def tab(x): return pd.crosstab(x.noun, x.det)
def tok(x): c = tab(x); return c.max(axis=1).sum() / c.values.sum()            # Yang's find_bias
def typ(x): c = tab(x); return (c.max(axis=1) / c.sum(axis=1)).mean()          # mean over noun types
def mean_over(x, key):
    g = [(tok(v), len(v)) for _, v in x.groupby(key) if v.det.nunique() == 2 or True]
    b, s = np.array(g).T; return b.mean(), (b * s).sum() / s.sum(), np.median(b), s.mean()
rows = []
def add(rule, proc, b, S=np.nan): rows.append(dict(rule=rule, procedure=proc, bias=b, mean_S=S))
for rule, x in d.groupby("rule", sort=False):
    add(rule, "pooled, token-weighted (find_bias)", tok(x), len(x))
    for g, v in x.groupby("genre"): add(rule, f"genre {g}, token-weighted", tok(v), len(v))
    add(rule, "mean of the 3 genre biases", np.mean([tok(v) for _, v in x.groupby("genre")]))
    add(rule, "pooled, type-weighted (mean over nouns)", typ(x))
    f = x.noun.map(x.noun.value_counts())
    for k in [2, 5, 10]: add(rule, f"pooled, nouns with f >= {k}", tok(x[f >= k]), int((f >= k).sum()))
    for n in [50, 100, 500, 1000]:
        top = x.noun.value_counts().index[:n]; add(rule, f"pooled, top {n} nouns", tok(x[x.noun.isin(top)]))
    add(rule, "overall share of the more frequent determiner", x.det.value_counts(normalize=True).max())
    for key, lab in [(["genre", "file"], "year file"), (["genre", "passage"], "passage")]:
        m, w, med, s = mean_over(x, key)
        add(rule, f"per {lab}: unweighted mean", m, s); add(rule, f"per {lab}: S-weighted mean", w, s); add(rule, f"per {lab}: median", med, s)
    for K in [1000, 2000, 5000, 7000, 10000, 20000]:
        bs = [tok(v) for _, v in x.groupby(np.arange(len(x)) // K) if len(v) == K]
        if bs: add(rule, f"consecutive chunks of {K}: mean ({len(bs)} chunks)", np.mean(bs), K)
r = pd.DataFrame(rows); r["off_082"] = r.bias - .82
pd.set_option("display.width", 200); print(r.round(4).to_string()); r.to_csv(sys.argv[2], index=False)
