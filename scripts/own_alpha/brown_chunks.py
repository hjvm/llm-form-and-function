"""Brown Corpus as in Yang (2013, SI p. 1): 'determiner ("a" or "the")' followed by a word 'tagged as a singular
noun' (here: a/the tagged `at`, no "an", next tag exactly `nn`), corpus files in order (ca01 ... cr09).
(1) Which consecutive prefix matches Yang's Table S1 row (S 20,650, N 4,664, empirical 25.2%, theoretical 26.5%)?
(2) Consecutive chunks of the pair stream (sizes 20,650 and 2,000 pairs), each chunk a sample: paired t over chunks
of empirical vs predicted under alpha = 1 / fitted alpha (-OLS slope), own bias, and b = 2/3.
Run from the repo root."""
import sys, glob; sys.path.insert(0, "src"); sys.path.insert(0, "scripts/own_alpha")
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
from scipy.optimize import brentq
from determiner.analytical_metrics import jzs_bf01
from brown import stats, yang  # noqa (brown.py runs its own report on import)
P = []
for fn in sorted(glob.glob("data/brown/c[a-r][0-9][0-9]")):
    toks = [t.rsplit("/", 1) for t in open(fn).read().split() if "/" in t]
    for i in range(len(toks) - 1):
        if toks[i][1] == "at" and toks[i][0].lower() in ("a", "the") and toks[i + 1][1] == "nn":
            P.append((fn[-4:], toks[i][0].lower(), toks[i + 1][0].lower()))
P = pd.DataFrame(P, columns=["file", "det", "noun"])
print("whole corpus, a/the only:", {k: round(v, 3) for k, v in stats(P.noun, P.det == "the").items()})
print("b reproducing Yang's 26.5% at S 20650, N 4664:", round(brentq(lambda b: yang(4664, 20650, b) - .265, .5, .99), 3))
pre = P.iloc[:20650]; print("first 20,650 pairs:", {k: round(v, 3) for k, v in stats(pre.noun, pre.det == "the").items()}, "ends in file", pre.file.iloc[-1])
rows = []
for size in [20650, 2000]:
    for k in range(len(P) // size):
        h = P.iloc[k * size:(k + 1) * size]; rows.append(stats(h.noun, h.det == "the", chunk_size=size, chunk=k + 1, files=f"{h.file.iloc[0]}-{h.file.iloc[-1]}"))
R = pd.DataFrame(rows); R.to_csv("results/own_alpha/brown_chunks.csv", index=False)
pd.set_option("display.width", 250); print(R[R.chunk_size == 20650].round(3).to_string())
for size, g in R.groupby("chunk_size"):
    for c in ["pred_a1", "pred_fit", "pred_b23"]:
        t, p = ttest_rel(g.emp, g[c]) if len(g) > 2 else (np.nan, np.nan)
        print(f"chunks of {size:>6} (n={len(g):2d}) {c:9s} emp {g.emp.mean():.3f} pred {g[c].mean():.3f} gap {(g.emp-g[c]).mean():+.3f} p {p:.4f} BF01 {jzs_bf01(t, len(g)) if len(g) > 2 else float('nan'):.2f} over {(g.emp>g[c]).sum()}/{len(g)} | mean bias {g.bias.mean():.3f} alpha {g.alpha_ols.mean():.2f} S/N {g.r.mean():.2f}")
