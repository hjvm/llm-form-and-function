"""Mothers' D×N test without their verbatim repetitions of the child.
A mother utterance is a verbatim repetition if its normalised text (lower case, punctuation and extra spaces
removed) equals a child utterance among the K utterances immediately before it in the same session
(K = 1: the utterance right before; K = 3: within the last three; all speakers in the transcript count as
intervening utterances). Its D×N sites are dropped. Looser: a mother site whose det+noun pair occurs in a child
utterance among the previous K utterances (expansions, partial repeats). Tests: paired t of empirical vs predicted across mothers,
own empirical bias, alpha = 1 (paper) and alpha = -OLS log-log slope. Needs the raw CHAT files
(data/CHILDES/Manchester, data/CHILDES/tpr-data); run from the repo root of a checkout that has them."""
import sys, os, re; sys.path.insert(0, os.environ.get("SRC", "src"))
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
from determiner.analytical_metrics import jzs_bf01
from determiner.corpus import load_manchester_corpus
from determiner.preprocess import load_corpus
from baselines.common import counts_overlap
RES = os.environ.get("RES", "results")
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", str(s).lower())).strip()
def ols(f): f = np.sort(f)[::-1]; return -np.polyfit(np.log(np.arange(1, len(f) + 1)), np.log(f), 1)[0]
def yang(N, S, b, a=1.0):
    p = np.arange(1, N + 1, dtype=float) ** -a; p /= p.sum()
    return float((1 - (p * b + 1 - p) ** S - (p * (1 - b) + 1 - p) ** S + (1 - p) ** S).mean())
age = lambda fn: (lambda s: int(s[:2]) * 12 + int(s[2:4]) + int(s[4:6]) / 30)(str(fn).split("/")[-1][:6].zfill(6))

def echo_sites(inv, corpus, K):
    """Index of mother sites whose det+noun pair occurs in a child utterance among the previous K utterances
    (verbatim repeats, expansions and partial repeats of the child's noun phrase)."""
    pos, cp = {}, {}
    for child, df in corpus.items():
        for fn, g in df.sort_values(["filename", "line_num"]).groupby("filename", sort=False):
            for i, (ln, st) in enumerate(zip(g.line_num.values, g.speaker_type.values)): pos[(str(fn), int(ln))] = (i, st)
    for f, l, d, n, st in zip(inv.filename, inv.line_num, inv.det, inv.noun, inv.speaker_type):
        if st == "child": cp.setdefault((str(f), pos.get((str(f), int(l)), (None,))[0]), set()).add((d, n))
    out = set()
    for idx, (f, l, d, n, st) in zip(inv.index, zip(inv.filename, inv.line_num, inv.det, inv.noun, inv.speaker_type)):
        if st != "mother" or (str(f), int(l)) not in pos: continue
        i = pos[(str(f), int(l))][0]
        if any((d, n) in cp.get((str(f), j), ()) for j in range(max(0, i - K), i)): out.add(idx)
    return out

def repeat_keys(corpus, K):
    """(filename, line_num) of mother utterances that repeat a child utterance among the previous K."""
    keys = set()
    for child, df in corpus.items():
        for fn, g in df.sort_values(["filename", "line_num"]).groupby("filename", sort=False):
            st, tx, ln = g.speaker_type.values, [norm(s) for s in g.sentence], g.line_num.values
            for i in range(len(g)):
                if st[i] == "mother" and tx[i] and any(st[j] == "child" and tx[j] == tx[i] for j in range(max(0, i - K), i)):
                    keys.add((str(fn), int(ln[i])))
    return keys

man_inv = pd.read_csv(f"{RES}/site_inventory/manchester_det_noun_locations.csv").dropna(subset=["noun"])
man_corp = load_manchester_corpus("./data/CHILDES/Manchester")
pro_inv = pd.read_csv(f"{RES}/baselines/all_children/tpr6_det_noun_locations.csv.gz").dropna(subset=["noun"])
pro_inv = pro_inv[pro_inv.child_name != "lara"]
pro_corp = load_corpus("tpr_data", "data/CHILDES/tpr-data", ["naima", "lily", "alex", "william", "ethan"])
HI = man_inv.filename.map(age).max()
# alignment check: inventory sentences must be found at the same (filename, line_num)
for inv, corp in [(man_inv, man_corp), (pro_inv, pro_corp)]:
    allu = pd.concat(corp.values()); allu["filename"] = allu.filename.astype(str)
    j = inv.assign(filename=inv.filename.astype(str)).merge(allu[["filename", "line_num", "sentence"]], on=["filename", "line_num"], how="left", suffixes=("", "_c"))
    print("alignment: inventory sites matched to the same utterance:", f"{(j.sentence == j.sentence_c).mean():.4f}")

rows, tests = [], []
for corpus, inv, corp in [("Manchester", man_inv, man_corp), ("Providence, all ages", pro_inv, pro_corp),
                          ("Providence, 2;0-3;0.10", pro_inv[pro_inv.filename.map(age).between(24, HI + 1e-9)], pro_corp)]:
    full = man_inv if corpus == "Manchester" else pro_inv
    for K, how in [(0, "none"), (1, "verbatim utterance"), (3, "verbatim utterance"), (1, "det+noun echo"), (3, "det+noun echo")]:
        if how == "verbatim utterance": keys = repeat_keys(corp, K)
        elif how == "det+noun echo": ech = echo_sites(full, corp, K)
        for c, g in inv[inv.speaker_type == "mother"].groupby("child_name"):
            drop = np.zeros(len(g), bool) if how == "none" else np.array([(str(f), int(l)) in keys for f, l in zip(g.filename, g.line_num)]) if how.startswith("verbatim") else g.index.isin(list(ech))
            h = g[~drop]; f = h.noun.value_counts().values
            emp, _, b, N = counts_overlap(h.noun.values, (h.det == "the").values); S, a = len(h), ols(f)
            rows.append(dict(corpus=corpus, removal=how, K=K, child=c, S_before=len(g), removed=int(drop.sum()), S=S, N=N, bias=b, alpha_ols=a,
                             emp=emp, pred_a1=yang(N, S, b), pred_fit=yang(N, S, b, a)))
        R = pd.DataFrame([r for r in rows if r["corpus"] == corpus and r["K"] == K and r["removal"] == how])
        t = dict(corpus=corpus, removal=how, K=K, n=len(R), removed=R.removed.sum(), removed_pct=R.removed.sum() / R.S_before.sum(), emp=R.emp.mean())
        for col in ["pred_a1", "pred_fit"]:
            tt, p = ttest_rel(R.emp, R[col]); t.update({col: R[col].mean(), f"gap_{col}": (R.emp - R[col]).mean(), f"p_{col}": p, f"bf01_{col}": jzs_bf01(tt, len(R))})
        tests.append(t)
pd.DataFrame(rows).to_csv(f"{RES}/own_alpha/mother_repeats_per_speaker.csv", index=False)
T = pd.DataFrame(tests); T.to_csv(f"{RES}/own_alpha/mother_repeats_tests.csv", index=False)
pd.set_option("display.width", 250); print(T.round(3).to_string())
