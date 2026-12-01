"""D×N overlap test with a FIXED determiner bias b = 0.82 in Yang's (2013) prediction, side by side with the
paper's per-speaker (per-noun dominant-share) bias. Same formula (average_expected_overlap, Zipf exponent 1,
observed N and S), same paired t-test across speakers and JZS BF01 (r = .707); only b changes.
Humans: providence_audit/bias_definition.csv (Manchester 12, Providence 5, Yang 6, Lara; children + mothers).
Models: committed per-dyad summaries (child sites, as in the paper; mother sites kept in the CSV).
Baselines: coins and 5-grams on the Manchester child/mother sites (analytical, as models).
Also: the fixed b at which each group's mean gap is zero. Run from the repo root."""
import sys, glob; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
from scipy.optimize import brentq
from determiner.analytical_metrics import jzs_bf01
from baselines.common import Scorer, load_sites, yang_predicted_overlap as E

B = 0.82
OUT = "results/fixed_bias"

def test(emp, pred):
    t, p = ttest_rel(emp, pred)
    return dict(pred=pred.mean(), gap=(emp - pred).mean(), t=t, p=p, bf01=jzs_bf01(t, len(emp)), over=int((emp > pred).sum()))

def row(label, d, emp="emp", per="pred_noun"):
    r = dict(group=label, n=len(d), b_per_speaker=d.b.mean(), emp=d[emp].mean())
    r.update({f"{k}_per": v for k, v in test(d[emp], d[per]).items()})
    r.update({f"{k}_fixed": v for k, v in test(d[emp], d["pred_fixed"]).items()})
    # fixed b that zeroes the group's mean gap
    f = lambda b: np.mean([e - E(n, s, b) for e, n, s in zip(d[emp], d.N, d.S)])
    try: r["b_zero_gap"] = brentq(f, 0.55, 0.99, xtol=1e-4)
    except ValueError: r["b_zero_gap"] = np.nan
    return r

# ---- humans
h = pd.read_csv("results/baselines/all_children/providence_audit/bias_definition.csv").rename(columns={"b_noun": "b"})
h["pred_fixed"] = [E(n, s, B) for n, s in zip(h.N, h.S)]
rows = []
for sp, who in [("child", "children"), ("mother", "mothers")]:
    g = h[h.speaker == sp]
    for lab, d in [("Manchester 12", g[g.corpus == "Manchester"]), ("Providence 5", g[g.corpus == "Providence"]),
                   ("Yang's 6", g[g.corpus == "Yang6"]), ("All 24", g)]:
        rows.append(row(f"{lab} {who}", d))
H = pd.DataFrame(rows)

# ---- models (paper: child sites, 12 Manchester dyads)
mrows, per_dyad = [], []
for f in sorted(glob.glob("results/overlap/*/*/analytical_overlap_summary.csv")):
    d = pd.read_csv(f).rename(columns={"empirical": "emp", "naive_predicted": "pred_noun", "emp_bias": "b"})
    d["pred_fixed"] = [E(n, s, B) for n, s in zip(d.N, d.S)]
    per_dyad.append(d)
    for sp in ["child", "mother"]:
        r = row(d.model_name.iloc[0], d[d.speaker == sp]); r.update(arch=d.model_type.iloc[0].upper(), sites=sp); mrows.append(r)
M = pd.DataFrame(mrows)

# ---- baselines on Manchester sites (analytical, as models)
sites = load_sites().dropna(subset=["noun"]); sites = sites[sites.speaker.isin(["child", "mother"])]
bl = {"Fair coin (P(the)=.5)": np.full(len(sites), .5), "0.82 coin": np.full(len(sites), .82),
      "Noun-level coin": sites.noun_pthe.values}
for m, lab in [("aochildes-kn5", "5-gram, AO-CHILDES"), ("wikipedia-kenlm5", "5-gram, Wikipedia")]:
    q = pd.read_csv(f"results/baselines/ngram/{m}_cac_predictions.csv.gz").set_index("sentence_id").P_the
    bl[lab] = q.reindex(sites.sentence_id).values
brows = []
for lab, p in bl.items():
    ov = Scorer.overlap_rows(sites.assign(P_the=p)).rename(columns={"empirical": "emp", "predicted": "pred_noun", "bias": "b"})
    ov["pred_fixed"] = [E(n, s, B) for n, s in zip(ov.N, ov.S)]
    for sp in ["child", "mother"]:
        r = row(lab, ov[ov.speaker == sp]); r.update(sites=sp); brows.append(r)
BL = pd.DataFrame(brows)

import os; os.makedirs(OUT, exist_ok=True)
H.to_csv(f"{OUT}/humans.csv", index=False); M.to_csv(f"{OUT}/models.csv", index=False); BL.to_csv(f"{OUT}/baselines.csv", index=False)
h.to_csv(f"{OUT}/humans_per_speaker.csv", index=False); pd.concat(per_dyad).to_csv(f"{OUT}/models_per_dyad.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
cols = ["group", "n", "b_per_speaker", "emp", "pred_per", "gap_per", "p_per", "bf01_per", "pred_fixed", "gap_fixed", "p_fixed", "bf01_fixed", "b_zero_gap"]
print(H[cols].round(3).to_string())
mc = M[M.sites == "child"]
print(mc[cols].round(3).to_string())
print("child-site models passing (p>.05): per-speaker", int((mc.p_per > .05).sum()), "fixed", int((mc.p_fixed > .05).sum()),
      "| BF01>1: per", int((mc.bf01_per > 1).sum()), "fixed", int((mc.bf01_fixed > 1).sum()))
print(BL[["sites"] + cols].round(3).to_string())
