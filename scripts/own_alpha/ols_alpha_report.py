"""Corrected fitted-exponent prediction: Yang's formula with each speaker's own empirical bias and
alpha = -(OLS slope of log count on log rank) (the sign-fixed version of overlap_list_v2's commented-out
`average_expected_overlap(N, S, a=a, b=b)`). Adds Yang's 6 children and Lara (all 24 children/mothers) to the
own_alpha_dxn.py results, prints per-child Providence rows and the per-model pass/fail changes.
Run after own_alpha_dxn.py, from the repo root."""
import sys; sys.path.insert(0, "src"); sys.path.insert(0, "scripts/own_alpha")
import numpy as np, pandas as pd
from scipy.stats import ttest_rel
from determiner.analytical_metrics import jzs_bf01
from baselines.common import counts_overlap
from own_alpha_dxn import score, test, H, P, R  # reruns own_alpha_dxn (seconds)

OUT = "results/own_alpha"
# Yang's 6 (full ages, as in providence_audit/bias_definition.py) and Lara
extra = []
yang = pd.read_csv("results/baselines/all_children/yang_det_noun_locations.csv.gz").dropna(subset=["noun"])
lara = pd.read_csv("results/baselines/all_children/tpr6_det_noun_locations.csv.gz").dropna(subset=["noun"])
for corpus, inv in [("Yang's 6", yang), ("Lara", lara[lara.child_name == "lara"])]:
    for (c, sp), g in inv[inv.speaker_type.isin(["child", "mother"])].groupby(["child_name", "speaker_type"]):
        emp, _, b, _ = counts_overlap(g.noun.values, (g.det == "the").values)
        extra.append(dict(corpus=corpus, child_name=c, speaker=sp, **score(g.noun.value_counts().values, emp, b)))
H2 = pd.concat([H, pd.DataFrame(extra)], ignore_index=True); H2.to_csv(f"{OUT}/humans_per_speaker.csv", index=False)
groups = [(f"{c} {w}", H2[(H2.corpus == c) & (H2.speaker == sp)]) for c in ["Manchester", "Providence, all ages", "Providence, 2;0-3;0.10", "Yang's 6"]
          for sp, w in [("child", "children"), ("mother", "mothers")]]
all24 = H2[H2.corpus.isin(["Manchester", "Providence, all ages", "Yang's 6", "Lara"])]
groups += [("All 24 children", all24[all24.speaker == "child"]), ("All 24 mothers", all24[all24.speaker == "mother"])]
HR = pd.DataFrame([test(g, lab, kind="human") for lab, g in groups])
R2 = pd.concat([HR, R[R.kind != "human"]], ignore_index=True); R2.to_csv(f"{OUT}/tests.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
c = ["group", "n", "alpha_ols", "bias", "emp", "pred_a1", "p_pred_a1", "bf01_pred_a1", "pred_ols", "p_pred_ols", "bf01_pred_ols", "over_pred_ols"]
R2["alpha_ols"] = [np.nan] * len(R2)
for i, (lab, g) in enumerate(groups): R2.loc[i, "alpha_ols"] = g.alpha_ols.mean()
print(R2[c].round(3).to_string())
pv = H2[H2.corpus.str.startswith("Providence")][["corpus", "child_name", "speaker", "S", "N", "bias", "alpha_ols", "emp", "pred_a1", "pred_ols"]]
print(pv.round(3).to_string())
m = R2[R2.kind == "model"].copy()
m["pass_a1"], m["pass_ols"] = m.p_pred_a1 > .05, m.p_pred_ols > .05
print("models pass a1:", m.pass_a1.sum(), "ols:", m.pass_ols.sum(), "| BF01>1 a1:", (m.bf01_pred_a1 > 1).sum(), "ols:", (m.bf01_pred_ols > 1).sum())
print("gain:", m[~m.pass_a1 & m.pass_ols].group.tolist()); print("lose:", m[m.pass_a1 & ~m.pass_ols].group.tolist())
print("both:", m[m.pass_a1 & m.pass_ols].shape[0])
m[["group", "bias", "emp", "pred_a1", "p_pred_a1", "bf01_pred_a1", "pred_ols", "p_pred_ols", "bf01_pred_ols"]].to_csv(f"{OUT}/models_ols_vs_paper.csv", index=False)
