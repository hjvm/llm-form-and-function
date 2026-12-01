"""Providence children and mothers restricted to sessions from 2;0 (age from the YYMMDD filename), the paper's
D×N test (own per-noun bias) and the fixed b = .82 alongside. Windows: >= 24 months (all later sessions) and
24-36 months (Manchester's upper bound is 3;0). Run from the repo root."""
import sys; sys.path.insert(0, "src")
import pandas as pd
from scipy.stats import ttest_rel
from determiner.overlap import overlap_stats, average_expected_overlap as E
from determiner.analytical_metrics import jzs_bf01
inv = pd.read_csv("results/baselines/all_children/tpr6_det_noun_locations.csv.gz")
inv = inv[(inv.child_name != "lara") & inv.speaker_type.isin(["child", "mother"])]
f = inv.filename.astype(str).str.zfill(6); inv["age"] = f.str[:2].astype(int) * 12 + f.str[2:4].astype(int)
rows = []
for win, lo, hi in [("all ages", 0, 999), (">= 2;0", 24, 999), ("2;0-3;0", 24, 36)]:
    for (ch, sp), s in inv[(inv.age >= lo) & (inv.age < hi)].groupby(["child_name", "speaker_type"]):
        st = overlap_stats((s.det + " " + s.noun).tolist())
        rows.append(dict(window=win, child=ch, speaker=sp, ages=f"{s.age.min()}-{s.age.max()}", sessions=s.filename.nunique(),
                         S=st["S"], N=st["N"], bias=st["bias"], emp=st["empirical"], pred=st["predicted"], pred_082=E(st["N"], st["S"], b=.82)))
r = pd.DataFrame(rows); r.to_csv("results/fixed_bias/providence_age_filter.csv", index=False)
pd.set_option("display.width", 220); print(r.round(3).to_string())
for (w, sp), g in r.groupby(["window", "speaker"], sort=False):
    out = []
    for c in ["pred", "pred_082"]:
        t, p = ttest_rel(g.emp, g[c]); out.append(f"{c}: {g[c].mean():.3f} gap {(g.emp-g[c]).mean():+.3f} p {p:.3f} BF01 {jzs_bf01(t, len(g)):.2f} over {(g.emp>g[c]).sum()}/5")
    print(f"{w:9s} {sp:6s} emp {g.emp.mean():.3f} | " + " | ".join(out))
