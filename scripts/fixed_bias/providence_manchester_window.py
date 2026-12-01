"""Providence children and mothers capped to the Manchester age range of the paper's site inventory
(ages from the YYMMDD file names, day precision: Manchester spans 1;8.22 (Carl) to 3;0.10 (Nicole)).
Windows: 2;0 to 3;0.10 (the user's 2;0 floor, Manchester's ceiling) and 1;8.22 to 3;0.10 (Manchester's full span).
Paper D×N test, own per-noun bias. Run from the repo root."""
import sys; sys.path.insert(0, "src")
import pandas as pd
from scipy.stats import ttest_rel
from determiner.overlap import overlap_stats
from determiner.analytical_metrics import jzs_bf01
age = lambda fn: (lambda f: int(f[:2]) * 12 + int(f[2:4]) + int(f[4:6]) / 30)(str(fn).split("/")[-1][:6].zfill(6))
man = pd.read_csv("results/site_inventory/manchester_det_noun_locations.csv", usecols=["filename"]).filename.map(age)
LO_M, HI_M = man.min(), man.max()
inv = pd.read_csv("results/baselines/all_children/tpr6_det_noun_locations.csv.gz")
inv = inv[(inv.child_name != "lara") & inv.speaker_type.isin(["child", "mother"])]
inv["age"] = inv.filename.map(age)
fmt = lambda a: f"{int(a // 12)};{int(a % 12)}.{round(a % 1 * 30):02d}"
rows = []
for win, lo in [("2;0 to Manchester max", 24.0), ("Manchester range", LO_M)]:
    for (ch, sp), s in inv[(inv.age >= lo) & (inv.age <= HI_M + 1e-9)].groupby(["child_name", "speaker_type"]):
        st = overlap_stats((s.det + " " + s.noun).tolist())
        rows.append(dict(window=win, child=ch, speaker=sp, ages=f"{fmt(s.age.min())}–{fmt(s.age.max())}", sessions=s.filename.nunique(),
                         S=st["S"], N=st["N"], r=st["S"] / st["N"], bias=st["bias"], emp=st["empirical"], pred=st["predicted"]))
r = pd.DataFrame(rows); r.to_csv("results/fixed_bias/providence_manchester_window.csv", index=False)
print(f"Manchester range {fmt(LO_M)}–{fmt(HI_M)}"); pd.set_option("display.width", 200); print(r.round(3).to_string())
for (w, sp), g in r.groupby(["window", "speaker"], sort=False):
    t, p = ttest_rel(g.emp, g.pred)
    print(f"{w:22s} {sp:6s} emp {g.emp.mean():.3f} pred {g.pred.mean():.3f} gap {(g.emp-g.pred).mean():+.3f} t {t:.2f} p {p:.4f} BF01 {jzs_bf01(t, len(g)):.2f} over {(g.emp>g.pred).sum()}/5")
