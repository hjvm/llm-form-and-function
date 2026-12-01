# D×N test with a fixed bias b = 0.82 (Dec 1)

**Question.** The paper plugs each speaker's own estimated bias into Yang's prediction (`naive_zipf_predicted`). Does a fixed b = 0.82 instead (the `adj_predicted` / `UNIV_BIAS` value) remove the +.01–.03 empirical-above-predicted offset and the Providence children's over-overlap?

**Short answer.** No. A fixed .82 zeroes the Manchester children's gap (+.008 → −.000) only because .82 happens to be the bias that fits them exactly. It makes the Providence children worse (+.063 → +.068, p .004 → .002), turns the all-24-children result from borderline into a fail (p .056 → .015), and fails the Providence mothers (p .57 → .04). For the models it is decisive in the wrong way: with N and S fixed by the sites, every model gets the same prediction as the children (.259), so the test becomes "is the model's overlap equal to the children's predicted overlap", and any model whose bias is not ~.82 fails. Child-site passes drop from 30 to 2 of 49 models.

Same formula (`average_expected_overlap`, Zipf exponent 1, observed N and S), same paired t across speakers, JZS BF01 (r = .707); only b changes. Script: `scripts/fixed_bias/fixed_bias_dxn.py`. CSVs: `results/fixed_bias/`.

## Humans

| Group | n | Own bias (mean) | Empirical | Per-speaker b: predicted, gap, p, BF01 | Fixed .82: predicted, gap, p, BF01 | b that zeroes the gap |
|---|---|---|---|---|---|---|
| Manchester children | 12 | .835 | .259 | .251, +.008, p .66, 3.18 | .259, −.000, p .98, 3.48 | .820 |
| Providence children | 5 | .812 | .303 | .240, +.063, p .004, 0.08 | .235, +.068, p .002, 0.04 | .689 |
| Yang's 6 children | 6 | .798 | .326 | .311, +.015, p .35, 1.78 | .291, +.035, p .09, 0.74 | .773 |
| All 24 children | 24 | .820 | .288 | .268, +.021, p .056, 0.84 | .265, +.023, p .015, 0.29 | .788 |
| Manchester mothers | 12 | .816 | .307 | .328, −.022, p .16, 1.41 | .324, −.018, p .16, 1.38 | .838 |
| Providence mothers | 5 | .795 | .359 | .366, −.008, p .57, 2.16 | .343, +.016, p .04, 0.36 | .803 |
| Yang's 6 mothers | 6 | .830 | .302 | .281, +.021, p .45, 2.06 | .287, +.015, p .52, 2.21 | .801 |
| All 24 mothers | 24 | .815 | .318 | .327, −.009, p .37, 3.19 | .322, −.004, p .68, 4.30 | .824 |

- **The offset is not a bias-estimation artefact that a fixed b removes.** Mean own bias for the 24 children is .820, so a fixed .82 changes the average prediction by only .003. Where a child's own bias is below .82 (Providence, Yang's children), the fixed value lowers the prediction and widens the gap.
- **Providence needs b ≈ .69 to pass**, close to Yang's 2/3 (PROVIDENCE_AUDIT.md §3), and far from any estimated bias. The over-overlap comes from the noun-frequency shape (audit §6), which no single b corrects.
- **No fixed b fits everyone**: the zero-gap b runs from .69 (Providence children) to .84 (Manchester mothers).

## Models (child sites, 12 Manchester dyads, as in the paper)

Under a fixed b the prediction depends only on N and S, which are the same for every model (the child sites), so every model is compared with the same .259. Child-site passes (p > .05): **30 → 2** of 49 (roberta-base-10M-2, p .16, BF01 1.40; roberta-base-10M-3, p .57, BF01 3.00, the two models with bias .82–.84). BF01 > 1: 20 → 2. ltg-bert-bnc fails (p .001, BF01 0.02); the BabyBERTa and GPT-BERT masked models, with bias > .9, under-overlap by .08–.25. Full table: `results/fixed_bias/models.csv` (mother-site rows included).

## Baselines (Manchester sites, analytical)

| Baseline | Child sites: per-speaker b → fixed .82 | Mother sites |
|---|---|---|
| Fair coin | p .002 → p < .001 | p .017 → p < .001 |
| 0.82 coin | p < .001 → same (its bias is .82) | p < .001 → same |
| Noun-level coin | p .59 (passes) → p < .001 | p .045 → p .09 |
| 5-gram, AO-CHILDES | p .049 → p < .001 | p .83 → p < .001 |
| 5-gram, Wikipedia | p .008 → p < .001 | p .23 → p < .001 |

## Null simulation (Yang's own generative model, `spanish/null_sim.py`)

With the true b plugged in (instead of the estimate) the offset does not go to zero either: it runs from −.06 to +.01 depending on S relative to the vocabulary, because the formula uses the observed N rather than the true number of noun types. With the estimated b it is +.01 to +.03 everywhere (`results/spanish/null_sim_summary.csv`, columns `diff_btrue` vs `diff_paper`). So a fixed b trades one bias for another; it does not make the test unbiased.

## Where 0.82 comes from

**What the repo says.** `UNIV_BIAS = 0.82  # Average determiner bias as calculated in aggregate on COCA.` (`analysis.ipynb` on fresh-main); `overlap_list_v2.py` calls .82 the "universal bias value" with no source; the README says "~0.82, stable across English corpora". The 2024 COCA extraction notebook (`extract_det-n_pairs.ipynb` on main, first commit 784f4cb) runs the overlap stats on COCA, but no output was saved, so no file in the repo shows a COCA bias of .82. The only .82 with a source is Yang's "gold standard" for Anne's mother in that same notebook (bias .8220, S 6,467, N 713).

**Re-estimated on the local COCA files** (`scripts/fixed_bias/coca_bias.py`; 600 random passages each from spoken, fiction and newspaper, the paper's extractor rule, the paper's per-noun bias):

| Sample | S | N | Bias |
|---|---|---|---|
| Spoken | 44,955 | 5,032 | .769 |
| Fiction | 74,214 | 8,359 | .771 |
| Newspaper | 41,516 | 5,606 | .764 |
| Pooled | 160,685 | 11,113 | .748 |
| Random subsets of the pooled pairs, S = 1k / 2k / 5k / 10k / 20k / 50k / 100k | | | .910 / .878 / .840 / .813 / .787 / .766 / .754 |

The per-noun bias is not a corpus constant: it falls steadily with sample size, because in a small sample many nouns appear once or twice and trivially take one determiner. COCA in aggregate gives about .75, not .82; COCA gives .82 only for samples of about 7–10 thousand D×N tokens, which is the size of a Manchester mother's sample (Anne's mother: 6,140). So .82 is plausibly a bias measured on a sample of that size (Yang's Anne's-mother value is exactly .822), not an aggregate-COCA value. I could not find the original COCA computation; if it exists, it was on a smaller subset or a different bias definition.

This dependence on S is also why a fixed b cannot be neutral: the right b for a speaker depends on their S, and the per-speaker estimate tracks that automatically (with the small upward bias the null simulation shows).

## Providence from 2;0 (Dec 1, follow-up)

Sessions kept by the child's age in the file name (YYMMDD). Paper test (own per-noun bias), fixed .82 alongside. Script: `scripts/fixed_bias/providence_age_filter.py`; CSV: `results/fixed_bias/providence_age_filter.csv`.

| Window | Speaker | Empirical | Own bias: predicted, gap, p, BF01 | Fixed .82: gap, p, BF01 | Over |
|---|---|---|---|---|---|
| All ages | children | .303 | .240, +.063, p .004, 0.08 | +.068, p .002, 0.04 | 5/5 |
| | mothers | .359 | .366, −.008, p .57, 2.16 | +.016, p .04, 0.36 | 2/5 |
| ≥ 2;0 | children | .290 | .222, +.067, p .005, 0.09 | +.068, p .006, 0.09 | 5/5 |
| | mothers | .328 | .277, +.051, p < .001, 0.00 | +.057, p .004, 0.07 | 5/5 |
| 2;0–3;0 | children | .261 | .207, +.054, p .026, 0.28 | +.048, p .059, 0.51 | 5/5 |
| | mothers | .317 | .264, +.053, p < .001, 0.01 | +.057, p .004, 0.08 | 5/5 |

- The age filter does not remove the children's over-overlap (+.067 from 2;0, +.054 for 2;0–3;0; all five children above prediction), in line with the Manchester-like resampling in PROVIDENCE_AUDIT.md §6 (+.055, fails in 20 of 20 draws).
- **New: the Providence mothers fail once restricted to the same sessions** (+.051 from 2;0, every mother above prediction), although they pass on all their sessions. Their S drops from 5–16k to 3–11k. Not yet explained; it means the Providence over-overlap is not specific to the children within these restricted windows.

## Providence capped to the Manchester age range (Dec 1)

The paper's Manchester inventory spans 1;8.22 (Carl) to 3;0.10 (Nicole) by file-name age. Providence capped at 3;0.10, from 2;0 (paper test, own bias): children +.056, p .014, BF01 0.18, 5/5 over; mothers +.054, p < .001, BF01 0.01, 5/5 over. With Manchester's full span (1;8.22–3;0.10): children +.055, p .010, BF01 0.14; mothers +.040, p < .001, BF01 0.02. Per-speaker rows: `results/fixed_bias/providence_manchester_window.csv` (`scripts/fixed_bias/providence_manchester_window.py`).
