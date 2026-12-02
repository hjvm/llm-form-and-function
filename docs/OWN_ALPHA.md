# D×N test with each speaker's own Zipf exponent (Dec 1)

**Idea (user).** The test should compare a speaker or model only to its own output. Keep Yang's formula and each speaker's own bias b, but replace Zipf exponent 1 (p_r = 1/(r H_N)) with the speaker's own fitted exponent α (p_r = r^−α / H_{N,α}).

**Fits.** (1) **MLE**: discrete power law over ranks 1..N (the N attested noun types); every token falls on rank r with probability r^−α / H_{N,α}; the observed counts in descending order give the ranks. (2) **OLS** (robustness, the conventional fit): α = minus the slope of log count on log rank. Models and coins do not choose nouns (the sites are the child's), so their α is the child's; the memory model draws its own nouns and is fitted per draw (200 draws). C_own_bias = mean over nouns of 1 − b^f − (1−b)^f with the observed noun counts (no Zipf at all), for reference.

Script `scripts/own_alpha/own_alpha_dxn.py`; CSVs `results/own_alpha/` (`tests.csv`, per-speaker and per-dyad files).

| | α MLE (mean) | α OLS (mean) |
|---|---|---|
| Manchester children / mothers | .74 / .77 | .93 / 1.10 |
| Providence children / mothers, all ages | .71 / .76 | .91 / 1.13 |
| Providence children / mothers, 2;0–3;0.10 | .71 / .72 | .86 / 1.00 |

## Results (gap = empirical − predicted; paired t p; BF01)

| Group | α = 1 (paper) | Own α, MLE | Own α, OLS | C_own_bias |
|---|---|---|---|---|
| Manchester children | +.008, .66, 3.18 | −.086, .001, 0.02 | +.006, .59, 3.05 | −.046, .003, 0.06 |
| Manchester mothers | −.022, .16, 1.41 | −.160, <.001, 0.00 | +.045, <.001, 0.01 | −.073, <.001, 0.00 |
| Providence children, all ages | +.063, .004, 0.08 | −.066, .015, 0.19 | +.028, .067, 0.55 | −.032, .017, 0.21 |
| Providence mothers, all ages | −.008, .57, 2.16 | −.185, .001, 0.02 | +.097, .008, 0.13 | −.070, .001, 0.02 |
| Providence children, 2;0–3;0.10 | +.056, .014, 0.18 | −.048, .013, 0.17 | +.010, .34, 1.63 | −.022, .063, 0.53 |
| Providence mothers, 2;0–3;0.10 | +.054, <.001, 0.01 | −.102, .001, 0.03 | +.054, .008, 0.13 | −.041, .004, 0.08 |
| Fair coin (child sites) | +.081, .002, 0.04 | −.077, <.001, 0.00 | +.059, .004, 0.08 | = by construction |
| 0.82 coin (child sites) | +.063, <.001, 0.01 | −.041, <.001, 0.00 | +.052, .004, 0.08 | −.000, .23, 1.79 |
| Noun-level coin (child sites) | +.009, .59, 3.05 | −.120, <.001, 0.00 | −.005, .69, 3.23 | −.062, <.001, 0.00 |
| Memory model (child sites) | +.062, <.001, 0.00 | −.024, .025, 0.35 | +.013, <.001, 0.00 | +.012, .11, 1.07 |
| 5-gram AO-CHILDES (child sites) | +.038, .049, 0.59 | −.095, <.001, 0.00 | +.023, .13, 1.21 | −.034, <.001, 0.00 |
| 5-gram Wikipedia (child sites) | +.055, .008, 0.15 | −.083, <.001, 0.00 | +.040, .019, 0.29 | −.018, <.001, 0.00 |
| **Models passing (49, child sites)** | **30** (BF01 > 1: 20) | **0** (0) | **29** (19) | **5** (5) |

**Reading.**
- **MLE α**: every group under-overlaps, real children included (Manchester p .001, Providence p .013–.015), and every model fails. The prediction overshoots because the fitted power law flattens the head, and real speakers keep each noun with one determiner more than a single b implies (the "determiner use" term of PROVIDENCE_AUDIT.md §6). It fails humans and coins alike, so it does not discriminate.
- **OLS α**: the children pass in both corpora (Manchester p .59, Providence p .07 all ages, .34 for 2;0–3;0.10), the fair and 0.82 coins fail, but **every group of mothers fails** (over-overlap, p ≤ .008), and the noun-level coin and AO-CHILDES 5-gram pass. Model passes are about the same as with α = 1 (29 vs 30).
- **C_own_bias** (observed counts, no Zipf): children fail by under-overlap; the constant coins match it by construction (their overlap *is* this quantity), so it cannot fail a constant coin.
- The outcome depends on how α is fitted (MLE .71–.77 vs OLS .86–1.13 for the same data). No variant passes children and mothers in both corpora while failing all the coins.

## Corrected version of the repo's fitted-slope prediction (Dec 2)

`overlap_list_v2.all_overlap_stats` has a commented-out `average_expected_overlap(N, S, a=a, b=b)` with `a = zipfian_fit(...)`, the OLS log-log slope, which is negative; passed as is, it inverts Zipf. The corrected version is α = −slope with each speaker's own empirical bias, i.e. `pred_ols` above. `scripts/own_alpha/ols_alpha_report.py` adds Yang's 6 and Lara (all 24 children/mothers) and the per-model changes (`results/own_alpha/models_ols_vs_paper.csv`).

| Group | α (mean) | Paper (α = 1): pred, p, BF01 | Fitted α: pred, p, BF01 | Over |
|---|---|---|---|---|
| Manchester children | .93 | .251, .66, 3.18 | .253, .59, 3.05 | 6/12 |
| Manchester mothers | 1.10 | .328, .16, 1.41 | .262, <.001, 0.01 | 12/12 |
| Providence children, all ages | .91 | .240, .004, 0.08 | .275, .067, 0.55 | 4/5 |
| Providence mothers, all ages | 1.13 | .366, .57, 2.16 | .262, .008, 0.13 | 5/5 |
| Providence children, 2;0–3;0.10 | .86 | .207, .014, 0.18 | .253, .34, 1.63 | 3/5 |
| Providence mothers, 2;0–3;0.10 | 1.00 | .265, <.001, 0.01 | .264, .008, 0.13 | 5/5 |
| Yang's 6 children | 1.01 | .311, .35, 1.78 | .278, .097, 0.77 | 4/6 |
| Yang's 6 mothers | .99 | .281, .45, 2.06 | .247, .10, 0.80 | 5/6 |
| All 24 children | .95 | .268, .056, 0.84 | .265, .015, 0.28 | 15/24 |
| All 24 mothers | 1.08 | .327, .37, 3.19 | .257, <.001, 0.00 | 23/24 |

Models (child sites): 30 → 29 pass (BF01 > 1: 20 → 19); 24 pass under both; gain baby-llama-58m, opt-125m-strict-2023, opt-125m-strict-small-2023, babylm-baseline-100m-gpt-bert-masked-focus, babylm-baseline-100m-gpt-bert-mixed [mlm]; lose ltgbert-100m-2024, roberta-base-100M-1, -100M-2, roberta-base-1B-1, -1B-3, roberta-large.

## Why the mothers fail under the fitted exponent; models at mother sites (Dec 2)

`scripts/own_alpha/mothers_diagnosis.py` → `results/own_alpha/mothers_diagnosis.csv`, `models_child_and_mother_sites.csv` (Manchester).

| Manchester (means) | N | S | α (OLS) | slope, ranks 1–50 | slope, ranks 51+ | top-10 share: observed / α = 1 / fitted α |
|---|---|---|---|---|---|---|
| Children | 339 | 1,597 | .93 | .56 | 1.15 | .24 / .46 / .41 |
| Mothers | 728 | 4,665 | 1.10 | .52 | 1.36 | .18 / .41 / .49 |

Overlap contributed by each rank band (share of all N types; empirical / α = 1 / fitted α):

| | Ranks 1–10 | 11–50 | 51–200 | 201+ | Total |
|---|---|---|---|---|---|
| Children | .027 / .031 / .030 | .082 / .078 / .080 | .141 / .104 / .109 | .009 / .039 / .034 | .259 / .251 / .253 |
| Mothers | .013 / .014 / .014 | .047 / .055 / .054 | .142 / .129 / .111 | .105 / .130 / .082 | .307 / .328 / .261 |

- Rank–frequency is not a power law: it is concave on log-log, flat at the head (slope ~.5 over the top 50) and steep in the tail (1.15 children, 1.36 mothers). OLS weights every rank equally, so the hundreds of tail ranks set α. Mothers have twice as many types and a steeper tail, so their α is above 1.
- An α above 1 piles tokens on the top nouns (fitted top-10 share .49 vs .18 observed), starving the mid ranks (51–200) and the tail, where most overlap is. The prediction drops from .328 to .261 and the mothers over-overlap. With α = 1, under-prediction at ranks 51–200 and over-prediction past 200 roughly cancel. For children, α < 1 moves the prediction the other way, which is why they pass.

Models (Manchester, 49): child sites α = 1: 30 pass, fitted: 29. Mother sites α = 1: **41** pass (BF01 > 1: 38), fitted: **0** (0). Passing at both: 27 → 0.

## Mothers without their repetitions of the child (Dec 2)

`scripts/own_alpha/mother_repeats.py` (needs the raw CHAT files) → `results/own_alpha/mother_repeats_{tests,per_speaker}.csv`. Verbatim: the mother's utterance (lower case, punctuation removed) equals a child utterance among the K preceding utterances of the session (any speaker counts as intervening). Echo (looser): the mother's det+noun pair occurs in a child utterance among the K preceding utterances. Own empirical bias; gap, p.

| Mothers | Removed | α = 1 | Fitted α |
|---|---|---|---|
| Manchester, none removed | 0 | −.022, .16 | +.045, <.001 |
| verbatim, K = 1 / 3 | 1.1% / 1.3% | −.019, .20 / −.020, .19 | +.045, <.001 / +.044, <.001 |
| echo, K = 1 / 3 | 4.9% / 7.4% | −.015, .30 / −.011, .42 | +.043, .001 / +.041, .001 |
| Providence all ages, none | 0 | −.008, .57 | +.097, .008 |
| verbatim, K = 1 / 3 | 0.9% / 1.1% | −.006, .63 / −.006, .62 | +.096, .009 / +.096, .009 |
| echo, K = 1 / 3 | 5.1% / 6.9% | −.001, .91 / +.002, .89 | +.092, .008 / +.092, .008 |
| Providence 2;0–3;0.10, none | 0 | +.054, <.001 | +.054, .008 |
| verbatim, K = 1 / 3 | 1.2% / 1.3% | +.055, <.001 / +.055, <.001 | +.054, .009 / +.054, .009 |
| echo, K = 1 / 3 | 6.7% / 9.0% | +.057, <.001 / +.060, <.001 | +.050, .007 / +.050, .008 |

Repetitions are 1% of the mothers' tokens (5–9% with the looser echo definition) and change no pass/fail result.

## Brown Corpus (Yang 2013) and the Brown CHILDES families (Dec 2)

**How Yang (2013) used "Brown".** In the PNAS paper the Brown Corpus is Kučera & Francis (1967), "a collection of English print materials" (p. 6324), evaluated as one sample alongside nine child samples "for which the writers' grammatical competence is not in doubt" (p. 6325). Pairs are "automatically extracted" (p. 6325); details are in the SI, which I could not retrieve (PNAS and the author's site refuse automated download). The expected value uses determiner probabilities d_i (p. 6325, Eq. for E_r), not a per-noun bias; the audit (PROVIDENCE_AUDIT.md §3) found his expected values correspond to b ≈ 2/3. Roger Brown's CHILDES children (Adam, Eve, Sarah) are among the child samples (Yang 2011 Table 1), children only.

**Brown written corpus** (`data/brown`, tagged Form C; a/an/the tagged `at` + singular `nn`; `scripts/own_alpha/brown.py` → `results/own_alpha/brown_written.csv`):

| Extraction | S | N | Own bias | α (OLS) | Empirical | α = 1, own b | Fitted α, own b | b = 2/3 | b = .82 |
|---|---|---|---|---|---|---|---|---|---|
| Adjacent | 46,977 | 7,447 | .803 | 1.10 | .334 | .270 | .198 | .339 | .258 |
| ≤ 1 adjective between | 60,277 | 8,418 | .765 | 1.14 | .368 | .323 | .202 | .371 | .282 |

Across the 15 genres as samples (adjacent): α = 1 +.068, p < .001, 15/15 over; fitted α +.017, p < .001, 15/15; b = 2/3 −.004, p .38, BF01 2.69; b = .82 +.039, p < .001.

**Brown CHILDES** (Adam, Eve, Sarah; Yang's age windows; own bias; `results/own_alpha/brown_childes.csv`): children α = 1 +.039, p .030 (3/3 over); fitted +.037, p .33. Mothers α = 1 +.038, p .19; fitted +.047, p .15. Yang's 6 children: α = 1 p .33, fitted p .11; mothers p .47 and .11.

### Yang (2013) SI and the Brown chunk (Dec 2)

The SI (in the user's copy `~/Documents/MIT/Literature/yang_ontogeny_phylogeny_language.pdf`, pp. 5–6) says: children Adam, Eve, Naomi, Nina, Peter, Sarah, tagged with a POS tagger; "The Brown Corpus is publicly available with words already annotated with POSs. All determiner-noun pairs are extracted from the tagged word sequences in which the first word is a determiner ("a" or "the") and the second word is tagged as a singular noun" (SI p. 1). Table S1 (SI p. 2) gives Brown as one sample: S 20,650, N 4,664, theoretical 26.5%, empirical 25.2% (b = .665 reproduces 26.5%). It does not mention chunks, but the whole tagged corpus has 45,202 such pairs; **the first 20,650 pairs in file order (ca01–cg49, genres A–G) give N 4,674, empirical .261, b = 2/3 prediction .264**, so his sample matches the first consecutive 20,650 pairs.

`scripts/own_alpha/brown_chunks.py` → `results/own_alpha/brown_chunks.csv` (a/the + `nn`, no "an"):

| Sample | S | N | Own bias | α (OLS) | Empirical | α = 1, own b | Fitted α, own b | b = 2/3 |
|---|---|---|---|---|---|---|---|---|
| First 20,650 pairs (Yang's sample) | 20,650 | 4,674 | .831 | .97 | .261 | .193 | .210 | .264 |
| Second 20,650 pairs | 20,650 | 4,515 | .851 | .98 | .251 | .185 | .193 | .273 |
| Whole corpus | 45,202 | 7,203 | .822 | 1.10 | .292 | .256 | .190 | .339 |

22 consecutive chunks of 2,000 pairs: α = 1 +.052, p < .001 (22/22 over); fitted +.005, p < .001 (17/22); b = 2/3 −.027, p < .001 (0/22).
