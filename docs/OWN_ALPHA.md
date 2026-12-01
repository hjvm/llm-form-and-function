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
