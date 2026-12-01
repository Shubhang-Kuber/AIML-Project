# Phase 2 results: adaptive marginals + fairness term (UCI Adult, 13 binned columns)

**Pipeline.** Release noisy marginals with the Laplace mechanism, then a genetic algorithm searches for a 2000-row synthetic table whose (precision-weighted) marginals match the noisy ones. M0 samples 1-way marginals independently; M1 measures all 13+78 marginals at once (the Phase 1 algorithm); M2 measures the 1-ways and two protected pairs first (20% of eps), then spends 80% over 26 rounds of exponential-mechanism pair selection plus measurement, warm-starting the GA each round; M3 is M2 plus a fairness penalty on P(income=1 | sex/race group). We study/evaluate these variants; prior work may overlap, so verify the literature before claiming anything.

**Privacy.** Pure eps-DP, bounded (replace-one) neighbours, n public: one marginal has L1 sensitivity 2, K joint marginals 2K, noise scale 2K/eps. The accountant sums to exactly eps in every run (max |eps_spent - eps| = 0.0e+00). The GA only sees noisy marginals, so it is post-processing.

**Setup.** gens=200, eps in {0.5, 2, 8}, seeds per cell 3-3, mean +/- std (ddof=1) over seeds. Fixed hyperparameters: m=2000, pop=20, elites=2, mut_cells=20, delta=1.0. Compute time (all invocations of this mode): fast: 2.9 min.

## Results

| eps | method | 2-way TV | LR F1 | RF F1 | HGB F1 | sex DP gap (LR) | race DP gap (LR) | MIA AUC |
|---|---|---|---|---|---|---|---|---|
| 0.5 | M0 independent | 0.071 +/- 0.001 | 0.000 +/- 0.000 | 0.017 +/- 0.011 | 0.121 +/- 0.006 | 0.000 +/- 0.000 | 0.000 +/- 0.000 | 0.505 +/- 0.008 |
| 0.5 | M1 fixed all pairs | 0.064 +/- 0.002 | 0.140 +/- 0.087 | 0.154 +/- 0.086 | 0.305 +/- 0.131 | 0.032 +/- 0.025 | 0.015 +/- 0.020 | 0.501 +/- 0.005 |
| 0.5 | M2 adaptive | 0.067 +/- 0.003 | 0.087 +/- 0.088 | 0.143 +/- 0.093 | 0.263 +/- 0.094 | 0.024 +/- 0.026 | 0.015 +/- 0.015 | 0.503 +/- 0.002 |
| 0.5 | M3 adaptive+fair | 0.067 +/- 0.001 | 0.061 +/- 0.045 | 0.112 +/- 0.063 | 0.282 +/- 0.012 | 0.023 +/- 0.018 | 0.089 +/- 0.073 | 0.497 +/- 0.008 |
| 2 | M0 independent | 0.071 +/- 0.001 | 0.000 +/- 0.000 | 0.018 +/- 0.002 | 0.129 +/- 0.020 | 0.000 +/- 0.000 | 0.000 +/- 0.000 | 0.504 +/- 0.007 |
| 2 | M1 fixed all pairs | 0.055 +/- 0.000 | 0.061 +/- 0.018 | 0.077 +/- 0.036 | 0.233 +/- 0.089 | 0.013 +/- 0.004 | 0.008 +/- 0.001 | 0.501 +/- 0.007 |
| 2 | M2 adaptive | 0.059 +/- 0.001 | 0.151 +/- 0.113 | 0.154 +/- 0.116 | 0.293 +/- 0.131 | 0.041 +/- 0.038 | 0.016 +/- 0.009 | 0.500 +/- 0.015 |
| 2 | M3 adaptive+fair | 0.060 +/- 0.002 | 0.156 +/- 0.126 | 0.132 +/- 0.044 | 0.282 +/- 0.047 | 0.042 +/- 0.037 | 0.018 +/- 0.002 | 0.504 +/- 0.010 |
| 8 | M0 independent | 0.071 +/- 0.001 | 0.000 +/- 0.000 | 0.018 +/- 0.015 | 0.118 +/- 0.013 | 0.000 +/- 0.000 | 0.000 +/- 0.000 | 0.505 +/- 0.008 |
| 8 | M1 fixed all pairs | 0.054 +/- 0.000 | 0.078 +/- 0.066 | 0.112 +/- 0.033 | 0.257 +/- 0.027 | 0.014 +/- 0.013 | 0.010 +/- 0.008 | 0.502 +/- 0.008 |
| 8 | M2 adaptive | 0.058 +/- 0.001 | 0.190 +/- 0.165 | 0.180 +/- 0.144 | 0.333 +/- 0.146 | 0.057 +/- 0.049 | 0.038 +/- 0.033 | 0.499 +/- 0.003 |
| 8 | M3 adaptive+fair | 0.059 +/- 0.001 | 0.099 +/- 0.075 | 0.086 +/- 0.022 | 0.268 +/- 0.036 | 0.030 +/- 0.028 | 0.020 +/- 0.021 | 0.491 +/- 0.006 |
| - | real train | 0 | 0.649 | 0.628 | 0.649 | 0.196 | 0.097 | - |

Real test base-rate gap: sex 0.196, race (White vs non-White) 0.101. Full table: results\results_summary.csv.

## Slide bullets (from the numbers above)

1. 2-way fidelity at eps=2: M0 0.071 +/- 0.001, M1 0.055 +/- 0.000, M2 0.059 +/- 0.001, M3 0.060 +/- 0.002. M2 vs M1: M2 is worse than M1 (gap 0.004, 1 std 0.001).
2. Utility (LR F1) at eps=2: M0 0.000 +/- 0.000, M1 0.061 +/- 0.018, M2 0.151 +/- 0.113, M3 0.156 +/- 0.126; real-train 0.649. M2 vs M1: no clear difference (gap 0.090 <= 1 std 0.113).
3. Measured vs unmeasured pairs at eps=2: M2 selected 0.114 +/- 0.002 vs unselected 0.028 +/- 0.001 (selected set includes the 2 forced protected pairs).
4. Fairness (LR sex DP gap, eps=2): M2 0.041 +/- 0.038, M3 0.042 +/- 0.037, real-train 0.196. M3 vs M2: no clear difference (gap 0.001 <= 1 std 0.038). Race DP gap M3 vs M2: no clear difference (gap 0.003 <= 1 std 0.009).
5. Closest-record MIA AUC over all main runs ranges 0.482 to 0.514 (0.5 = no signal for this attack; a sanity check, not a proof).
6. Budget effect on M1 2-way TV: eps=0.5 -> 0.064 +/- 0.002, eps=8 -> 0.054 +/- 0.000; mean seconds per run at eps=2: M0 0.9, M1 10.7, M2 2.7, M3 3.0.

## Where adaptive / fairness help or do not

- Adaptive vs fixed (2-way TV, eps=2): M2 is worse than M1 (gap 0.004, 1 std 0.001). Plausible explanations, not tested here: M1 spreads one budget over 91 marginals (scale 182/eps) while M2 puts per-marginal budget on fewer pairs but leaves unmeasured pairs to be filled in by the 1-way structure; the net effect depends on eps and n.
- Fairness penalty (M3 vs M2, LR sex DP gap): no clear difference (gap 0.001 <= 1 std 0.038). The penalty matches NOISY group base rates from the measured (group,income) marginal, so it can only reproduce what the data show (including real base-rate gaps), not equalize outcomes; it may also cost utility (LR F1 M3 vs M2: no clear difference (gap 0.005 <= 1 std 0.126)).

## Optimizer vs noise (diagnostic, 1 seed, results\optimizer_limit.csv)

| what | gens | 2-way TV | LR F1 | fitness first -> last |
|---|---|---|---|---|
| real random 2000-row subsample (sampling floor) | 0 | 0.023 | 0.633 | - |
| M1 with ~zero noise (eps=1e6, NOT private) | 200 | 0.055 | 0.142 | 11.01 -> 8.64 |
| M1 with ~zero noise (eps=1e6, NOT private) | 400 | 0.047 | 0.331 | 11.01 -> 7.44 |

With ~zero noise the GA still stops well above the sampling floor at the fixed generation budgets, so the fixed optimizer budget, not DP noise, limits fidelity and utility here; this is why eps changes results little above. We did not tune the GA to fix this.

## Continuity with Phase 1 (8-column data, eps=2, 1 seed)

| row | fidelity TV | acc | F1 |
|---|---|---|---|
| Phase 1 (add/remove, scale K/eps, K=28, 2-way only) | 0.0327 | 0.8198 | 0.5708 |
| Phase 2 M1 (replace-one, scale 2K/eps, K=36, 1+2-way) | 0.0551 | 0.7913 | 0.3254 |

Phase 1 used add/remove neighbours with scale K/eps; Phase 2 uses replace-one with 2K/eps, so numbers at equal eps are NOT directly comparable. The fair comparison is M1 vs M2/M3 inside Phase 2.

## Baselines

- CTGAN (non-private reference): not run (run with --baselines; pip was blocked by an SSL certificate error on this machine, so ctgan could not be installed).
- AIM via private-pgm: not run (same reason; no numbers are reported for it).
- DP-GAN: not attempted by design.

## Limitations

- Hyperparameters fixed a priori, never tuned on test data; k (pairs) chosen a priori; sweeps are not selections.
- MIA is a sanity check only (one simple attack); the DP guarantee comes from the construction, not this test.
- 13 binned columns; bounded DP with public n; synthetic set has m=2000 rows.
- Few seeds; differences within one std should be read as ties.
- Prior work may overlap with what we evaluate; verify before claiming novelty.

## References

- Private-GSD, arXiv 2306.03257 (ICML 2023).
- Tab-PE, arXiv 2606.08259 (Tran et al.; verify venue).
- Yang et al., DP tabular data synthesis survey, arXiv 2411.03351.
- AIM and MST (McKenna et al.).
