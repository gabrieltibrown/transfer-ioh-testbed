# Sprint 11-12: forecasts and uncertainty (validation only)

Test set untouched. Numbers from `results/` in this folder; code in
`src/ioh_testbed/models/forecast.py` (`ioh-forecast`) and
`src/ioh_testbed/models/laplace.py` (`ioh-laplace`). Each JSON records its git commit.

## 1. Arterial MAP fan chart, direct head (`fc_direct`)

Arterial cohort, arterial inputs (`data/models_b/seq_art_ab`). Target: the
arterial label's 1-minute median MAP at t + 30 s ... t + 10 min. Validation:
173 cases, 68,410 labelled valid points. Three seeds, quantiles averaged.

| | pinball (mmHg) | median abs error 1 / 5 / 10 min | 80 % band holds truth 5 / 10 min | band width 5 / 10 min | AUPRC from fan 5 / 10 min |
|---|---|---|---|---|---|
| persistence | 2.51 | 2.0 / 5.5 / 7.0 | 0.79 / 0.78 | 24.0 / 30.5 | 0.344 / 0.383 |
| straight-line trend | 4.48 | 3.0 / 9.1 / 15.8 | 0.78 / 0.78 | 41.5 / 72.0 | 0.212 / 0.243 |
| **fc_direct (3 seeds)** | **2.01** | **1.6 / 5.0 / 6.5** | 0.81 / 0.79 | **21.1 / 26.5** | **0.465 / 0.488** |

Risk-only arterial GRU (`seq_b_art_ab/gru_big_aux`, 3 seeds) on the same
points: AUPRC 0.428 / 0.470. Fan minus that, paired patient bootstrap (1000):
+0.037 [0.020, 0.052] at 5 min, +0.018 [0.002, 0.032] at 10 min. The fan model
was selected on forecast loss, not AUPRC.

Before a drop (label 1 at that horizon) the band is too high: at 5 min it holds
the truth 52 % of the time and the truth falls under the 10 % line 44 % of the
time (persistence: 66 % / 27 %); at stable points 83 % / 7 %. Conformal
recalibration by current MAP level (65-70, 70-75, 75-85, > 85; split-half by
patient) changed this by under one point: the bands are calibrated given what
is known at t, and the shortfall comes from selecting points by their outcome.

## 2. Last-layer Laplace on the cuff-only GRU (`gru_big_more`)

Level A, K1 cuff label. Gaussian posterior on the last layer only; prior
precision and evidence scale chosen by validation log loss.

| | 5 min | 10 min |
|---|---|---|
| AUPRC plain -> Laplace (seed 0) | 0.399 -> 0.399 | 0.463 -> 0.463 |
| log loss plain -> Laplace (seed 0) | 0.2081 -> 0.2080 | 0.3052 -> 0.3040 |
| median width of the 90 % interval on the risk | 1-3 points | 6-14 points |
| chosen evidence scale across seeds | 1, 1, 0.1 | 0.01, 0.1, 0.01 |

- Validation log loss is almost flat across the settings, so the interval
  width is poorly determined by the data.
- Larger logit uncertainty goes with better, not worse, predictions (5 min,
  seed 0: Brier 0.123 in the least uncertain fifth, 0.026 in the most
  uncertain; AUROC 0.80 -> 0.94). It is largest at confident low-risk points
  (MAP > 75), so it does not flag hard cases.
- It is unrelated to the disagreement between the three seeds (Spearman
  -0.03), which is about twice as large at 5 min.

Conclusion: the last-layer posterior adds no information here; the seed
ensemble is the better measure of model uncertainty.
