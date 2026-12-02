# Sprint 09-10 plan: can deep learning beat gradient boosting?

Started 2026-12-02 on branch `exp/seq-models` (from `exp/dl-diagnosis`).

## Questions

1. **Why did the tier 3 CNN underperform?** Signal, data or capacity
   (`ioh-exp`, results in `results/diagnosis/`).
2. **Can a deep-learning model beat the tier 2 gradient boosting at level A**
   (cuff plus standard monitoring), using only this laptop?
3. **How much is an arterial line worth?** On patients who had one, the same
   models with and without arterial inputs, for the cuff label (K1) and for
   the literature's label (arterial MAP below 65 for a minute).

## Safeguards against leakage and overfitting

- Patients are split by `subjectid` with the same seeded hash as sprint 07-08,
  so a patient lands in the same part in every cohort. The arterial-line
  cohort (`split_b.json`) adds only new patients' training cases to level-A
  training; its validation and test patients are never trained on.
- Every input at grid time t uses observations at or before t. Labels use
  only data after t; the arterial label checks only minutes that lie entirely
  after t (an earlier version reused the last minute; caught and fixed before
  any result was kept). Networks are causal (tested). Normalisation uses
  training patients only.
- All selection (architecture, size, epochs) uses validation patients. Every
  configuration tried is logged with its commit in `runs.jsonl`. Seeds are
  repeated (three per configuration) and reported with their spread.
- The test patients are scored once, at the end, for the chosen models and
  every baseline together. Ensembles with gradient boosting use a fixed 50/50
  average, not weights fitted on validation.

## Baselines

- Rule: minus the latest pressure (last cuff reading; current arterial MAP
  where available).
- Gradient boosting with history: the tier 2 features (10 and 30 minute
  windows), plus the same window statistics for arterial pressure where
  arterial inputs are allowed. Same settings as tier 2.

## Cohorts

- Level A: the sprint 07-08 cohort (800 cases, no arterial line).
- Level B: 800 further VitalDB cases with an arterial line and at least six
  cuff readings (`ioh-dataset --level b`), arterial and ECG waveforms stored
  at 100 Hz, pleth at 125 Hz.
