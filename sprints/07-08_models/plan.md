# Sprint 07-08: three real models on the pipeline (level A, K1)

## Context

PRs #3 and #4 are merged. Calibration and sweeps are deferred. Three models
that each load the pipeline differently, trained and tested on VitalDB, give a
first picture of predictive performance against resource use. Target: tiers
1-2 working in two days, tier 3 if possible.

Revised 2026-12-01 after reading the PhD students' K1-K3 concept
(`k1_k3_forecasting_concept.pdf`, 2026-10-14):
- The task is their **K1 at monitoring level A**: non-invasive cuff BP (NIBP)
  plus continuous standard monitoring. The arterial line is excluded as input
  and as ground truth. K2, K3 and drugs are out of scope.
- We adopt their conventions so results are comparable:
  - 30 s grid
  - horizons 2.5/5/10 min
  - intubation to end of anaesthesia − 10 min
  - 60/20/20 split by subject
- Data: 800 cases, Mac only (CPU serving, MPS training).
- **Tier 3 kill criterion:** if it isn't training by the end of day 2, report
  its demand profile from its design and move on.

Branch `sprint/07-08-models`, folder `sprints/07-08_models/`, tag
`sprint/07-08`, one PR. Check in with the user after every step.

## Cohort (`ioh-dataset`)

- Track list: `Solar8000/NIBP_*`, `SNUADC/ECG_II`, `SNUADC/PLETH` and
  `Solar8000/ETCO2` present, **no** `SNUADC/ART` (about 2,560 cases).
- Clinical: `ane_type == General`, age ≥ 18. The cardiac bypass exclusion is a
  no-op: VitalDB has no cardiac surgery department. This is documented.
- Content check after download: ECG II and pleth wave rows exist, and there
  are at least 6 de-duplicated NIBP readings.
- Random order with a fixed seed until 800 cases are accepted. Rejections are
  recorded.
- Per case, `data/models/{caseid}.npz`:
  - **NIBP readings, de-duplicated** (a new reading is a change in the
    SBP/DBP/MAP triple, timed at its first appearance)
  - **raw numeric observations:** HR, SpO2, pleth HR, EtCO2, RR, BIS, and
    Primus TV/MV/PEEP/PIP if present
  - **ECG II at 500 Hz and pleth at 125 Hz** as float16 segments, decimated
    the way replay does
  - times are relative to the recording start
- The Parquet file is deleted after extraction. The builder stops if free disk
  drops below 5 GB. 4 parallel downloads; resumable.
- `data/models/index.json` (gitignored), and a committed
  `sprints/07-08_models/split.json` (60/20/20 by `subjectid`, fixed seed).

## Labels (`models/labels.py`, their §3-5.1)

- **Grid:** every 30 s, from intubation (first time EtCO2 ≥ 20 mmHg for 60 s)
  to `aneend` − 10 min.
- **Valid point:** the local median NIBP interval within ±15 min of t is
  ≤ 5 min, and the last reading at t is ≥ 65.
- **Label per (t, h), h ∈ {2.5, 5, 10} min:**
  - 1 if any reading in (t, t+h] has MAP < 65
  - 0 if readings exist there and all are ≥ 65
  - masked if no reading falls in (t, t+h]

  The grey zone counts as normal. Repeat episodes are included, with no buffer
  after an episode.
- **Strata:**
  - right after a reading vs between readings
  - post-induction (< 15 min after intubation) vs later
  - a separate subset where the last reading is > 75

## Tiers

| Tier | Model | Input from Flink | Load it adds |
|---|---|---|---|
| 1 | last NIBP MAP as score; linear extrapolation of the last readings | NIBP readings | none beyond the pipeline floor |
| 2 | `HistGradientBoostingClassifier` on level-A features: NIBP (last value, distance to 65, trend, time since reading, PP), HR, SpO2, EtCO2, ventilation, BIS, availability masks, age/sex/BMI/ASA/emergency/department | 10 min of numerics + NIBP readings + static | long window, static enrichment, ms CPU inference |
| 3 | 1D CNN on 60 s ECG II (500 Hz) + pleth (125 Hz), plus the last NIBP MAP and time since the reading | raw waves | high bandwidth, tens of ms inference |

**Feature parity:** Flink forwards raw series; the model server computes
features with the same Python code the trainer uses. Static data is looked up
by case in the model server, and that join is reported as a pipeline
requirement.

## Evaluation (`models/evaluate.py`)

- AUPRC (primary), AUROC, Brier score and reliability, with patient-level
  bootstrap 95% CIs, per horizon.
- Event level: per episode, sensitivity and lead time at a fixed operating
  point; false alarms per hour of anaesthesia.
- Strata as listed under Labels.

## Work, in order (check in after each)

1. **Dataset builder** and split, with unit tests (de-duplication, split by subject).
2. **Labels and sample table**, with unit tests on synthetic reading series;
   then the coverage report per horizon.
3. **Tier 1** and the evaluation harness.
4. **Tier 2:** features and training.
5. **Replay for level A:**
   - NIBP emitted as discrete readings, not held every second
   - level-A workload profile
   - replay cases drawn from the test split
6. **Flink raw-series mode and model server** (`ioh-model`, `/profile`,
   `ioh-run --model`); parity check.
7. **Tier 3:** the CNN, under the kill criterion.
8. **Resource runs:** threshold, gbm and cnn, plus the stub as reference, at 1
   and 4 cases.
9. **Write-up:** one table of performance next to resources. It notes the
   latency budget (the cuff cycle dominates, then stride, model and
   pipeline), and that K2/K3 would make three model calls per window.

## Verification

- `uv run pytest`, `mvn test`
- the dataset coverage report, and `metrics.json` with CIs per tier
- the parity check, served against offline
- the resource runs recorded with commit and config
- `git check-ignore -v data/models` before any commit
