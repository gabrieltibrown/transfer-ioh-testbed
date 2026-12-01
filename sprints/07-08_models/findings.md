# Sprint 07-08 findings: three K1 models on the pipeline

Facts and measured numbers. The plan as executed is `plan.md`; the short
version for readers outside the project is `report.md`. Every result file under
`results/` records the commit and the split hash that produced it.

## Scope as executed

- The task follows the PhD students' K1 concept (`k1_k3_forecasting_concept.pdf`,
  2026-10-14) at **monitoring level A**: cuff pressure (NIBP) plus continuous
  standard monitoring, no arterial line as input or ground truth. K2, K3 and
  drug data are out of scope. The concept's conventions are adopted: 30 s grid,
  horizons 2.5/5/10 min, intubation to end of anaesthesia minus 10 min,
  60/20/20 split by subject.
- Order changed twice against the first plan: tier 3 was trained before the
  pipeline work, and the planned 8-run resource sweep was replaced by the
  parity runs plus one 4-case check, because 1-4 cases do not load the server
  enough to show anything a calculation cannot (see Resources).

## Cohort

`ioh-dataset` (`src/ioh_testbed/models/dataset.py`).

| Item | Value |
|---|---|
| Eligible by track list and clinical table | 2,353 (NIBP, ECG II, pleth and EtCO2 present; no `SNUADC/ART`; general anaesthesia; age >= 18) |
| Accepted | 800, random order with seed 0 |
| Rejected on content | 12: ECG at 100 Hz (6), fewer than 6 NIBP readings (4), network reset (2) |
| Stored | 1.7 GB under `data/models/` (gitignored), about 2 MB per case |
| Split | 501 / 147 / 152 cases (train / val / test), by `subjectid`; a subject's part depends only on a hash of its id |

- VitalDB stores NIBP as SBP/DBP/MAP repeated every 2 s with no measurement
  time. A reading is a change of the joint value, timed at its first
  appearance (`replay.packetize.group_readings`, used by both the cohort
  builder and replay). Two identical consecutive readings merge into one.
- The concept's cardiac-bypass exclusion is a no-op: VitalDB has no cardiac
  surgery department ("Thoracic surgery" is lung resection).
- In arterial-line cases the cuff is mostly off (median 8 readings per case in
  the 50 sprint 01-02 cases); in level-A cases it cycles every 1-2.5 min. This
  is why the cohort excludes arterial-line cases rather than ignoring the line.

## Labels

`ioh-labels` (`models/labels.py`), per (case, t, h). Coverage:
`results/coverage.json`.

- Intubation: first time EtCO2 >= 20 mmHg for 60 s, a gap > 10 s breaking the
  hold. Detected in all 800 cases.
- Valid grid point: local median NIBP interval within +-15 min <= 5 min, and
  last reading >= 65. Label 1 if any reading in (t, t+h] has MAP < 65, 0 if
  readings exist there and all are >= 65, masked otherwise. Readings with MAP
  outside 20-200 or SBP <= DBP are dropped first (our addition).

| | Value |
|---|---|
| Grid points / valid | 190,497 / 162,275 (85%) |
| Invalid because | last reading < 65: 19,623; sparse NIBP: 9,761; no reading yet: 84 |
| Episodes in span | 1,550 (276 in test) |
| Median time since last reading at a valid point | 74 s |

| Horizon | Positive rate train / val / test | Masked | Positive rate, last reading > 75 |
|---|---|---|---|
| 2.5 min | 4.8 / 4.7 / 5.0% | ~5% | 1.3% |
| 5 min | 8.1 / 8.0 / 8.5% | ~1% | 3.1% |
| 10 min | 12.8 / 13.2 / 13.7% | < 1% | 6.3% |

## Evaluation

`models/evaluate.py`, shared by all tiers. AUPRC (primary), AUROC, Brier,
ECE (10 equal-count bins), each with 95% CIs from 200 case-level bootstrap
resamples. Strata: right after a reading vs between readings, post-induction
(< 15 min after intubation) vs later, last reading > 75. Event level: the
threshold that flags 80% of positive validation points, applied unchanged to
test; an episode counts as detected if a valid point in [onset - h, onset)
alarms; lead time is onset minus the start of that alarm run; an alarm run is
false if no onset follows within h of its end. Lead times are against the
reading below 65, which can trail the true drop by up to one cuff cycle.

## Results on the test patients

### Discrimination and calibration

| Model | h | AUPRC [95% CI] | AUROC [95% CI] | Brier | ECE | AUPRC, last > 75 |
|---|---|---|---|---|---|---|
| Last reading | 2.5 | 0.267 [0.23-0.31] | 0.861 [0.83-0.88] | 0.041 | 0.017 | 0.028 |
| | 5 | 0.340 [0.30-0.39] | 0.818 [0.79-0.84] | 0.066 | 0.028 | 0.054 |
| | 10 | 0.421 [0.37-0.47] | 0.792 [0.76-0.81] | 0.100 | 0.046 | 0.095 |
| Trend (last 3) | 2.5 | 0.166 [0.14-0.20] | 0.782 [0.75-0.81] | 0.045 | 0.018 | 0.035 |
| | 5 | 0.203 [0.17-0.24] | 0.713 [0.68-0.74] | 0.074 | 0.029 | 0.063 |
| | 10 | 0.246 [0.20-0.28] | 0.652 [0.62-0.67] | 0.115 | 0.044 | 0.093 |
| GBM, all inputs | 2.5 | 0.322 [0.28-0.38] | 0.903 [0.88-0.92] | 0.039 | 0.016 | 0.166 |
| | 5 | 0.419 [0.37-0.47] | 0.883 [0.86-0.90] | 0.060 | 0.009 | 0.260 |
| | 10 | 0.504 [0.44-0.56] | 0.858 [0.83-0.88] | 0.089 | 0.024 | 0.334 |
| **GBM, no timing inputs (served)** | 2.5 | 0.333 [0.29-0.39] | 0.904 [0.88-0.92] | 0.039 | 0.009 | 0.169 |
| | 5 | 0.399 [0.35-0.45] | 0.874 [0.85-0.90] | 0.061 | 0.011 | 0.249 |
| | 10 | 0.507 [0.45-0.56] | 0.860 [0.83-0.88] | 0.089 | 0.016 | 0.330 |
| CNN | 2.5 | 0.178 [0.15-0.22] | 0.792 [0.75-0.83] | 0.050 | 0.043 | 0.037 |
| | 5 | 0.234 [0.20-0.28] | 0.757 [0.72-0.79] | 0.082 | 0.063 | 0.065 |
| | 10 | 0.309 [0.26-0.36] | 0.724 [0.68-0.76] | 0.123 | 0.089 | 0.101 |

Chance AUPRC equals prevalence: 0.050 / 0.085 / 0.137 overall, 0.013 / 0.032 /
0.062 when the last reading is > 75. Always predicting the prevalence scores a
Brier of 0.048 / 0.078 / 0.118.

### Event level (operating point: 80% of positive val points flagged)

| Model | h | Episodes detected | Median lead | False alarms / h |
|---|---|---|---|---|
| Last reading | 5 | 94% | 280 s | 2.1 |
| Trend | 5 | 93% | 284 s | 3.9 |
| GBM, no timing | 5 | 93% | 259 s | 2.6 |
| CNN | 5 | 94% | 224 s | 5.1 |

At this operating point all models catch most episodes a few minutes ahead;
they differ in false alarms. The point-level ranking (AUPRC) is where tier 2's
advantage shows, so a lower-false-alarm operating point would separate them
more. Not yet computed.

### Reading the results

- The last cuff reading alone is four times better than chance. Its skill is
  almost entirely "pressure is already low": with the last reading > 75 it is
  close to chance (0.054 vs 0.032).
- Extrapolating a line through the last three readings is worse than the last
  reading, at every horizon: cuff noise dominates three-point slopes.
- Tier 2 is better at every horizon and in every stratum, and is the only
  model with real skill when the last reading is > 75 (0.25, about 8x chance).
  Most important inputs (permutation, 5 min, served variant): current SBP/DBP/MAP,
  lowest reading in the last 10 min, minutes since intubation, lowest reading
  in the last 30 min, mean EtCO2, change between the last two readings, age.
- Informative sampling check: removing the three inputs that reveal when the
  cuff was triggered (time since reading, interval between readings, readings
  in 10 min) changes AUPRC by -0.02 to +0.01, inside the CIs. Tier 2's gain is
  not an artefact of clinicians triggering extra readings. The served tier 2
  is the variant without them.
- Tier 3 is worse than the last reading and badly calibrated (Brier above the
  prevalence baseline). It peaked at epoch 3 (val AUPRC 0.226 at 5 min) and
  early stopping ended training at epoch 6, in 5.5 min on the M2 GPU. This is
  a result about this network, not about waveforms in general: each window is
  z-scored, which removes absolute pleth amplitude (deliberately, VitalDB's
  pleth gain is unreliable), and training was short.

## Pipeline changes

| Change | Where |
|---|---|
| Numeric emit modes: `held` (as before), `observed` (source observation times), `reading` (one record per NIBP reading, the three components as one group) | `replay/config.py`, `replay/schedule.py`, `replay/packetize.group_readings` |
| Level-A workload: ECG 500, pleth 125, CO2 and AWP 62.5; NIBP as readings; HR, SpO2, pleth HR, EtCO2, RR, BIS, TV, MV, PEEP, PIP as observed; about 4 records/s per case at the 10 s packet | `configs/workload/level_a.yaml` |
| Replay manifest: 8 test-split cases, >= 1 h, intubated within 20 min, most 5-min positives first | `src/ioh_testbed/replay/manifest_level_a.json` |
| Flink raw mode `--raw LABEL:LOOKBACK_MS,...`: per case, one copy of the recent records of each forwarded label in keyed state; every 30 s of event time (timer at each grid time, fired by the watermark) the model gets the records reaching into its lookback | `RawBuffer`, `RawSeriesFunction`, `RawPacket` in `src/flink/` |
| Model server `ioh-model --model rule\|gbm\|cnn`: stub contract plus `/profile`; same feature code as training; per-case intubation state and static lookup | `inference/model_server.py` |
| `ioh-run --model`, `--manifest`; analysis counts every raw-mode ok prediction | `benchmark/run.py`, `benchmark/analyze.py` |
| Parity check `ioh-parity` | `models/parity.py` |

Why a process function and not a sliding window in raw mode: a sliding window
holds one copy of each record per overlapping window. A 30 min window sliding
every 30 s would hold 60 copies; for 500 Hz ECG that is hundreds of MB per case.

Replay against the training data: for 4 replay cases over 30 min, every NIBP
reading and every HR observation emitted by replay equals the stored training
data in time and value (16/16, 14/14, 14/14, 23/23 readings; 899, 852, 679,
884 HR observations).

## Parity: served against offline

Two test cases (3482, 3721), 900 s each, live pipeline. The offline reference
is the training path at the same case time (window end mapped back with the
replay's `t0_wall`). Results: `results/parity_{rule,gbm,cnn}.json`.

| Model | Predictions compared | Max abs difference | Median |
|---|---|---|---|
| Rule | 165 | 0 | 0 |
| GBM (no timing) | 180 | 0 | 0 |
| CNN | 165 | 0.017 | 0.0006 |

The CNN difference comes from the stored training waveforms being float16
(to fit the cohort on disk) while replay sends full precision: the network
input differs by at most 0.0014 after normalisation. A one-millisecond shift
in packet start, the other candidate, changes the input by 0. Offline training
and evaluation both used the float16 data, so no performance number is
affected.

What the parity runs caught:
1. Tier 2 crashed before a case's first cuff reading (HTTP 500 on the first
   window). Fixed with a test.
2. In raw mode only forwarded labels scheduled grid times, so the rule model
   (NIBP only) predicted once per cuff reading, and its latency fields
   described a reading up to 2 min old (window wait 20 s, staleness 29 s).
   Now every record of a case schedules its grid time, and the latency fields
   describe the records that completed the grid interval. Rule run repeated:
   60 predictions in 900 s for 2 cases, T_pipeline p50 1.30 s. The GBM and CNN
   parity runs predate this change; their latency numbers use the newest
   forwarded record, which for them arrives every 2 s, so the difference is
   small but the rule and the others are not strictly comparable.
3. The Java HTTP client tried an HTTP/2 upgrade on every inference call; it
   now uses HTTP/1.1.

## Resources

`results/resources.json`, built by `results/tabulate_resources.py` from the
parity runs and one 4-case GBM run (`conc4-gbm`). Laptop profile, 5 GB Docker
VM, model server on the host with 2 worker threads.

| | Rule | GBM | CNN | GBM, 4 cases |
|---|---|---|---|---|
| T_pipeline p50 / p99 | 1.30 / 1.82 s | 2.03 / 3.14 s | 1.85 / 2.02 s | 2.17 / 2.55 s |
| Service time p50 / p99 | 0.4 / 2.2 ms | 158 / 920 ms | 15 / 67 ms | 139 / 422 ms |
| CPU per request | 0.5 ms | 78 ms | 6.7 ms | 65 ms |
| First request (warm-up) | 1.6 ms | 909 ms | 37 ms | |
| Request size | 0.4 KB | 29 KB | 730 KB | 26 KB |
| Flink state per case | 15 KB | 99 KB | 258 KB | 89 KB |
| Model server RSS | 117 MB | 187 MB | 325 MB | 195 MB |
| Queue wait at the server, max | ~0 | ~0 | ~0 | 297 ms |
| Progress lag, worst case p50 | < 0.3 s | < 0.7 s | < 0.9 s | < 0.5 s |

- About 1.3 s of every T_pipeline is the floor from sprint 03-06 (watermark
  bound 500 ms plus idleness 1000 ms on the waveform split).
- Tier 2 is the expensive model at serving time, not tier 3. Each request runs
  three HistGradientBoosting models (one per horizon) of up to 400 trees, and
  scikit-learn predicts tree by tree from Python: about 22 ms per request on
  an idle host, 140-160 ms next to Kafka and Flink. A compiled tree runtime
  would likely cut this by an order of magnitude. Model cost depends on how a
  model is served as much as on its complexity.
- Tier 3 is cheap to compute (0.7 ms forward pass on CPU, 15 ms per request
  with JSON parsing and window preparation) and expensive to feed: 730 KB per
  request as JSON, 258 KB of Flink state per case, every 30 s.
- 2 vs 4 cases: GBM service time did not degrade, but requests queued (max
  297 ms). All cases share the epoch-aligned 30 s grid, so their predictions
  fire in the same instant and the last one waits for the others. Sprint 03-06
  saw the same burst with the stub (20 cases drained in about 2 s).
- Estimate, not measured: with 2 worker threads acting like 1-2 workers
  (140 ms wall against 65 ms CPU per request), the last of N cases in a burst
  waits about N x 0.14 s / (1 to 2): 1.5-3 s extra at 20 cases. A burst stops
  clearing within the 30 s slide at roughly 200-400 cases. Warning time is lost
  to the burst well before the server saturates. Remedies are staggering the
  grid per case, more workers, or a faster runtime.
- The Flink TaskManager sat at 1.5-1.75 GB of its 2 GB limit in every run,
  including the rule with 15 KB of state per case: JVM heap growth, not model
  state. To be checked before larger runs.

## Limitations

- **Labels:** a single cuff reading < 65 is an event, with no confirmation.
  Cuff artefacts become positives. This caps every model and is inherent to the
  concept's definition.
- **Eligibility looks ahead:** the density rule uses readings up to 15 min
  after t, and intubation is known 60 s after it happens. Fine for choosing
  evaluation points; not a rule the live system can apply. Live runs produce
  predictions at points the offline evaluation excludes.
- **Live state:** tier 2 needs minutes since intubation, so the model server
  must see a case from its start. Replays must start at 0 (not the console's
  start-at), and in production the per-case state has to survive restarts or be
  rebuilt from history.
- **Static data** (age, ASA, department) comes from the VitalDB clinical table
  by case id. At Charité it would come from another system with its own delay.
- **Our implementations of the concept's rules** (intubation, density,
  de-duplication) are written from the concept, not from the PhD students'
  code; counts may differ. Their split file and code would settle it.
- **Replay cases** were chosen for many positives: fine for parity and load,
  not representative for alarm rates. All accuracy numbers come from the
  offline test set.
- **Operating point:** one point (80% of positive val points). A low-false-alarm
  point is still to be computed.
- **Load:** at most 4 concurrent cases were replayed. Capacity beyond that is
  an estimate.
