# Sprint 07-08 report: three real models on the pipeline

Companion files: `plan.md` (as approved and revised on 2026-12-01),
`findings.md` (all measured numbers and how they were produced), `results/`
(metrics, parity and resource files with their commit), `models/` (the trained
models), `split.json` (which patients are train, validation and test).

## Why

Until now the pipeline ended in a stub that only pretended to be a model. The
question for this sprint was what real models of different complexity cost the
pipeline, and what they buy in prediction quality. The task is the one the
TRANSFER PhD students defined for their first flowchart node (K1): will the
cuff pressure fall below 65 mmHg within the next 2.5, 5 or 10 minutes, using
only standard monitoring without an arterial line. Matching their definition
means the numbers here are directly comparable with theirs.

## What was built

- An 800-patient training set from VitalDB (public data), split by patient,
  with labels that follow the K1 concept, including its protections against
  inflated results.
- Three models, each a different load on the pipeline:
  1. **Rule:** risk from the last cuff reading. No training, almost no cost.
  2. **Gradient boosting:** about 90 inputs from the last 10-30 minutes of
     cuff, heart rate, oxygen, CO2, ventilator and depth-of-anaesthesia data,
     plus age, ASA and department.
  3. **Neural network (CNN):** the last 60 seconds of raw ECG and pulse
     oximeter waveform, plus the last cuff reading.
- The live path for them: replay now sends cuff readings once when they are
  taken; Flink can hand a model the raw recent data it needs every 30 s; a
  model server runs the three models with the same code used in training.
- A check that the live system gives the same answers as the offline models:
  identical for the rule and gradient boosting, within 0.02 for the CNN.

## What it shows

| | Rule | Gradient boosting | CNN |
|---|---|---|---|
| Quality: AUPRC at 5 min (chance 0.085) | 0.34 | **0.40** | 0.23 |
| Quality when pressure still looks fine (> 75; chance 0.032) | 0.05 | **0.25** | 0.07 |
| Episodes warned about, median warning | 94%, 4.7 min | 93%, 4.3 min | 94%, 3.7 min |
| False alarms per hour | 2.1 | 2.6 | 5.1 |
| Time per prediction (live) | under 1 ms | 140-160 ms | 15 ms |
| Data per prediction | under 1 KB | about 30 KB | about 730 KB |
| End-to-end delay (live, typical) | 1.3 s | 2.0-2.2 s | 1.9 s |

1. **A low last reading already predicts most hypotension.** The real test is
   predicting it while the pressure still looks fine. Only gradient boosting
   does that, at about eight times chance. That gain is not caused by
   anaesthetists triggering extra readings when they are worried: removing
   that information changes nothing meaningful.
2. **The raw-waveform network added nothing** over the cuff reading at this
   monitoring level. It is cheap to compute but heavy to feed: the most data
   per prediction and the most memory in Flink. A better network might do
   better; this one is the honest first attempt.
3. **The expensive model is the gradient boosting, and mostly because of how
   it is served,** not because it is complex. Its library walks hundreds of
   trees one by one. A faster runtime would remove most of the cost.
4. **Delay grows with the number of patients long before the system breaks.**
   Every patient's prediction is due at the same moment every 30 seconds, so
   requests arrive in a burst and the last patient waits for the others. With
   four patients the wait was already up to 0.3 s for gradient boosting; at
   twenty it would be roughly 1.5-3 s. That is warning time lost without any
   failure being visible. Spreading the patients' prediction times, adding
   workers or using a faster model runtime would fix it.

## What it means

- For the latency budget: a cuff measures every 1-2.5 minutes, so the
  measurement itself costs far more warning time than the pipeline (about 2 s)
  or the model. The pipeline's job is to not make that worse as patients are
  added, and the burst effect is where it starts to.
- For the PhD students: the rule is their mandatory K1 baseline, and the
  gradient boosting result shows level-A data carries real signal beyond the
  last reading. Sharing their split and rule code would make the numbers
  exactly comparable.
- For the thesis: model cost is now measured rather than assumed, and the next
  experiments (more patients, staggered prediction times, a faster runtime)
  follow directly from what was found.

## Limitations in one place

A single low cuff reading counts as hypotension, so cuff artefacts become
positives. Some evaluation rules look slightly ahead (which moments count is
decided with readings up to 15 minutes later). The live model must see each
patient from the start of the case. Patient details come from the VitalDB
table, not from a hospital system. At most four patients were replayed at once;
anything beyond is an estimate. Details in `findings.md`.

## Next

1. A low-false-alarm operating point for all models (cheap, offline).
2. Staggered prediction times per patient, measured against the burst delay.
3. A compiled runtime for the gradient boosting model, to separate model
   complexity from serving cost.
4. The deferred calibration and concurrency sweeps, now with real models.
