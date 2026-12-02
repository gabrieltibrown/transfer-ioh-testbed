# Sprint 09-10 results (validation only)

All numbers are validation AUPRC (higher is better), averaged over the three
horizons (2.5, 5 and 10 min) unless marked. ">75" is AUPRC at 5 min on the
hard subset where the last pressure was above 75. Networks are the mean of
three seeds. The test patients have not been scored yet. Raw records:
`results/models/{seq,seq_t2,seq_b_*}/` (gitignored); copies of the summaries
are in `results/`. Runs record their commit in `runs.jsonl`; the hybrid and
level-B runs ran on f380b96 plus the `--tier2` and label changes committed
in 9f33547 and 9da8fe4.

## 1. Why the tier 3 CNN lost (`ioh-exp`, level A, 5-min AUPRC)

| Experiment | AUPRC | >75 |
|---|---|---|
| CNN on 60 s ECG and pleth, plus last cuff MAP | 0.237 | 0.06 |
| Gradient boosting, tier 2 features | 0.359 | 0.21 |
| Tier 2 plus beat features from the waveforms | 0.359 | 0.20 |
| Beat features only | 0.173 | 0.10 |
| Small network (MLP) on the tier 2 features | 0.365 | 0.20 |
| CNN at 25% / 50% of the data | 0.151 / 0.201 | |
| Gradient boosting at 10% / 25% / 50% of the data | 0.276 / 0.309 / 0.323 | |
| Larger CNN | 0.26-0.29 | 0.06-0.07 |

The waveforms add nothing at this task. A network does as well as gradient
boosting once it gets the same inputs. The CNN lost on inputs, not on being a
network.

## 2. Level A: whole-case sequence networks vs tier 2

| Model | 2.5 / 5 / 10 min | Mean | >75 |
|---|---|---|---|
| Rule (last cuff MAP) | 0.232 / 0.295 / 0.360 | 0.296 | 0.048 |
| Gradient boosting, tier 2 | 0.309 / 0.370 / 0.429 | 0.369 | 0.236 |
| Gradient boosting, tier 2, plus 484 extra training patients | 0.332 / 0.363 / 0.448 | 0.381 | 0.250 |
| Step network, no memory | 0.244 / 0.323 / 0.412 | 0.326 | 0.127 |
| TCN | 0.306 / 0.370 / 0.444 | 0.373 | 0.184 |
| GRU 64 | 0.311 / 0.382 / 0.467 | 0.387 | 0.193 |
| GRU 128x2, auxiliary targets | 0.334 / 0.396 / 0.464 | 0.398 | 0.199 |
| GRU 256x2 | 0.343 / 0.406 / 0.468 | 0.406 | 0.202 |
| GRU 128x2 plus extra patients | 0.347 / 0.407 / 0.469 | 0.408 | 0.238 |
| GRU 256x2 plus extra patients | 0.349 / 0.408 / 0.472 | 0.409 | 0.215 |
| GRU 128x2 with tier 2 features at every step | 0.341 / 0.407 / 0.472 | 0.407 | 0.229 |
| Same, plus extra patients | 0.341 / 0.403 / 0.475 | 0.406 | 0.246 |

Paired patient bootstrap (147 validation patients, 1000 resamples), GRU minus
gradient boosting, mean AUPRC:

| GRU | Reference | Difference | 95% CI |
|---|---|---|---|
| 128x2 | tier 2 | +0.029 | +0.002 to +0.053 |
| 256x2 | tier 2 | +0.036 | +0.008 to +0.063 |
| 128x2 plus extra patients | tier 2 | +0.038 | +0.009 to +0.069 |
| 128x2 plus extra patients | tier 2 plus extra patients | +0.027 | -0.001 to +0.056 |
| 256x2 plus extra patients | tier 2 plus extra patients | +0.028 | +0.003 to +0.054 |
| hybrid 128x2 | tier 2 | +0.038 | +0.011 to +0.064 |
| hybrid 128x2 plus extra patients | tier 2 plus extra patients | +0.025 | -0.003 to +0.056 |

On the >75 subset no GRU is clearly better or worse than gradient boosting
(differences -0.04 to +0.01, all intervals include zero).

The intervals are optimistic: about a dozen configurations were compared on
these same validation patients. The test set decides.

## 3. Arterial-line cohort (level B, 800 cases)

Cuff label (K1), mean AUPRC:

| Inputs | Rule | Gradient boosting | GRU 128x2 | 50/50 blend |
|---|---|---|---|---|
| Level A only | 0.296 | 0.372 | 0.410 | 0.415 |
| Level A plus arterial line | 0.296 (cuff) | 0.431 | 0.478 | 0.488 |

Arterial label (MAP below 65 for a minute), mean AUPRC:

| Inputs | Rule | Gradient boosting | GRU 128x2 | 50/50 blend |
|---|---|---|---|---|
| Level A only | 0.122 (cuff) | 0.164 | 0.181 | 0.181 |
| Level A plus arterial line | 0.378 (art MAP) | 0.462 | 0.435 | 0.477 |

The cuff-label validation set is small (161 patients with labelled points;
the GRU vs gradient boosting interval is -0.06 to +0.17). On the arterial
label gradient boosting beats the GRU (-0.028, CI -0.050 to -0.008).

## 4. Patient data as the GRU's starting state (level A)

GRU 128x2 with auxiliary targets, three seeds each, mean AUPRC:

| Patient data | 2.5 / 5 / 10 min | Mean | Seed spread | >75 |
|---|---|---|---|---|
| At every step (as before) | 0.325 / 0.388 / 0.455 | 0.389 | 0.013 | 0.191 |
| Only sets the starting state | 0.311 / 0.377 / 0.448 | 0.379 | 0.015 | 0.202 |
| Both | 0.314 / 0.380 / 0.450 | 0.382 | 0.014 | 0.187 |

No gain; the differences are within the seed-to-seed spread.

## 5. CNNs on the arterial waveform (level B, `ioh-cnn-art`)

60 s windows at 50 Hz, arterial waveform kept in mmHg; plus the last cuff MAP
and its age. Mean AUPRC of the three seeds' averaged predictions (single-seed
mean in brackets). Baselines from section 3, same validation patients.

| Model | Cuff label | Arterial label |
|---|---|---|
| CNN, ECG and pleth only | 0.186 (0.178) | 0.137 (0.132) |
| CNN, arterial waveform only | 0.307 (0.278) | 0.385 (0.373) |
| CNN, arterial plus ECG and pleth | 0.288 (0.247) | 0.351 (0.330) |
| Rule, current arterial MAP | | 0.378 |
| Gradient boosting, arterial numbers | 0.431 | 0.462 |
| GRU, arterial numbers | 0.478 | 0.435 |

The arterial waveform lifts the CNN a lot over ECG and pleth, but only to the
level of reading the current arterial MAP. Adding ECG and pleth to it hurts.
The cuff label has only about 5,900 training points, too few for these CNNs.
