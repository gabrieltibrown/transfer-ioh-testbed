# Quickstart on a new machine (for Claude Code and for me)

Written 2026-12-21 when the project moved off the old work laptop. Read this
first, then `CLAUDE.md` (project rules), `proposal.txt` (research questions)
and `README.md` (how to run the pipeline).

## 1. Restore the project

The USB handover drive has `ioh-handover/` with:

```
transfer-ioh-testbed/   full project folder incl. .git, data/ (15 GB), results/, CLAUDE.md; no .venv
outside-repo/           thesis/, transfer-ioh-proposal.pdf, meeting notes
claude/                 conversation history, memory, global CLAUDE.md, plan, RESUME.md
artifacts/              the three claude.ai pages as local files
QUICKSTART.md           this file;  NOT_IN_REPO.md  what git does not hold
```

1. Copy `ioh-handover/transfer-ioh-testbed` to e.g. `~/Documents/transfer-ioh-testbed`.
   (Alternative: `git clone` from GitHub, then copy `data/`, `results/` and
   `CLAUDE.md` from the USB into the clone. Those three are not in git.)
   The USB is exFAT, which drops file permissions, so after copying from it
   `git status` shows every file as modified (mode 100644 -> 100755, no content
   change). Fix with `git config core.fileMode false`, or `git checkout -- .`
   to restore the modes.
2. Git remote: the old machine used an SSH host alias. Either add the alias in
   `~/.ssh/config` (`Host github.com-personal`, `HostName github.com`, your key)
   or run
   `git remote set-url origin git@github.com:gabrieltibrown/transfer-ioh-testbed.git`.
   Check with `git fetch && git status`.
3. Python: install `uv`, then `uv sync` (creates `.venv` from `uv.lock`).
4. Check: `uv run pytest` (161 unit tests pass; e2e tests are opt-in), then
   `uv run ioh-forecast summary` and `uv run ioh-seq summary` should print the
   result tables from `results/`.
5. Only needed for the streaming testbed (replay -> Kafka -> Flink -> model server):
   Docker Desktop with at least 5 GB for its VM, then
   `docker compose --env-file src/compose/profiles/laptop.env -f src/compose/docker-compose.yml --profile build run --rm flink-build`
   (Flink jar) and `... up -d --wait`. Demo front end: Node 18+,
   `cd src/ioh_testbed/demo/web && npm install && npm run build`.
6. Optional: restore the Claude conversation, see `claude/RESUME.md` on the USB.

## 2. Where the work stands

Repo `gabrieltibrown/transfer-ioh-testbed`. Branches stack in a line, each
containing the previous one:

```
main -> sprint/07-08-models (PR #5, open) -> exp/dl-diagnosis -> exp/seq-models -> exp/forecast   <- latest
```

Work on `exp/forecast` or branch from it. Tags exist for sprint/01-02,
03-06, 07-08; none yet for 09-10 or 11-12. No PRs yet for the three `exp/` branches.

| Sprint | Folder | Content |
|---|---|---|
| 01-02, 03-06 | `sprints/01-02_*`, `03-06_*` | replay harness, Kafka, Flink, stub, interface, latency benchmark (merged) |
| 07-08 | `sprints/07-08_models` | K1 (cuff MAP < 65 within 2.5/5/10 min) on VitalDB level A: rule, gradient boosting (tier 2), CNN on ECG+pleth (tier 3); resource runs in the testbed |
| 09-10 | `sprints/09-10_beyond_gbm` | why deep learning lost (diagnosis), sequence GRU over the whole case beats GBM; arterial-line cohort (level B); static-init GRU (no gain); CNN on arterial waveform; GRU served statefully in the testbed; explainer pages |
| 11-12 | `sprints/11-12_forecast` | arterial MAP forecast GRU (direct 20-step quantile head); last-layer Laplace on the cuff-only GRU; explainer and presentation pages |

Each sprint folder has `results.md` (or `report.md`) with the numbers and the
commit that produced them. Every result row records git commit and config.

Headline validation numbers (test set never scored):

- Level A, cuff label, AUPRC 5 / 10 min: GRU `gru_big_more` 0.407 / 0.469, GBM 0.370 / 0.429 (bootstrap diff +0.038 [0.009, 0.069]).
- Arterial cohort, arterial label, AUPRC 5 / 10 min: forecast GRU (risk read off the fan) 0.465 / 0.488 vs risk-only arterial GRU 0.428 / 0.470; diff +0.037 [0.020, 0.052] at 5 min.
- Forecast error 5 / 10 min: 5.0 / 6.5 mmHg vs 5.5 / 7.0 for last value held. 80% band coverage ~80% overall but 52% before drops.
- Laplace last layer: AUPRC unchanged, intervals ~1 pt at 5 min, uncertainty unrelated to seed spread (rho -0.03). Negative result.
- Testbed (1 case, 15 min, laptop profile), served time per prediction: rule 0.4 ms, GBM 158 ms, CNN 15 ms, GRU 56 ms; GRU offline step 0.44 ms, so most is server overhead.

## 3. Open tasks, roughly in priority order

1. Arterial labels: flush/zeroing artefacts pass `clean_art` and create false events (e.g. validation case 3532, minutes 9.5 to 15, values 29 and 23 mmHg). Measure how many arterial events start with an implausible jump; tighten the filter and re-run if more than a few percent.
2. Forecast as a training signal: pretrain a cuff-only (level A inputs) GRU to forecast arterial MAP on the arterial cohort, then fine-tune on the cuff label for all patients; compare with `gru_big_more`.
3. Forecast band too narrow before drops (truth below the 10% line 44% of the time vs 10%). Conformal by current MAP level did not help. Ideas: weight near-65 moments, more tail quantiles.
4. Decoder RNN forecast (autoregressive, sampled futures): deferred by the user.
5. Model uncertainty via seed ensembles instead of Laplace.
6. Testbed: served time far above offline compute (GRU 0.44 vs 56 ms, CNN 0.67 vs 15 ms); also `t_intubation_s` was None in the GRU testbed runs. Unexplained.
7. At the end: score the chosen models plus all baselines on the test split once; write up; open PRs for `exp/dl-diagnosis`, `exp/seq-models`, `exp/forecast`; tag sprints 09-10 and 11-12.

## 4. Working conventions (from CLAUDE.md files and the user)

- `uv` only; `uv run ...`. Work on branches, land via PR. Small commits, short imperative messages.
- No AI attribution anywhere in git (no Co-Authored-By trailer, no "Generated with" footer). No em or en dashes in commit messages, PR titles or bodies.
- `sprints/NN-MM_*` folders are append-only; never edit a past sprint's files.
- Never commit `data/` or raw physiological files; check `git check-ignore -v <path>` before bulk adds.
- Every result records git commit and config path. Test set is scored once, at the end.
- Latency as percentiles. Pipeline latency, event-time staleness and per-case progress lag are distinct metrics.
- The user: check in after each step on long tasks; explain plainly (non-specialist reader); presentation pages understated, plain headings, small type, analytical wording. Use they/them.

## 5. Useful entry points

| Task | Command |
|---|---|
| sequence models (level A / B) | `uv run ioh-seq prepare|baseline|run|summary|ensemble|compare` (`src/ioh_testbed/models/seq.py`) |
| forecast GRU | `uv run ioh-forecast targets|baselines|run|summary|compare` (`models/forecast.py`) |
| Laplace last layer | `uv run ioh-laplace` (`models/laplace.py`) |
| arterial labels | `uv run ioh-labels-art` (`models/labels_art.py`) |
| CNN on arterial waveform | `uv run ioh-cnn-art windows|run|summary` |
| testbed run with a model | `uv run ioh-run --workload configs/workload/level_a.yaml --scenario configs/scenarios/dwc_10s.yaml --pipeline configs/pipeline/laptop.yaml --duration 900 --model gru --manifest src/ioh_testbed/replay/manifest_level_a.json --run-id <id>` |
| explainer data | `sprints/11-12_forecast/explainer/export.py`, `sprints/09-10_beyond_gbm/explainer/export.py`, `export_perf.py` |
