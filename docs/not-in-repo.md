# What is deliberately not in the GitHub repo

State on 2026-12-21, before moving to a new computer. Everything listed here
was copied to the USB handover drive (`ioh-handover/`) except `.venv`.

## Inside the project folder, ignored by git

| Path | Size | What it is | Why not in git | Rebuild |
|---|---|---|---|---|
| `data/` | 15 GB | VitalDB-derived data (see breakdown below) | patient-level physiological data; size | see below |
| `results/` | 273 MB | per-run scratch output: trained weights (`results/models/**.pt`), validation predictions (`*_val.npy`), run logs, testbed run folders (`results/<run_id>`, `parity-*`, `demo*`) | large binaries; curated numbers are copied into `sprints/*/results/` | retraining all models takes days on the laptop; copy instead |
| `CLAUDE.md` | 4 KB | project instructions for Claude Code | ignored by design (`.gitignore`: local agent instructions) | copy from the USB |
| `.venv/` | 1.1 GB | Python environment | machine-specific | `uv sync` |
| `src/ioh_testbed/demo/web/node_modules/`, `dist/` | 64 MB | demo front-end dependencies and build | build output | `cd src/ioh_testbed/demo/web && npm install && npm run build` |
| `src/flink/target/` | 24 MB | Flink job jar | build output | `docker compose --env-file src/compose/profiles/laptop.env -f src/compose/docker-compose.yml --profile build run --rm flink-build` |
| `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `.DS_Store` | small | caches | noise | automatic |
| `Transfer Model PhD Student Meeting Notes.rtf` | small | meeting notes (untracked) | personal notes | copy from the USB |

### `data/` breakdown

| Path | Size | Content | Rebuild |
|---|---|---|---|
| `data/models/*.npz`, `index.json`, `rejected.json` | ~1.7 GB | level A cohort: 800 VitalDB cases without arterial line (cuff, numerics, ECG II 500 Hz, pleth) | `uv run ioh-dataset --n-cases 800` (~20 min+, resumable, needs internet) |
| `data/models_b/*.npz`, `index.json`, `rejected.json` | ~1.7 GB | level B cohort: 800 cases with arterial line | `uv run ioh-dataset --level b --n-cases 800 --out data/models_b` |
| `data/vitaldb/*.parquet` | 1.0 GB | raw VitalDB case files cached for live replay | `uv run ioh-dataset --replay-manifest 8` |
| `data/models/samples.parquet` | small | K1 cuff labels, level A | `uv run ioh-labels` |
| `data/models_b/samples.parquet`, `samples_art.parquet` | small | cuff labels and arterial labels, level B | `uv run ioh-labels --data data/models_b --split sprints/09-10_beyond_gbm/split_b.json --out data/models_b/samples.parquet`; `uv run ioh-labels-art --data data/models_b --out data/models_b/samples_art.parquet` |
| `data/models/features_tier2.parquet` | 41 MB | gradient boosting features | `uv run ioh-tier2` |
| `data/models/seq`, `seq_t2`, `data/models_b/seq_*` | ~0.9 GB | 30 s step arrays for the GRUs (`seq_{label}_{inputs}`: label cuff/art, inputs a = cuff only, ab = with arterial line); `seq_art_ab/forecast.npz` = forecast targets | `uv run ioh-seq prepare ...` with the matching `--data/--samples/--root/--numerics`; `uv run ioh-forecast targets` |
| `data/models/windows_tier3.f16` (+ json) | 2.7 GB | CNN waveform windows, level A | rebuilt by `uv run ioh-tier3` |
| `data/models/exp/` | 4.6 GB | waveform windows and beat features of the diagnosis experiments | `uv run ioh-exp prepare` (~10 min) |
| `data/models_b/windows_cnn_art.f16` (+ parquet) | 2.3 GB | arterial-waveform CNN windows | `uv run ioh-cnn-art windows` |
| `data/explainer/*.npz` | 17 MB | 500 Hz ECG re-fetched for the explainer pages | re-fetched by the export scripts |

The exact options used for each `prepare` run are recorded in the run logs
(`data/models_b.log`, `results/models/*.log`) and in the `data`/`config`
fields of each `runs.jsonl` row.

## Outside the project folder

| What | Where on the old machine | On the USB |
|---|---|---|
| signed proposal PDF (kept out of the repo on purpose, see `CLAUDE.md`) | `~/Documents/transfer-ioh-proposal.pdf` | `outside-repo/` |
| thesis folder | `~/Documents/thesis/` | `outside-repo/thesis/` |
| Claude Code conversation history of this project | `~/.claude/projects/-Users-gabriel-brown-Documents-transfer-ioh-testbed/*.jsonl` | `claude/` |
| Claude Code memory notes | same folder, `memory/` | `claude/memory/` |
| global Claude conventions | `~/.claude/CLAUDE.md` | `claude/global-CLAUDE.md` |
| sprint 07-08 plan file | `~/.claude/plans/` | `claude/plans/` |
| claude.ai artifact pages (work account, will become inaccessible) | claude.ai | `artifacts/` |

## Not copied on purpose

- `.venv/`: rebuild with `uv sync`.
- `~/.claude/settings.json` and synced skills: configured for the work organisation.
- Docker images and volumes: rebuilt by `docker compose ... up` and the
  `flink-build` profile.
- The test split has never been scored; nothing about it needs saving.
