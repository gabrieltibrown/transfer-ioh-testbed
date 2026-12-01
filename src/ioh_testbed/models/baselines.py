"""Tier 1: rules an anaesthetist could apply in their head (K1 mandatory baselines).

- ``last_map``: the last cuff MAP at or before t; lower means more risk.
- ``trend``: a straight line through the last three cuff readings (within
  15 min), extended to t + h; lower predicted MAP means more risk. With fewer
  than two recent readings it falls back to the last reading.

Neither learns anything. Their scores are turned into probabilities by Platt
scaling fitted on the training patients, so calibration can be reported.

    uv run ioh-tier1          # writes sprints/07-08_models/results/tier1.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ioh_testbed.benchmark.stamp import file_digest, git_provenance
from ioh_testbed.models.evaluate import CaseEvents, evaluate_scores
from ioh_testbed.models.labels import HORIZONS_S, Readings, clean_readings, episodes

TREND_READINGS = 3
TREND_LOOKBACK_S = 900.0


def last_map_score(r: Readings, t: np.ndarray) -> np.ndarray:
    i = np.searchsorted(r.t, t, side="right") - 1
    return np.where(i >= 0, -r.map[np.maximum(i, 0)], np.nan)


def trend_score(r: Readings, t: np.ndarray, horizon_s: float) -> np.ndarray:
    out = np.full(t.size, np.nan)
    last = np.searchsorted(r.t, t, side="right") - 1
    for k, (ti, li) in enumerate(zip(t, last)):
        if li < 0:
            continue
        lo = max(0, li - TREND_READINGS + 1)
        rt, rm = r.t[lo:li + 1], r.map[lo:li + 1]
        keep = rt >= ti - TREND_LOOKBACK_S
        rt, rm = rt[keep], rm[keep]
        if rt.size >= 2 and rt[-1] > rt[0]:
            slope, icept = np.polyfit(rt - rt[-1], rm, 1)
            out[k] = -(icept + slope * (ti + horizon_s - rt[-1]))
        else:
            out[k] = -r.map[li]
    return out


def load_frame(data: Path, samples_path: Path, split_path: Path):
    """Valid grid points with their split, the readings per case, and the
    episodes and monitored time per split for the event-level view."""
    split = json.loads(split_path.read_text())
    part = {c: k for k in ("train", "val", "test") for c in split[k]}
    s = pd.read_parquet(samples_path)
    s = s[s["valid"]].copy()
    s["part"] = s["caseid"].map(part)
    readings: dict[int, Readings] = {}
    events: dict[str, dict[int, CaseEvents]] = {"train": {}, "val": {}, "test": {}}
    for caseid, g in s.groupby("caseid"):
        with np.load(data / f"{caseid}.npz") as z:
            r = clean_readings(z["nibp_t"], z["nibp_sbp"], z["nibp_dbp"], z["nibp_map"])
        readings[int(caseid)] = r
        on = episodes(r)
        t0, t1 = g["t"].min(), g["t"].max()
        events[part[caseid]][int(caseid)] = CaseEvents(on[(on > t0) & (on <= t1)], span_s=len(g) * 30.0)
    return s, readings, events


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ioh-tier1", description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=Path("data/models"))
    ap.add_argument("--samples", type=Path, default=Path("data/models/samples.parquet"))
    ap.add_argument("--split", type=Path, default=Path("sprints/07-08_models/split.json"))
    ap.add_argument("--out", type=Path, default=Path("sprints/07-08_models/results/tier1.json"))
    ap.add_argument("--models", type=Path, default=Path("sprints/07-08_models/models"))
    ap.add_argument("--n-boot", type=int, default=200)
    args = ap.parse_args(argv)

    s, readings, events = load_frame(args.data, args.samples, args.split)
    frames = {"last_map": [], "trend": []}
    for caseid, g in s.groupby("caseid"):
        r, t = readings[int(caseid)], g["t"].to_numpy()
        lm = last_map_score(r, t)
        a = g.copy()
        b = g.copy()
        for h in HORIZONS_S:
            a[f"score_{int(h)}"] = lm
            b[f"score_{int(h)}"] = trend_score(r, t, h)
        frames["last_map"].append(a)
        frames["trend"].append(b)
    # Platt parameters of the last-reading rule, for the model server.
    from ioh_testbed.models.evaluate import calibrate
    lm = pd.concat(frames["last_map"], ignore_index=True)
    platt = {}
    for h in HORIZONS_S:
        tr = lm[(lm["part"] == "train") & (lm[f"y_{int(h)}"] != -1)]
        platt[str(int(h))] = calibrate(tr[f"score_{int(h)}"].to_numpy(), tr[f"y_{int(h)}"].to_numpy()).params
    args.models.mkdir(parents=True, exist_ok=True)
    (args.models / "rule_last_map.json").write_text(json.dumps(
        {"rule": "score = -last cuff MAP; p = sigmoid(a * score + b), Platt on train", "platt": platt}, indent=1) + "\n")
    results = {
        "git": git_provenance(), "split": file_digest(args.split),
        "config": {"trend_readings": TREND_READINGS, "trend_lookback_s": TREND_LOOKBACK_S,
                   "n_boot": args.n_boot, "calibration": "Platt scaling on train",
                   "operating_point": "80% of positive val points flagged"},
        "models": {},
    }
    for name, parts in frames.items():
        f = pd.concat(parts, ignore_index=True)
        results["models"][name] = evaluate_scores(f, events, HORIZONS_S, n_boot=args.n_boot)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    print(summary(results))
    return 0


def summary(results: dict) -> str:
    lines = [(f"{'model':10} {'h':>5} {'part':5} {'prev':>5} {'AUPRC':>16} {'AUROC':>16} {'>75 prev':>8} "
              f"{'>75 AUPRC':>9} {'Brier':>6} {'ep.sens':>7} {'lead':>6} {'FA/h':>5}")]
    for name, by_h in results["models"].items():
        for hk, res in by_h.items():
            for part in ("val", "test"):
                p, e = res[part]["points"]["all"], res[part]["events"]
                g75 = res[part]["points"]["last_map_gt75"]

                def ci(m, k):
                    v, c = m.get(k), m.get(f"{k}_ci")
                    return f"{v:.3f} [{c[0]:.2f}-{c[1]:.2f}]" if v is not None and c else "--"

                lines.append(
                    f"{name:10} {hk[1:]:>5} {part:5} {p['prevalence']:>5.3f} {ci(p, 'auprc'):>16} {ci(p, 'auroc'):>16} "
                    f"{g75['prevalence']:>8.3f} {(g75['auprc'] or 0):>9.3f} {p['brier']:>6.3f} {e['episode_sensitivity']:>7.2f} "
                    f"{(e['lead_time_median_s'] or 0):>5.0f}s {e['false_alarms_per_hour']:>5.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
