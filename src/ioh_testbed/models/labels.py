"""K1 labels at monitoring level A, per (case, t, h).

Follows the K1 concept (2026-10-14, sections 3-5.1):

- grid every 30 s, from intubation (first time EtCO2 >= 20 mmHg for 60 s) to
  the end of anaesthesia minus 10 min
- a grid point is valid if the local median NIBP interval (readings within
  +-15 min of t) is <= 5 min and the last reading at or before t has MAP >= 65
  (onset only; no buffer after an episode)
- label for horizon h: 1 if any reading in (t, t+h] has MAP < 65, 0 if
  readings exist there and all are >= 65, masked (-1) if none falls in it.
  The 65-70 grey zone counts as normal.

Readings with MAP outside 20-200 mmHg or SBP <= DBP are dropped as artefacts
before anything else (our addition; the concept does not specify one).

    uv run ioh-labels       # writes data/models/samples.parquet and the coverage report
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ioh_testbed.benchmark.stamp import file_digest, git_provenance

GRID_S = 30.0
HORIZONS_S = (150.0, 300.0, 600.0)
MAP_THRESHOLD = 65.0
INTUBATION_ETCO2 = 20.0
INTUBATION_HOLD_S = 60.0
ETCO2_MAX_GAP_S = 10.0  # a gap longer than this breaks the 60 s hold
END_MARGIN_S = 600.0
DENSITY_HALF_WINDOW_S = 900.0
DENSITY_MAX_INTERVAL_S = 300.0
RIGHT_AFTER_S = GRID_S  # the reading arrived within the last grid step
POST_INDUCTION_S = 900.0
MASKED = -1


@dataclass
class Readings:
    t: np.ndarray
    sbp: np.ndarray
    dbp: np.ndarray
    map: np.ndarray


def clean_readings(t, sbp, dbp, mbp) -> Readings:
    t, sbp, dbp, mbp = (np.asarray(a, dtype=float) for a in (t, sbp, dbp, mbp))
    ok = (mbp >= 20) & (mbp <= 200) & (sbp > dbp)
    order = np.argsort(t[ok], kind="stable")
    return Readings(t[ok][order], sbp[ok][order], dbp[ok][order], mbp[ok][order])


def intubation_time(t: np.ndarray, v: np.ndarray, threshold: float = INTUBATION_ETCO2,
                    hold_s: float = INTUBATION_HOLD_S, max_gap_s: float = ETCO2_MAX_GAP_S) -> float | None:
    """Start of the first run of EtCO2 >= threshold lasting hold_s, where
    consecutive observations are at most max_gap_s apart."""
    t, v = np.asarray(t, dtype=float), np.asarray(v, dtype=float)
    order = np.argsort(t, kind="stable")
    t, v = t[order], v[order]
    start = None
    prev = None
    for ti, vi in zip(t, v):
        if not np.isfinite(vi) or vi < threshold or (prev is not None and ti - prev > max_gap_s):
            start = None
        if np.isfinite(vi) and vi >= threshold:
            if start is None:
                start = ti
            if ti - start >= hold_s:
                return float(start)
        prev = ti
    return None


def grid(t_intubation: float, t_end_anaesthesia: float) -> np.ndarray:
    first = np.ceil(t_intubation / GRID_S) * GRID_S
    last = t_end_anaesthesia - END_MARGIN_S
    if last < first:
        return np.empty(0)
    return first + GRID_S * np.arange(int(np.floor((last - first) / GRID_S + 1e-9)) + 1)


def local_median_interval(rt: np.ndarray, t: np.ndarray, half: float = DENSITY_HALF_WINDOW_S) -> np.ndarray:
    """Median interval between consecutive readings inside [t - half, t + half];
    inf where fewer than two readings fall inside."""
    out = np.full(t.size, np.inf)
    lo = np.searchsorted(rt, t - half, side="left")
    hi = np.searchsorted(rt, t + half, side="right")
    for i, (a, b) in enumerate(zip(lo, hi)):
        if b - a >= 2:
            out[i] = float(np.median(np.diff(rt[a:b])))
    return out


def label_case(r: Readings, t: np.ndarray, horizons=HORIZONS_S) -> pd.DataFrame:
    """One row per grid point with validity, inputs the strata need, and per
    horizon the label and the anchor (first reading < 65 in the horizon)."""
    last = np.searchsorted(r.t, t, side="right") - 1  # last reading at or before t
    has_last = last >= 0
    li = np.where(has_last, last, 0)
    df = pd.DataFrame({"t": t})
    df["last_map"] = np.where(has_last, r.map[li], np.nan)
    df["since_reading"] = np.where(has_last, t - r.t[li], np.nan)
    df["median_interval"] = local_median_interval(r.t, t)
    df["dense"] = df["median_interval"] <= DENSITY_MAX_INTERVAL_S
    df["valid"] = has_last & df["dense"].to_numpy() & (df["last_map"].to_numpy() >= MAP_THRESHOLD)
    low = r.map < MAP_THRESHOLD
    for h in horizons:
        a = np.searchsorted(r.t, t, side="right")       # first reading after t
        b = np.searchsorted(r.t, t + h, side="right")   # past the last reading <= t + h
        y = np.full(t.size, MASKED, dtype=np.int8)
        anchor = np.full(t.size, np.nan)
        for i, (lo, hi) in enumerate(zip(a, b)):
            if hi > lo:
                hits = np.flatnonzero(low[lo:hi])
                y[i] = 1 if hits.size else 0
                if hits.size:
                    anchor[i] = r.t[lo + hits[0]]
        df[f"y_{int(h)}"] = y
        df[f"anchor_{int(h)}"] = anchor
    return df


def episodes(r: Readings) -> np.ndarray:
    """Onset times of hypotension episodes: a reading < 65 whose previous
    reading was >= 65 (or the first reading, if low)."""
    low = r.map < MAP_THRESHOLD
    prev_low = np.concatenate([[False], low[:-1]])
    return r.t[low & ~prev_low]


def build_case(case: dict, z) -> tuple[pd.DataFrame, dict]:
    """Sample rows and a per-case summary from one stored case (npz mapping)."""
    caseid = case["caseid"]
    info = {"caseid": caseid}
    if "num__ETCO2_t" not in z:
        return pd.DataFrame(), {**info, "excluded": "no EtCO2"}
    t_int = intubation_time(z["num__ETCO2_t"], z["num__ETCO2_v"])
    if t_int is None:
        return pd.DataFrame(), {**info, "excluded": "no intubation detected"}
    end = min(case["aneend"] if case.get("aneend") is not None else np.inf, case["duration_s"])
    g = grid(t_int, end)
    if g.size == 0:
        return pd.DataFrame(), {**info, "excluded": "anaesthesia too short after intubation"}
    r = clean_readings(z["nibp_t"], z["nibp_sbp"], z["nibp_dbp"], z["nibp_map"])
    df = label_case(r, g)
    df.insert(0, "caseid", caseid)
    df["t_intubation"] = t_int
    df["right_after_reading"] = df["since_reading"] <= RIGHT_AFTER_S
    df["post_induction"] = (df["t"] - t_int) < POST_INDUCTION_S
    df["last_map_gt75"] = df["last_map"] > 75
    ep = episodes(r)
    info.update({
        "t_intubation": t_int, "t_end": end, "n_grid": int(g.size), "n_valid": int(df["valid"].sum()),
        "n_readings": int(r.t.size),
        "n_episodes_in_span": int(((ep > t_int) & (ep <= end)).sum()),
    })
    return df, info


def coverage(samples: pd.DataFrame, split: dict) -> dict:
    part = {c: k for k in ("train", "val", "test") for c in split[k]}
    s = samples[samples["valid"]].copy()
    s["part"] = s["caseid"].map(part)
    out: dict = {}
    for p, g in s.groupby("part"):
        row = {"cases": int(g["caseid"].nunique()), "valid_points": len(g)}
        for h in HORIZONS_S:
            y = g[f"y_{int(h)}"]
            lab = y[y != MASKED]
            row[f"h{int(h)}"] = {
                "labelled": int(lab.size),
                "masked_fraction": round(float((y == MASKED).mean()), 4),
                "positive": int((lab == 1).sum()),
                "positive_rate": round(float((lab == 1).mean()), 4) if lab.size else None,
                "positive_rate_last_map_gt75": round(float((g.loc[lab.index, "last_map_gt75"] & (lab == 1)).sum()
                                                         / max(1, g.loc[lab.index, "last_map_gt75"].sum())), 4),
            }
        out[p] = row
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ioh-labels", description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=Path("data/models"))
    ap.add_argument("--split", type=Path, default=Path("sprints/07-08_models/split.json"))
    ap.add_argument("--out", type=Path, default=Path("data/models/samples.parquet"))
    ap.add_argument("--report", type=Path, default=Path("sprints/07-08_models/results/coverage.json"))
    args = ap.parse_args(argv)
    index = json.loads((args.data / "index.json").read_text())
    split = json.loads(args.split.read_text())
    frames, infos = [], []
    for case in index["cases"]:
        with np.load(args.data / f"{case['caseid']}.npz") as z:
            df, info = build_case(case, {k: z[k] for k in z.files if not k.startswith("wave__")})
        frames.append(df)
        infos.append(info)
    samples = pd.concat([f for f in frames if len(f)], ignore_index=True)
    samples.to_parquet(args.out)
    excluded = [i for i in infos if "excluded" in i]
    report = {
        "git": git_provenance(), "split": file_digest(args.split),
        "grid_s": GRID_S, "horizons_s": list(HORIZONS_S),
        "cases": len(infos), "cases_excluded": len(excluded),
        "excluded_reasons": pd.Series([i["excluded"] for i in excluded]).value_counts().to_dict(),
        "cases_with_no_valid_point": sum(1 for i in infos if i.get("n_valid") == 0),
        "grid_points": len(samples), "valid_points": int(samples["valid"].sum()),
        "invalid_breakdown": {
            "no_reading_yet": int(samples["last_map"].isna().sum()),
            "sparse_nibp": int((~samples["dense"]).sum()),
            "last_reading_below_65": int((samples["last_map"] < MAP_THRESHOLD).sum()),
        },
        "episodes_in_span": int(sum(i.get("n_episodes_in_span", 0) for i in infos)),
        "median_since_reading_s": float(samples.loc[samples["valid"], "since_reading"].median()),
        "by_split": coverage(samples, split),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
