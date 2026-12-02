"""Hypotension labels from the arterial line (level B, the literature's task).

Same grid and horizons as K1 (every 30 s from intubation to end of
anaesthesia - 10 min; 2.5/5/10 min), but the pressure is the arterial MAP
numeric (Solar8000/ART_MBP, about every 2 s) instead of the cuff:

- artefacts: MAP outside 20-200 mmHg or SBP - DBP < 10 mmHg (flush, zeroing,
  damping) are dropped
- the pressure at time u is the median of the cleaned MAP over (u - 60 s, u],
  defined when at least 10 values fall inside; it is "low" when below 65,
  i.e. MAP < 65 for most of a minute
- a grid point t is valid if its pressure is defined and >= 65 (onset only,
  as in K1); ``last_map`` holds it and ``last_map_gt75`` marks > 75
- label per horizon: 1 if the pressure is low at any 10 s check u in
  [t + 60 s, t + h], whose minute (u - 60 s, u] lies entirely after t; 0 if
  at least 80% of those checks are defined and none is low; masked otherwise

The output has the columns the sequence models read from the cuff sample table,
so the same code trains on either label.

    uv run ioh-labels-art --data data/models_b --out data/models_b/samples_art.parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ioh_testbed.benchmark.stamp import file_digest, git_provenance
from ioh_testbed.models.labels import HORIZONS_S, MASKED, grid, intubation_time

CHECK_S = 10.0
WINDOW_S = 60.0
MIN_VALUES = 10
MIN_COVERAGE = 0.8
THRESHOLD = 65.0


def clean_art(t, mbp, sbp=None, dbp=None) -> tuple[np.ndarray, np.ndarray]:
    t, v = np.asarray(t, float), np.asarray(mbp, float)
    ok = np.isfinite(v) & (v >= 20) & (v <= 200)
    if sbp is not None and dbp is not None and len(sbp) == len(v):
        pp = np.asarray(sbp, float) - np.asarray(dbp, float)
        ok &= ~(np.isfinite(pp) & (pp < 10))
    o = np.argsort(t[ok], kind="stable")
    return t[ok][o], v[ok][o]


def pressure_at(t: np.ndarray, v: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Median MAP over (u - 60 s, u]; NaN with fewer than MIN_VALUES values."""
    hi = np.searchsorted(t, u, side="right")
    lo = np.searchsorted(t, u - WINDOW_S, side="right")
    out = np.full(u.size, np.nan)
    for i in np.flatnonzero(hi - lo >= MIN_VALUES):
        out[i] = np.median(v[lo[i]:hi[i]])
    return out


def label_case_art(t: np.ndarray, v: np.ndarray, g: np.ndarray, horizons=HORIZONS_S) -> pd.DataFrame:
    df = pd.DataFrame({"t": g})
    now = pressure_at(t, v, g)
    df["last_map"] = now
    df["valid"] = np.isfinite(now) & (now >= THRESHOLD)
    df["last_map_gt75"] = now > 75
    u = np.arange(g[0] + CHECK_S, g[-1] + max(horizons) + CHECK_S / 2, CHECK_S) if g.size else np.empty(0)
    p = pressure_at(t, v, u)
    low = np.nan_to_num(p, nan=np.inf) < THRESHOLD
    defined = np.isfinite(p)
    cl, cd = np.concatenate([[0], np.cumsum(low)]), np.concatenate([[0], np.cumsum(defined)])
    for h in horizons:
        # first check whose whole minute lies after t, so the label never
        # reuses pressure the model has already seen
        a = np.searchsorted(u, g + WINDOW_S, side="left")
        b = np.searchsorted(u, g + h, side="right")       # past the last check <= t + h
        n_low, n_def, n = cl[b] - cl[a], cd[b] - cd[a], b - a
        y = np.full(g.size, MASKED, np.int8)
        y[(n > 0) & (n_def >= MIN_COVERAGE * n)] = 0
        y[n_low > 0] = 1
        df[f"y_{int(h)}"] = y
    return df


def build_case(case: dict, z) -> tuple[pd.DataFrame, dict]:
    info = {"caseid": case["caseid"]}
    if "num__ETCO2_t" not in z or "num__ART_MBP_t" not in z:
        return pd.DataFrame(), {**info, "excluded": "no EtCO2 or arterial MAP"}
    t_int = intubation_time(z["num__ETCO2_t"], z["num__ETCO2_v"])
    if t_int is None:
        return pd.DataFrame(), {**info, "excluded": "no intubation detected"}
    end = min(case["aneend"] if case.get("aneend") is not None else np.inf, case["duration_s"])
    g = grid(t_int, end)
    if g.size == 0:
        return pd.DataFrame(), {**info, "excluded": "anaesthesia too short after intubation"}
    sbp = z["num__ART_SBP_v"] if "num__ART_SBP_v" in z and z["num__ART_SBP_t"].size == z["num__ART_MBP_t"].size else None
    dbp = z["num__ART_DBP_v"] if "num__ART_DBP_v" in z and z["num__ART_DBP_t"].size == z["num__ART_MBP_t"].size else None
    t, v = clean_art(z["num__ART_MBP_t"], z["num__ART_MBP_v"], sbp, dbp)
    df = label_case_art(t, v, g)
    df.insert(0, "caseid", case["caseid"])
    df["t_intubation"] = t_int
    df["post_induction"] = (df["t"] - t_int) < 900
    info.update({"n_grid": int(g.size), "n_valid": int(df["valid"].sum())})
    return df, info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ioh-labels-art", description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=Path("data/models_b"))
    ap.add_argument("--split", type=Path, default=Path("sprints/09-10_beyond_gbm/split_b.json"))
    ap.add_argument("--out", type=Path, default=Path("data/models_b/samples_art.parquet"))
    ap.add_argument("--report", type=Path, default=Path("sprints/09-10_beyond_gbm/results/coverage_art.json"))
    args = ap.parse_args(argv)
    index = json.loads((args.data / "index.json").read_text())
    split = json.loads(args.split.read_text())
    part = {c: k for k in ("train", "val", "test") for c in split[k]}
    frames, infos = [], []
    for case in index["cases"]:
        with np.load(args.data / f"{case['caseid']}.npz") as z:
            df, info = build_case(case, {k: z[k] for k in z.files if not k.startswith("wave__")})
        frames.append(df)
        infos.append(info)
    s = pd.concat([f for f in frames if len(f)], ignore_index=True)
    s.to_parquet(args.out)
    v = s[s["valid"]].assign(part=lambda d: d["caseid"].map(part))
    rep = {"git": git_provenance(), "split": file_digest(args.split), "cases": len(infos),
           "excluded": pd.Series([i["excluded"] for i in infos if "excluded" in i]).value_counts().to_dict(),
           "grid_points": len(s), "valid_points": int(s["valid"].sum()), "by_split": {}}
    for p, g in v.groupby("part"):
        rep["by_split"][p] = {"cases": int(g["caseid"].nunique()), "valid_points": len(g),
                              **{f"h{h}": {"labelled": int((g[f"y_{h}"] >= 0).sum()),
                                           "positive_rate": round(float((g[f"y_{h}"] == 1).sum() / max(1, (g[f"y_{h}"] >= 0).sum())), 4)}
                                 for h in (150, 300, 600)}}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
