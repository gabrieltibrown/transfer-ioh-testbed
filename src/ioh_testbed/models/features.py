"""Tier 2 features at monitoring level A.

One function, ``case_features``, turns what a case has seen up to each grid
time into a row of numbers. It reads only the past (trailing windows), and it
takes plain arrays, so the model server can call it on the series Flink
forwards and get exactly what training saw.

Inputs per grid time t:

- cuff (NIBP readings at or before t): last MAP/SBP/DBP, pulse pressure,
  distance to 65, time since the reading, interval to the previous reading,
  change since the previous reading, mean and min MAP of readings in the last
  10 and 30 min, number of readings in the last 10 min (manual triggers)
- each continuous numeric over the trailing 10 min: last value (within 60 s),
  mean, std, slope, 1-min mean minus 10-min mean, fraction of the window with
  data; physiologically impossible values are dropped first
- context: minutes since intubation
- static: age, sex, BMI, ASA, emergency, department

Missing stays NaN (the gradient-boosting model handles it natively) and every
numeric gets an availability flag.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ioh_testbed.models.labels import MAP_THRESHOLD, Readings

LOOKBACK_S = 600.0
SHORT_S = 60.0
CUFF_LONG_S = 1800.0

# Plausible ranges; values outside become missing.
RANGES = {
    "HR": (20, 250), "SPO2": (50, 100), "PLETH_HR": (20, 250), "ETCO2": (5, 100), "RR": (2, 60),
    "BIS": (1, 100), "TV": (10, 2000), "MV": (0.1, 40), "PEEP": (0, 30), "PIP": (1, 80),
}
# Expected observation period, to turn counts into coverage.
PERIOD_S = {"HR": 2.0, "SPO2": 2.0, "PLETH_HR": 2.0, "ETCO2": 2.0, "RR": 2.0, "BIS": 1.0,
            "TV": 7.0, "MV": 7.0, "PEEP": 7.0, "PIP": 7.0}
NUMERIC_LABELS = tuple(RANGES)
DEPARTMENTS = ("General surgery", "Thoracic surgery", "Gynecology", "Urology")


def window_stats(t: np.ndarray, v: np.ndarray, t_end: np.ndarray, span: float) -> dict[str, np.ndarray]:
    """Trailing-window statistics of an irregular series at each ``t_end``,
    over (t_end - span, t_end]."""
    n_out = t_end.size
    if t.size == 0:
        nan = np.full(n_out, np.nan)
        return {"n": np.zeros(n_out), "mean": nan, "std": nan, "slope": nan}
    origin = t[0]
    tt = t - origin
    te = t_end - origin
    cs = {k: np.concatenate([[0.0], np.cumsum(x)]) for k, x in
          (("n", np.ones_like(v)), ("v", v), ("vv", v * v), ("t", tt), ("tt", tt * tt), ("tv", tt * v))}
    lo = np.searchsorted(tt, te - span, side="right")
    hi = np.searchsorted(tt, te, side="right")
    s = {k: c[hi] - c[lo] for k, c in cs.items()}
    n = s["n"]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s["v"] / n
        var = np.maximum(s["vv"] / n - mean * mean, 0.0)
        sxx = s["tt"] - s["t"] ** 2 / n
        sxy = s["tv"] - s["t"] * s["v"] / n
        slope = np.where((n >= 3) & (sxx > 1e-9), sxy / sxx * 60.0, np.nan)
    mean = np.where(n > 0, mean, np.nan)
    std = np.where(n > 1, np.sqrt(var), np.nan)
    return {"n": n, "mean": mean, "std": std, "slope": slope}


def last_value(t: np.ndarray, v: np.ndarray, t_end: np.ndarray, max_age: float) -> np.ndarray:
    i = np.searchsorted(t, t_end, side="right") - 1
    ok = i >= 0
    out = np.full(t_end.size, np.nan)
    out[ok] = v[i[ok]]
    age = np.full(t_end.size, np.inf)
    age[ok] = t_end[ok] - t[i[ok]]
    out[age > max_age] = np.nan
    return out


def clean_series(label: str, t: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = RANGES[label]
    t, v = np.asarray(t, dtype=float), np.asarray(v, dtype=float)
    ok = np.isfinite(v) & (v >= lo) & (v <= hi)
    order = np.argsort(t[ok], kind="stable")
    return t[ok][order], v[ok][order]


def cuff_features(r: Readings, t: np.ndarray) -> dict[str, np.ndarray]:
    if r.t.size == 0:  # no reading yet: every cuff input missing
        empty = Readings(np.array([np.inf]), np.array([np.nan]), np.array([np.nan]), np.array([np.nan]))
        f = cuff_features(empty, t)
        f["nibp_n_10m"] = np.zeros(t.size)
        return f
    i = np.searchsorted(r.t, t, side="right") - 1
    ok = i >= 0
    ii = np.maximum(i, 0)
    prev = np.maximum(i - 1, 0)
    has_prev = i >= 1

    def pick(a, idx, mask):
        return np.where(mask, a[idx], np.nan)

    f = {
        "nibp_map": pick(r.map, ii, ok), "nibp_sbp": pick(r.sbp, ii, ok), "nibp_dbp": pick(r.dbp, ii, ok),
        "nibp_prev_interval_s": np.where(has_prev, r.t[ii] - r.t[prev], np.nan),
        "nibp_delta_map": np.where(has_prev, r.map[ii] - r.map[prev], np.nan),
    }
    f["nibp_since_s"] = np.where(ok, t - r.t[ii], np.nan)
    f["nibp_pp"] = f["nibp_sbp"] - f["nibp_dbp"]
    f["nibp_dist65"] = f["nibp_map"] - MAP_THRESHOLD
    for name, span in (("10m", LOOKBACK_S), ("30m", CUFF_LONG_S)):
        lo = np.searchsorted(r.t, t - span, side="right")
        hi = i + 1
        mean = np.full(t.size, np.nan)
        mn = np.full(t.size, np.nan)
        for k, (a, b) in enumerate(zip(lo, hi)):
            if b > a:
                mean[k] = r.map[a:b].mean()
                mn[k] = r.map[a:b].min()
        f[f"nibp_mean_{name}"] = mean
        f[f"nibp_min_{name}"] = mn
        if name == "10m":
            f["nibp_n_10m"] = (hi - lo).astype(float)
    return f


def numeric_features(label: str, t: np.ndarray, v: np.ndarray, grid: np.ndarray) -> dict[str, np.ndarray]:
    t, v = clean_series(label, t, v)
    w = window_stats(t, v, grid, LOOKBACK_S)
    short = window_stats(t, v, grid, SHORT_S)
    p = label.lower()
    return {
        f"{p}_last": last_value(t, v, grid, SHORT_S),
        f"{p}_mean": w["mean"],
        f"{p}_std": w["std"],
        f"{p}_slope": w["slope"],
        f"{p}_delta": short["mean"] - w["mean"],
        f"{p}_coverage": np.minimum(1.0, w["n"] * PERIOD_S[label] / LOOKBACK_S),
        f"has_{p}": (w["n"] > 0).astype(float),
    }


def static_features(case: dict) -> dict[str, float]:
    def num(k):
        v = case.get(k)
        return float(v) if v is not None else np.nan

    out = {
        "age": num("age"), "bmi": num("bmi"), "asa": num("asa"), "emergency": num("emop"),
        "sex_male": 1.0 if case.get("sex") == "M" else 0.0 if case.get("sex") == "F" else np.nan,
    }
    for d in DEPARTMENTS:
        out[f"dept_{d.split()[0].lower()}"] = 1.0 if case.get("department") == d else 0.0
    return out


def case_features(grid: np.ndarray, readings: Readings, numerics: dict[str, tuple[np.ndarray, np.ndarray]],
                  case: dict, t_intubation: float) -> pd.DataFrame:
    """Feature rows for one case at each grid time. ``numerics`` maps a label in
    ``NUMERIC_LABELS`` to its raw (t, v) observations; absent labels become
    missing with ``has_*`` = 0."""
    cols: dict[str, np.ndarray] = cuff_features(readings, grid)
    empty = (np.empty(0), np.empty(0))
    for label in NUMERIC_LABELS:
        cols.update(numeric_features(label, *numerics.get(label, empty), grid))
    cols["min_since_intubation"] = (grid - t_intubation) / 60.0
    df = pd.DataFrame(cols)
    for k, v in static_features(case).items():
        df[k] = v
    return df


def feature_names() -> list[str]:
    r = Readings(np.array([0.0]), np.array([120.0]), np.array([70.0]), np.array([85.0]))
    return list(case_features(np.array([10.0]), r, {}, {}, 0.0).columns)
