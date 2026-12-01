"""One report card for every K1 model.

Input is a table with one row per valid grid point: ``caseid``, ``t``, the
label ``y`` (0/1, masked rows already dropped), a ``score`` (higher = more
risk), a calibrated probability ``prob``, and the strata flags. Episodes
(onset times per case) and the anaesthesia span per case drive the event-level
view.

- discrimination: AUPRC (primary), AUROC
- calibration: Brier score, expected calibration error (10 equal-count bins)
- strata: right after a reading vs between readings, post-induction vs later,
  last reading > 75
- event level at a fixed operating point: share of episodes with an alarm in
  the horizon before onset, median lead time, false alarms per hour
- 95% CIs by resampling patients (cases) with replacement
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

STRATA = {
    "all": None,
    "right_after_reading": ("right_after_reading", True),
    "between_readings": ("right_after_reading", False),
    "post_induction": ("post_induction", True),
    "after_induction_phase": ("post_induction", False),
    "last_map_gt75": ("last_map_gt75", True),
}


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    order = np.argsort(p, kind="stable")
    total = 0.0
    for chunk in np.array_split(order, bins):
        if chunk.size:
            total += chunk.size * abs(y[chunk].mean() - p[chunk].mean())
    return float(total / y.size)


def point_metrics(y: np.ndarray, score: np.ndarray, prob: np.ndarray | None) -> dict:
    out = {"n": int(y.size), "positives": int(y.sum()), "prevalence": float(y.mean()) if y.size else None}
    if y.size == 0 or y.min() == y.max():
        return {**out, "auprc": None, "auroc": None, "brier": None, "ece": None}
    out["auprc"] = float(average_precision_score(y, score))
    out["auroc"] = float(roc_auc_score(y, score))
    if prob is not None:
        out["brier"] = float(np.mean((prob - y) ** 2))
        out["ece"] = ece(y, prob)
    return out


def bootstrap(df: pd.DataFrame, n_boot: int, seed: int, with_prob: bool) -> dict:
    """Point estimates plus 95% percentile CIs, resampling cases."""
    est = point_metrics(df["y"].to_numpy(), df["score"].to_numpy(), df["prob"].to_numpy() if with_prob else None)
    groups = [g for _, g in df.groupby("caseid")]
    if not groups or n_boot <= 0:
        return est
    ys = [g["y"].to_numpy() for g in groups]
    ss = [g["score"].to_numpy() for g in groups]
    ps = [g["prob"].to_numpy() for g in groups] if with_prob else None
    rng = np.random.default_rng(seed)
    keys = ("auprc", "auroc", "brier", "ece") if with_prob else ("auprc", "auroc")
    draws: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = rng.integers(0, len(groups), len(groups))
        y = np.concatenate([ys[i] for i in idx])
        s = np.concatenate([ss[i] for i in idx])
        if y.min() == y.max():
            continue
        draws["auprc"].append(average_precision_score(y, s))
        draws["auroc"].append(roc_auc_score(y, s))
        if with_prob:
            p = np.concatenate([ps[i] for i in idx])
            draws["brier"].append(float(np.mean((p - y) ** 2)))
            draws["ece"].append(ece(y, p))
    for k, v in draws.items():
        if v:
            est[f"{k}_ci"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return est


def threshold_for_sensitivity(y: np.ndarray, score: np.ndarray, sensitivity: float) -> float:
    """Highest threshold that flags at least ``sensitivity`` of positives."""
    pos = np.sort(score[y == 1])
    if pos.size == 0:
        return float("inf")
    k = int(np.floor((1 - sensitivity) * pos.size + 1e-9))  # 1 - 0.8 is 0.19999...
    return float(pos[min(k, pos.size - 1)])


@dataclass
class CaseEvents:
    onsets: np.ndarray  # episode onsets within the evaluated span
    span_s: float       # evaluated anaesthesia time


def alarm_runs(t: np.ndarray, alarm: np.ndarray, grid_s: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """Start and end times of runs of consecutive alarming grid points. A
    missing (invalid) grid point ends a run."""
    at = t[alarm]
    if at.size == 0:
        return np.empty(0), np.empty(0)
    breaks = np.flatnonzero(np.diff(at) > grid_s + 1e-6)
    return np.concatenate([[at[0]], at[breaks + 1]]), np.concatenate([at[breaks], [at[-1]]])


def event_metrics(df_all: pd.DataFrame, events: dict[int, CaseEvents], threshold: float, horizon_s: float,
                  grid_s: float = 30.0) -> dict:
    """``df_all`` holds every valid grid point (labelled or masked), so alarm
    runs are not cut by masking.

    An episode is detected if any valid point in [onset - horizon, onset)
    alarms. Its lead time is onset minus the start of the alarm run that holds
    the last alarming point before onset, so a run that began before the
    horizon counts in full. An alarm run is false if no onset falls in
    (run start, run end + horizon]."""
    detected, leads, n_episodes, false_runs, hours = 0, [], 0, 0, 0.0
    for caseid, g in df_all.groupby("caseid"):
        ev = events.get(int(caseid))
        if ev is None:
            continue
        hours += ev.span_s / 3600
        t = g["t"].to_numpy()
        starts, ends = alarm_runs(t, g["score"].to_numpy() >= threshold, grid_s)
        for onset in ev.onsets:
            n_episodes += 1
            hit = (ends >= onset - horizon_s) & (starts < onset)
            if hit.any():
                detected += 1
                leads.append(float(onset - starts[np.flatnonzero(hit)[-1]]))
        for s, e in zip(starts, ends):
            if not np.any((ev.onsets > s) & (ev.onsets <= e + horizon_s)):
                false_runs += 1
    return {
        "episodes": n_episodes,
        "episode_sensitivity": detected / n_episodes if n_episodes else None,
        "lead_time_median_s": float(np.median(leads)) if leads else None,
        "lead_time_iqr_s": [float(np.percentile(leads, 25)), float(np.percentile(leads, 75))] if leads else None,
        "false_alarms_per_hour": false_runs / hours if hours else None,
        "anaesthesia_hours": hours,
    }


def report(df: pd.DataFrame, n_boot: int = 200, seed: int = 0, with_prob: bool = True) -> dict:
    """Metrics for all strata of an already-labelled table (masked rows dropped)."""
    out = {}
    for name, rule in STRATA.items():
        sub = df if rule is None else df[df[rule[0]] == rule[1]]
        out[name] = bootstrap(sub, n_boot, seed, with_prob)
    return out


def calibrate(train_score: np.ndarray, train_y: np.ndarray):
    """Platt scaling fitted on training points: score -> probability."""
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression(C=1e6)
    mu, sd = float(train_score.mean()), float(train_score.std() or 1.0)
    lr.fit(((train_score - mu) / sd)[:, None], train_y)
    a, b = float(lr.coef_[0, 0]) / sd, float(lr.intercept_[0]) - float(lr.coef_[0, 0]) * mu / sd

    def to_prob(s):
        return 1.0 / (1.0 + np.exp(-(a * np.asarray(s, dtype=float) + b)))

    to_prob.params = {"a": a, "b": b}  # p = sigmoid(a * score + b)
    return to_prob


def evaluate_scores(frame: pd.DataFrame, events: dict[str, dict[int, CaseEvents]], horizons_s,
                    n_boot: int = 200, sensitivity: float = 0.8, needs_calibration: bool = True) -> dict:
    """Full report for one model. ``frame`` has one row per valid grid point
    with ``part`` (train/val/test), ``y_{h}`` (-1 masked) and ``score_{h}``,
    plus ``prob_{h}`` when the model is already probabilistic. The operating
    point (``sensitivity`` of positive points) is chosen on val and applied
    unchanged to test."""
    out = {}
    for h in horizons_s:
        hk = int(h)
        f = frame.rename(columns={f"y_{hk}": "y", f"score_{hk}": "score"})
        lab = f[f["y"] != -1]
        if needs_calibration:
            tr = lab[lab["part"] == "train"]
            to_prob = calibrate(tr["score"].to_numpy(), tr["y"].to_numpy())
            f = f.assign(prob=to_prob(f["score"].to_numpy()))
        else:
            f = f.rename(columns={f"prob_{hk}": "prob"})
        lab = f[f["y"] != -1]
        val = lab[lab["part"] == "val"]
        thr = threshold_for_sensitivity(val["y"].to_numpy(), val["score"].to_numpy(), sensitivity)
        res = {"threshold": thr, "operating_point": f"{sensitivity:.0%} of positive val points flagged"}
        for part in ("val", "test"):
            sub = lab[lab["part"] == part]
            res[part] = {
                "points": report(sub, n_boot=n_boot),
                "events": event_metrics(f[f["part"] == part], events[part], thr, h),
            }
        out[f"h{hk}"] = res
    return out
