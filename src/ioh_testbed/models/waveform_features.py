"""Hand-crafted beat-level features from 60 s of ECG II and pleth.

Experiment A2: if gradient boosting can use these on top of the tier 2 inputs,
the waveforms carry information the CNN failed to extract; if not, there is
little to extract. The features are the standard physiological readings of
these signals, computed per window with simple, robust peak detection:

- ECG (500 Hz): R peaks (slope-based) -> heart rate, SDNN, RMSSD, share of successive RR
  differences > 50 ms (irregularity), beats found
- pleth (125 Hz): pulse peaks and the trough before each -> pulse amplitude
  (median, coefficient of variation, slope per minute relative to the median),
  pulse amplitude variation (max - min over mean, a rough analogue of pulse
  pressure variation), pulse rate and its variability, baseline and range
- pulse deficit: ECG beats minus pleth beats per minute (irregular rhythm or a
  poor pleth signal)
- signal quality: missing share of each channel

Pleth units are arbitrary and VitalDB's pleth gain jumps, so absolute
amplitude is unreliable between patients; the experiment adds amplitude
relative to the patient's own recent history (see ``add_trends``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

ECG_HZ, PLETH_HZ = 500.0, 125.0
NAMES = [
    "ecg_hr", "ecg_sdnn", "ecg_rmssd", "ecg_irreg", "ecg_beats", "ecg_missing",
    "pl_amp_med", "pl_amp_cv", "pl_amp_slope", "pl_ppv", "pl_hr", "pl_ibi_sd", "pl_base", "pl_range",
    "pl_beats", "pl_missing", "pulse_deficit",
]


def _fill(x: np.ndarray) -> tuple[np.ndarray, float]:
    x = np.asarray(x, dtype=np.float64)
    bad = ~np.isfinite(x)
    frac = float(bad.mean()) if x.size else 1.0
    if frac > 0.5 or x.size == 0:
        return x, frac
    if bad.any():
        idx = np.arange(x.size)
        x = x.copy()
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x, frac


_QRS_SOS = butter(2, [5.0, 15.0], btype="bandpass", fs=ECG_HZ, output="sos")


def ecg_features(ecg: np.ndarray, hz: float = ECG_HZ) -> dict[str, float]:
    """R peaks by a light Pan-Tompkins: 5-15 Hz band-pass, squared slope,
    150 ms moving integration, peaks at least 300 ms apart above 30% of the
    window's 98th percentile. Slope-based, so tall T waves are not counted."""
    out = dict.fromkeys(NAMES[:6], np.nan)
    x, miss = _fill(ecg)
    out["ecg_missing"] = miss
    if miss > 0.5:
        return out
    y = sosfiltfilt(_QRS_SOS, x - np.median(x)) if hz == ECG_HZ else x
    e = np.convolve(np.diff(y) ** 2, np.ones(int(0.15 * hz)) / int(0.15 * hz), mode="same")
    ref = np.percentile(e, 98)
    if ref <= 0:
        return out
    peaks, _ = find_peaks(e, distance=int(0.3 * hz), height=0.3 * ref)
    out["ecg_beats"] = float(peaks.size)
    rr = np.diff(peaks) / hz
    rr = rr[(rr > 0.3) & (rr < 2.0)]
    if rr.size >= 3:
        d = np.diff(rr)
        out.update(ecg_hr=60.0 / float(np.median(rr)), ecg_sdnn=float(rr.std()),
                   ecg_rmssd=float(np.sqrt(np.mean(d * d))), ecg_irreg=float(np.mean(np.abs(d) > 0.05)))
    return out


def pleth_features(pl: np.ndarray, hz: float = PLETH_HZ) -> dict[str, float]:
    out = dict.fromkeys(NAMES[6:16], np.nan)
    x, miss = _fill(pl)
    out["pl_missing"] = miss
    if miss > 0.5:
        return out
    p5, p95 = np.percentile(x, [5, 95])
    out["pl_base"], out["pl_range"] = float(np.median(x)), float(p95 - p5)
    if p95 - p5 <= 0:
        return out
    peaks, _ = find_peaks(x, distance=int(0.32 * hz), prominence=0.3 * (p95 - p5))
    out["pl_beats"] = float(peaks.size)
    if peaks.size < 4:
        return out
    look = int(0.5 * hz)
    amp = np.array([x[p] - x[max(0, p - look):p + 1].min() for p in peaks])
    ibi = np.diff(peaks) / hz
    ibi = ibi[(ibi > 0.3) & (ibi < 2.0)]
    m = float(np.median(amp))
    out["pl_amp_med"] = m
    if m > 0:
        out["pl_amp_cv"] = float(amp.std() / m)
        out["pl_ppv"] = float((amp.max() - amp.min()) / amp.mean()) if amp.mean() > 0 else np.nan
        tt = peaks / hz / 60.0
        if np.ptp(tt) > 0:
            out["pl_amp_slope"] = float(np.polyfit(tt, amp / m, 1)[0])
    if ibi.size >= 3:
        out["pl_hr"] = 60.0 / float(np.median(ibi))
        out["pl_ibi_sd"] = float(ibi.std())
    return out


def window_features(ecg: np.ndarray, pl: np.ndarray, span_s: float = 60.0) -> dict[str, float]:
    f = {**ecg_features(ecg), **pleth_features(pl)}
    if np.isfinite(f["ecg_beats"]) and np.isfinite(f["pl_beats"]):
        f["pulse_deficit"] = (f["ecg_beats"] - f["pl_beats"]) * 60.0 / span_s
    else:
        f["pulse_deficit"] = np.nan
    return f


TREND_COLS = ("pl_amp_med", "pl_range", "pl_base", "ecg_hr", "pl_ppv")


def add_trends(df: pd.DataFrame, lag_s: float = 300.0, baseline_s: float = 1200.0) -> pd.DataFrame:
    """Per case, using only the past: change against ``lag_s`` ago, and value
    relative to the median over the preceding ``baseline_s`` (the patient's own
    reference, which makes the arbitrary pleth scale comparable)."""
    out = []
    for _, g in df.sort_values(["caseid", "t"]).groupby("caseid", sort=False):
        g = g.copy()
        ts = pd.to_timedelta(g["t"], unit="s")
        for c in TREND_COLS:
            s = pd.Series(g[c].to_numpy(), index=ts)
            past = s.shift(1)
            base = past.rolling(f"{int(baseline_s)}s", min_periods=3).median()
            g[f"{c}_rel"] = (s / base).to_numpy() if c != "pl_base" else (s - base).to_numpy()
            lagged = pd.merge_asof(pd.DataFrame({"t": g["t"] - lag_s}), pd.DataFrame({"t": g["t"], "v": g[c]}),
                                   on="t", direction="backward", tolerance=45.0)["v"].to_numpy()
            g[f"{c}_d5m"] = g[c].to_numpy() - lagged
        out.append(g)
    return pd.concat(out).loc[df.index]
