import numpy as np
import pandas as pd
import pytest

from ioh_testbed.models.waveform_features import (
    add_trends,
    ecg_features,
    pleth_features,
    window_features,
)


def synthetic_ecg(hr=75.0, s=60.0, hz=500.0, invert=False, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(s * hz)) / hz
    x = rng.normal(0, 0.02, t.size)
    beat, k = 0.2, 0
    while beat < s:
        i = int(beat * hz)
        x[max(0, i - 5):i + 5] += 1.0 * np.hanning(10)[: min(10, x.size - max(0, i - 5))]
        beat += 60.0 / hr + (rng.normal(0, jitter) if jitter else 0.0)
        k += 1
    return -x if invert else x


def synthetic_pleth(hr=75.0, amp=1.0, s=60.0, hz=125.0):
    t = np.arange(int(s * hz)) / hz
    return 50 + amp * np.maximum(0, np.sin(2 * np.pi * hr / 60 * t)) ** 3


def test_ecg_rate_and_regularity():
    f = ecg_features(synthetic_ecg(75))
    assert f["ecg_hr"] == pytest.approx(75, abs=1) and f["ecg_irreg"] == 0.0
    assert ecg_features(synthetic_ecg(75, invert=True))["ecg_hr"] == pytest.approx(75, abs=1)
    irregular = ecg_features(synthetic_ecg(75, jitter=0.12))
    assert irregular["ecg_irreg"] > 0.3 and irregular["ecg_sdnn"] > 0.05


def test_pleth_rate_amplitude_and_missing():
    f = pleth_features(synthetic_pleth(60, amp=2.0))
    assert f["pl_hr"] == pytest.approx(60, abs=1) and f["pl_amp_med"] == pytest.approx(2.0, rel=0.05)
    assert f["pl_amp_cv"] < 0.05
    gap = synthetic_pleth()
    gap[: int(0.6 * gap.size)] = np.nan
    g = pleth_features(gap)
    assert g["pl_missing"] == pytest.approx(0.6, abs=0.01) and np.isnan(g["pl_hr"])


def test_pulse_deficit_is_zero_for_matching_rates():
    f = window_features(synthetic_ecg(72), synthetic_pleth(72))
    assert abs(f["pulse_deficit"]) <= 2


def test_trends_use_only_the_past():
    df = pd.DataFrame({"caseid": 1, "t": np.arange(0, 3000, 30.0)})
    for c in ("pl_amp_med", "pl_range", "pl_base", "ecg_hr", "pl_ppv"):
        df[c] = 1.0
    df.loc[df["t"] >= 2400, "pl_amp_med"] = 2.0
    out = add_trends(df)
    row = out[out["t"] == 2400].iloc[0]
    assert row["pl_amp_med_rel"] == pytest.approx(2.0) and row["pl_amp_med_d5m"] == pytest.approx(1.0)
    assert out[out["t"] == 2370].iloc[0]["pl_amp_med_rel"] == pytest.approx(1.0)
