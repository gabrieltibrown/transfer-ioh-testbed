import numpy as np
import pytest

from ioh_testbed.models.features import case_features, feature_names, last_value, window_stats
from ioh_testbed.models.labels import clean_readings


def test_window_stats_match_brute_force():
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 3000, 800))
    v = 70 + 0.01 * t + rng.normal(0, 2, t.size)
    ends = np.array([100.0, 900.0, 2999.0])
    w = window_stats(t, v, ends, 600.0)
    for k, e in enumerate(ends):
        m = (t > e - 600) & (t <= e)
        assert w["n"][k] == m.sum()
        assert w["mean"][k] == pytest.approx(v[m].mean())
        assert w["std"][k] == pytest.approx(v[m].std(), rel=1e-6)
        assert w["slope"][k] == pytest.approx(np.polyfit(t[m], v[m], 1)[0] * 60, rel=1e-6)


def test_last_value_respects_max_age():
    t = np.array([0.0, 10.0])
    out = last_value(t, np.array([1.0, 2.0]), np.array([5.0, 15.0, 100.0]), 60.0)
    assert out[0] == 1.0 and out[1] == 2.0
    assert np.isnan(out[2])  # newest value is 90 s old


def test_features_never_look_ahead():
    r = clean_readings(np.arange(0, 3600, 150.0), np.full(24, 120.0), np.full(24, 70.0), np.full(24, 85.0))
    t = np.arange(0, 3600, 2.0)
    hr = 70 + np.sin(t / 100)
    grid = np.array([1200.0, 1800.0])
    case = {"age": 60, "sex": "M", "bmi": 25, "asa": 2, "emop": 0, "department": "General surgery"}
    full = case_features(grid, r, {"HR": (t, hr)}, case, 100.0)
    cut = t <= 1800
    r_cut = clean_readings(np.arange(0, 1801, 150.0), np.full(13, 120.0), np.full(13, 70.0), np.full(13, 85.0))
    past = case_features(grid, r_cut, {"HR": (t[cut], hr[cut])}, case, 100.0)
    assert full.equals(past)
    assert list(full.columns) == feature_names()
    assert full["has_bis"].iloc[0] == 0 and np.isnan(full["bis_mean"].iloc[0]) and full["has_hr"].iloc[0] == 1
    assert full["sex_male"].iloc[0] == 1 and full["dept_general"].iloc[0] == 1


def test_impossible_values_are_dropped():
    grid = np.array([100.0])
    r = clean_readings([0.0], [120.0], [70.0], [85.0])
    f = case_features(grid, r, {"SPO2": (np.array([50.0, 90.0]), np.array([0.0, 98.0]))}, {}, 0.0)
    assert f["spo2_mean"].iloc[0] == 98.0
