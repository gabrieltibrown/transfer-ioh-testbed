import numpy as np
import pytest

from ioh_testbed.models.labels import (
    MASKED,
    clean_readings,
    episodes,
    grid,
    intubation_time,
    label_case,
    local_median_interval,
)


def readings(times, maps):
    maps = np.asarray(maps, dtype=float)
    return clean_readings(np.asarray(times, dtype=float), maps + 40, maps - 15, maps)


def test_intubation_needs_a_60s_hold_without_gaps():
    t = np.arange(0, 300, 2.0)
    v = np.zeros_like(t)
    v[(t >= 50) & (t < 90)] = 30      # 40 s: too short
    v[(t >= 120)] = 32
    assert intubation_time(t, v) == 120.0
    # a 20 s gap in the data restarts the hold
    keep = ~((t > 150) & (t < 170))
    assert intubation_time(t[keep], v[keep]) == 170.0
    assert intubation_time(t, np.zeros_like(t)) is None


def test_grid_is_30s_aligned_and_stops_10_min_before_end():
    g = grid(95.0, 2000.0)
    assert g[0] == 120.0 and g[-1] == 1380.0 and np.all(np.diff(g) == 30.0)
    assert grid(95.0, 600.0).size == 0


def test_artefact_readings_are_dropped():
    r = clean_readings([0, 60, 120], [120, 120, 60], [70, 70, 80], [85, 250, 70])
    assert r.t.tolist() == [0.0]


def test_labels_positive_negative_and_masked():
    # readings every 150 s; MAP drops below 65 at t=600
    r = readings([0, 150, 300, 450, 600, 750], [80, 78, 75, 70, 60, 70])
    df = label_case(r, np.array([300.0, 450.0, 570.0, 760.0]), horizons=(150.0, 300.0))
    # t=300: (300, 450] holds 450 (70) -> 0; (300, 600] holds 600 (60) -> 1
    assert df.loc[0, "y_150"] == 0 and df.loc[0, "y_300"] == 1 and df.loc[0, "anchor_300"] == 600.0
    # t=450: (450, 600] holds 600 -> 1 for both
    assert df.loc[1, "y_150"] == 1 and df.loc[1, "y_300"] == 1
    # t=570: last reading 450 (70) is >= 65 -> valid; horizon holds 600 -> 1
    assert bool(df.loc[2, "valid"]) and df.loc[2, "y_150"] == 1
    # t=760: no reading after 750 -> masked
    assert df.loc[3, "y_150"] == MASKED and df.loc[3, "y_300"] == MASKED


def test_labels_are_cumulative_across_horizons():
    r = readings(np.arange(0, 1800, 60.0), np.where(np.arange(30) == 20, 60, 80))
    df = label_case(r, np.arange(600, 1100, 30.0), horizons=(150.0, 300.0, 600.0))
    for a, b in (("y_150", "y_300"), ("y_300", "y_600")):
        pos = df[a] == 1
        assert (df.loc[pos, b] == 1).all()


def test_onset_only_and_no_post_episode_buffer():
    r = readings([0, 120, 240, 360, 480], [80, 60, 62, 70, 72])
    df = label_case(r, np.array([150.0, 270.0, 390.0]), horizons=(150.0,))
    # during the episode (last reading < 65): invalid
    assert not df.loc[0, "valid"] and not df.loc[1, "valid"]
    # first reading back >= 65: valid again immediately
    assert bool(df.loc[2, "valid"])


def test_sparse_nibp_makes_points_invalid():
    r = readings([0, 600, 1200, 1800, 2400], [80] * 5)  # every 10 min
    df = label_case(r, np.array([1250.0]), horizons=(150.0,))
    assert df.loc[0, "median_interval"] == pytest.approx(600.0) and not df.loc[0, "valid"]
    assert np.isinf(local_median_interval(np.array([0.0]), np.array([0.0])))[0]


def test_episode_onsets():
    r = readings([0, 60, 120, 180, 240, 300], [80, 60, 60, 70, 61, 80])
    assert episodes(r).tolist() == [60.0, 240.0]
