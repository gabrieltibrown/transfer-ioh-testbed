import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ioh_testbed.models.cnn import (
    N,
    WaveNet,
    prepare_window,
    select_points,
    wave_window,
)


def test_wave_window_places_samples_by_time_and_marks_gaps():
    hz = 10.0
    # two segments: [0, 5) s and [7, 20) s
    t0s, ns = np.array([0.0, 7.0]), np.array([50, 130])
    v = np.concatenate([np.arange(50), 1000 + np.arange(130)]).astype(np.float32)
    w = wave_window(t0s, ns, v, hz, t_end=10.0, span=6.0)   # (4, 10]
    assert w.size == 60
    assert w[0] == 41                      # t = 4.1 -> sample 41 of segment 1
    assert w[8] == 49 and np.isnan(w[9])   # 4.9 is the last sample before the gap
    assert np.isnan(w[28]) and w[29] == 1000  # t = 7.0 (index 29) starts segment 2
    assert w[-1] == 1030                   # t = 10.0
    assert np.isnan(wave_window(t0s, ns, v, hz, t_end=100.0, span=6.0)).all()


def test_prepare_window_shape_normalisation_and_gaps():
    rng = np.random.default_rng(0)
    ecg = rng.normal(5, 2, 30000)
    ecg[:4000] = np.nan
    x = prepare_window(ecg, rng.normal(50, 10, 7500))
    assert x.shape == (2, N) and x.dtype == np.float32
    assert np.all(x[0, :1000] == 0) and abs(x[1].mean()) < 1e-3 and x[1].std() == pytest.approx(1, abs=1e-3)


def test_network_output_shape():
    m = WaveNet().eval()
    out = m(torch.zeros(3, 2, N), torch.zeros(3, 2))
    assert tuple(out.shape) == (3, 3)


def test_select_points_keeps_positives_and_reweights_negatives():
    import pandas as pd
    n = 4000
    s = pd.DataFrame({"part": ["train"] * n + ["val"] * 100, "y_150": 0, "y_300": 0, "y_600": 0})
    s.loc[:99, "y_600"] = 1
    p = select_points(s)
    assert (p.index[:100] == range(100)).all() and (p.loc[:99, "weight"] == 1).all()
    neg = p[(p["part"] == "train") & (p.index >= 100)]
    assert abs(len(neg) - 0.25 * (n - 100)) < 150 and (neg["weight"] == 4).all()
    assert (p["part"] == "val").sum() == 100
