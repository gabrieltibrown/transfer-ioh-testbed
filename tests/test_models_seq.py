import numpy as np
import torch

from ioh_testbed.models.seq import STEP_S, GRUNet, TCNNet, _bin_numeric, case_steps


def brute(t, v, steps):
    out = []
    for s in steps:
        past = t <= s
        inb = (t > s - STEP_S) & past
        last = v[past][-1] if past.any() else np.nan
        since = min((s - t[past][-1]) / 60, 30) if past.any() else np.nan
        mn, mx = (v[inb].min(), v[inb].max()) if inb.any() else (np.nan, np.nan)
        out.append([last, mn, mx, float(inb.any()), since])
    return np.array(out)


def test_bin_numeric_matches_brute_force():
    rng = np.random.default_rng(0)
    t = rng.uniform(40, 900, 60)
    t[5] = 300.0  # exactly on a step boundary belongs to that step's bin
    t = np.sort(t)
    v = rng.normal(80, 10, t.size)
    steps = np.arange(STEP_S, 1000, STEP_S)
    np.testing.assert_allclose(_bin_numeric(t, v, steps), brute(t, v, steps), rtol=1e-5, equal_nan=True)


class FakeNpz(dict):
    @property
    def files(self):
        return list(self)


def _case(nibp_t, hr_t):
    return FakeNpz({
        "nibp_t": np.asarray(nibp_t, float), "nibp_sbp": np.full(len(nibp_t), 120.0),
        "nibp_dbp": np.full(len(nibp_t), 70.0), "nibp_map": np.array([90.0, 80, 70, 60, 50][: len(nibp_t)]),
        "num__HR_t": np.asarray(hr_t, float), "num__HR_v": np.full(len(hr_t), 70.0),
    })


def test_steps_use_only_the_past():
    a = _case([100, 400, 700, 1000], np.arange(0, 1200, 2.0))
    b = _case([100, 400, 700, 1000, 1150], np.arange(0, 1200, 2.0))
    b["num__HR_v"][b["num__HR_t"] > 800] = 140.0
    case = {"age": 50, "sex": "M"}
    _, xa, names, _ = case_steps(a, case, 200.0, 1200.0, ["HR"])
    _, xb, _, _ = case_steps(b, case, 200.0, 1200.0, ["HR"])
    k = int(800 / STEP_S) - 1  # step at t = 780 ends before the change
    np.testing.assert_array_equal(np.nan_to_num(xa[: k + 1], nan=-1), np.nan_to_num(xb[: k + 1], nan=-1))
    assert not np.array_equal(np.nan_to_num(xa[-1], nan=-1), np.nan_to_num(xb[-1], nan=-1))
    assert "cuff_map" in names and "HR_last" in names


def test_aux_targets_are_the_next_reading():
    z = _case([100, 400, 700], [0.0])
    steps, _, _, aux = case_steps(z, {}, 50.0, 900.0, ["HR"])
    i = list(steps).index(390.0)
    assert aux[i, 0] == z["nibp_map"][1] and aux[i, 1] == z["nibp_map"][1:].min()
    assert np.isnan(aux[list(steps).index(720.0), 0])


def test_networks_are_causal():
    torch.manual_seed(0)
    for net in (GRUNet(4, 8), GRUNet(4, 8, static=[3], static_mode="init"), TCNNet(4, 8, layers=3)):
        net.eval()
        x = torch.randn(1, 50, 4)
        y = x.clone()
        y[:, 30:] += 5.0
        a, b = net(x)[0], net(y)[0]
        assert torch.allclose(a[:, :30], b[:, :30], atol=1e-6)
        assert not torch.allclose(a[:, 30:], b[:, 30:])


def test_art_labels():
    from ioh_testbed.models.labels_art import MASKED, label_case_art

    t = np.arange(0, 3000, 2.0)
    v = np.full(t.size, 80.0)
    v[(t > 1000) & (t <= 1100)] = 55.0  # 100 s below 65
    v[(t > 2000) & (t <= 2030)] = 55.0  # 30 s dip: the 1-min median stays above 65
    g = np.arange(600, 2400, 30.0)
    df = label_case_art(t, v, g).set_index("t")
    assert df.loc[840, "y_150"] == 0 and df.loc[840, "y_300"] == 1  # low from ~30 s into the dip
    # a minute that is already half over at t does not count for t
    t2 = np.arange(0, 3000, 2.0)
    v2 = np.full(t2.size, 80.0)
    v2[(t2 > 1170) & (t2 <= 1230)] = 55.0
    d2 = label_case_art(t2, v2, g).set_index("t")
    assert d2.loc[1200, "y_150"] == 0 and d2.loc[1170, "y_150"] == 1
    assert not df.loc[1110, "valid"] and df.loc[990, "valid"]
    assert df.loc[1950, "y_150"] == 0
    gap = t > 2100
    df2 = label_case_art(t[~gap], v[~gap], g).set_index("t")
    assert df2.loc[2070, "y_150"] == MASKED
