import numpy as np
import pandas as pd

from ioh_testbed.models.dataset import align_nibp, dedup_readings, eligible_cases, subject_split


def test_dedup_keeps_first_appearance_of_each_reading():
    t = np.arange(0, 20, 2.0)
    sbp = np.array([120, 120, 120, 110, 110, np.nan, 110, 100, 100, 100], dtype=float)
    dbp = np.array([70, 70, 70, 60, 60, 60, 60, 55, 55, 55], dtype=float)
    mbp = np.array([85, 85, 85, 75, 75, 75, 75, 66, 66, 66], dtype=float)
    r = dedup_readings(t, sbp, dbp, mbp)
    assert r["t"].tolist() == [0.0, 6.0, 14.0]
    assert r["map"].tolist() == [85.0, 75.0, 66.0]


def test_dedup_splits_on_any_component_change():
    r = dedup_readings(np.array([0.0, 2.0]), np.array([120.0, 120.0]), np.array([70.0, 71.0]), np.array([85.0, 85.0]))
    assert len(r) == 2


def test_align_nibp_joins_on_time():
    t = np.array([0.0, 2.0, 4.0])
    r = align_nibp({"sbp": (t, np.array([120.0, 120, 100])),
                    "dbp": (t[1:], np.array([70.0, 60])),
                    "map": (t, np.array([85.0, 85, 70]))})
    assert r["t"].tolist() == [2.0, 4.0] and r["map"].tolist() == [85.0, 70.0]


def test_subject_split_is_disjoint_deterministic_and_stable():
    subjects = {c: c // 2 for c in range(1000)}  # two cases per subject
    a = subject_split(subjects, seed=0)
    assert a == subject_split(subjects, seed=0)
    parts = [set(a[k]) for k in ("train", "val", "test")]
    assert sum(map(len, parts)) == 1000 and not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    for k, part in zip(("train", "val", "test"), parts):
        assert {subjects[c] for c in part}.isdisjoint({subjects[c] for p in parts if p is not part for c in p})
    assert abs(len(a["train"]) - 600) <= 60 and abs(len(a["test"]) - 200) <= 50
    # adding cases does not move an existing subject
    more = {**subjects, **{c: c // 2 for c in range(1000, 1100)}}
    b = subject_split(more, seed=0)
    for k in a:
        assert set(a[k]) <= set(b[k])


def test_eligible_cases_requires_level_a_tracks_and_no_arterial_line():
    tracks = pd.DataFrame({"caseid": [1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3],
                           "tname": ["Solar8000/NIBP_MBP", "SNUADC/ECG_II", "SNUADC/PLETH", "Solar8000/ETCO2",
                                     "Solar8000/NIBP_MBP", "SNUADC/ECG_II", "SNUADC/PLETH", "Solar8000/ETCO2", "SNUADC/ART",
                                     "Solar8000/NIBP_MBP", "SNUADC/ECG_II", "SNUADC/PLETH", "Solar8000/ETCO2"]})
    clinical = pd.DataFrame({"caseid": [1, 2, 3], "ane_type": ["General", "General", "General"], "age": [40.0, 50.0, 12.0]})
    assert eligible_cases(clinical, tracks) == [1]
