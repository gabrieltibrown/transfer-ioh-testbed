import numpy as np
import pandas as pd
import pytest

from ioh_testbed.models.baselines import last_map_score, trend_score
from ioh_testbed.models.evaluate import (
    CaseEvents,
    alarm_runs,
    ece,
    event_metrics,
    threshold_for_sensitivity,
)
from ioh_testbed.models.labels import clean_readings


def test_threshold_flags_the_requested_share_of_positives():
    y = np.array([1, 1, 1, 1, 1, 0, 0])
    s = np.array([5.0, 4, 3, 2, 1, 0, 9])
    thr = threshold_for_sensitivity(y, s, 0.8)
    assert ((s >= thr) & (y == 1)).sum() == 4


def test_ece_is_zero_when_calibrated_and_large_when_not():
    y = np.array([0, 1] * 50)
    assert ece(y, np.full(100, 0.5)) == pytest.approx(0.0)
    assert ece(y, np.full(100, 0.9)) == pytest.approx(0.4)


def test_alarm_runs_break_on_gaps():
    t = np.array([0, 30, 60, 120, 150, 180.0])
    s, e = alarm_runs(t, np.array([1, 1, 0, 1, 1, 1], dtype=bool))
    assert s.tolist() == [0.0, 120.0] and e.tolist() == [30.0, 180.0]


def test_event_metrics_detection_lead_time_and_false_alarms():
    t = np.arange(0, 3600, 30.0)
    score = np.zeros_like(t)
    score[(t >= 400) & (t < 1000)] = 1      # run ending before the onset at 1000: lead 1000 - 420
    score[(t >= 2000) & (t < 2100)] = 1     # run with no onset after it: false
    df = pd.DataFrame({"caseid": 1, "t": t, "score": score})
    ev = {1: CaseEvents(onsets=np.array([1000.0, 3000.0]), span_s=3600.0)}
    m = event_metrics(df, ev, threshold=0.5, horizon_s=300.0)
    assert m["episodes"] == 2 and m["episode_sensitivity"] == 0.5
    assert m["lead_time_median_s"] == pytest.approx(1000 - 420)
    assert m["false_alarms_per_hour"] == pytest.approx(1.0)


def test_rule_scores():
    r = clean_readings([0, 150, 300], [130, 120, 110], [70, 65, 55], [90, 84, 78])
    t = np.array([-10.0, 320.0])
    lm = last_map_score(r, t)
    assert np.isnan(lm[0]) and lm[1] == -78
    # slope -0.04 mmHg/s through the last three readings, extended to t + 300
    assert trend_score(r, t, 300.0)[1] == pytest.approx(-(78 - 0.04 * 320), abs=1e-6)
