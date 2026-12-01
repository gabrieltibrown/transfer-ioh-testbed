"""The model server's code path against the training path, on a stored case.

Needs the level-A cohort under data/models (built by ioh-dataset); skipped otherwise.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

DATA = Path("data/models")
MODELS = Path("sprints/07-08_models/models")
pytestmark = pytest.mark.skipif(not (DATA / "index.json").exists(), reason="level-A cohort not built")


@pytest.fixture(scope="module")
def case():
    from ioh_testbed.models.parity import load_npz
    man = json.loads(Path("src/ioh_testbed/replay/manifest_level_a.json").read_text())
    caseid = man["cases"][0]["caseid"]
    return caseid, load_npz(DATA / f"{caseid}.npz")


@pytest.mark.parametrize("model", ["rule", "gbm", "cnn"])
def test_served_equals_offline(model, case):
    pytest.importorskip("torch")
    from ioh_testbed.inference.model_server import load_static, make_app
    from ioh_testbed.models.parity import Offline, request_from_case

    caseid, z = case
    static = load_static(DATA / "index.json")
    app = make_app(model, MODELS, DATA / "index.json", workers=1)
    c = TestClient(app)
    off = Offline(model, z, static[caseid], MODELS)
    # walk forward on the 30 s grid from the start so the server sees EtCO2 from the beginning
    diffs = []
    for t in np.arange(30.0, 3600.0, 30.0):
        r = c.post("/predict", json=request_from_case(z, caseid, float(t), model)).json()
        assert r["status"] == "ok"
        ref = off.predict(float(t))
        for h in ("150", "300", "600"):
            if r["risks"][h] is not None and np.isfinite(ref[int(h)]):
                diffs.append(abs(r["risks"][h] - ref[int(h)]))
    assert diffs and max(diffs) < 1e-4
    stats = c.get("/stats").json()
    assert stats["served"] == len(np.arange(30.0, 3600.0, 30.0)) and stats["service_ms_p50"] is not None


def test_profile_lists_what_flink_must_forward():
    from ioh_testbed.inference.model_server import PROFILES, raw_arg
    assert set(PROFILES["cnn"]) >= {"ECG_II", "PLETH", "NIBP_MBP"}
    assert "ETCO2" in PROFILES["gbm"] and PROFILES["gbm"]["NIBP_MBP"] == 1_800_000
    assert raw_arg("rule").count(":") == 3
