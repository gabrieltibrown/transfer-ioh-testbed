"""Served predictions against offline predictions for the same moment.

The offline reference is the training path: features (or the CNN input) built
from the stored case at time t, then the model. Two uses:

- ``request_from_case`` builds the request Flink would send at time t from the
  stored case (same selection rule as ``RawBuffer.collect``), so the server's
  code path can be checked without the pipeline (unit test).
- ``ioh-parity RUN_DIR`` reads a live run's predictions, maps each window end
  back to case time with the replay's ``t0_wall``, computes the offline risk
  there and reports the differences.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from ioh_testbed.inference.model_server import PROFILES, load_model, load_static
from ioh_testbed.models.cnn import ECG_HZ, PLETH_HZ
from ioh_testbed.models.features import NUMERIC_LABELS, case_features
from ioh_testbed.models.labels import HORIZONS_S, clean_readings, intubation_time

PACKET_S = 10.0
NPZ_NIBP = {"NIBP_SBP": "nibp_sbp", "NIBP_DBP": "nibp_dbp", "NIBP_MBP": "nibp_map"}


def load_npz(path: Path) -> dict:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def _packets(z: dict, label: str, hz: float):
    """The stored segments cut into 10 s packets from each segment start, as replay does."""
    t0s, ns, v = z[f"wave__{label}_t0"], z[f"wave__{label}_n"], z[f"wave__{label}_v"].astype(np.float64)
    n_pk = round(PACKET_S * hz)
    off = 0
    for t0, n in zip(t0s, ns):
        for k in range(0, int(n), n_pk):
            yield t0 + k / hz, v[off + k: off + min(k + n_pk, int(n))]
        off += int(n)


def request_from_case(z: dict, caseid: int, t: float, model: str) -> dict:
    """The body Flink sends at grid time t (case seconds) for ``model``."""
    series: dict = {}
    for label, lb_ms in PROFILES[model].items():
        lb = lb_ms / 1000.0
        if label in NPZ_NIBP:
            tt, vv = z["nibp_t"], z[NPZ_NIBP[label]]
        elif label in ("ECG_II", "PLETH"):
            hz = ECG_HZ if label == "ECG_II" else PLETH_HZ
            pk = [{"t0Ms": t0 * 1000.0, "hz": hz, "v": [None if not np.isfinite(x) else float(x) for x in v]}
                  for t0, v in _packets(z, label, hz) if t0 <= t and t0 + (v.size - 1) / hz > t - lb]
            if pk:
                series[label] = {"packets": pk}
            continue
        elif f"num__{label}_t" in z:
            tt, vv = z[f"num__{label}_t"], z[f"num__{label}_v"]
        else:
            continue
        m = (tt <= t) & (tt > t - lb)
        if m.any():
            series[label] = {"tMs": (tt[m] * 1000.0).tolist(),
                             "v": [None if not np.isfinite(x) else float(x) for x in vv[m]]}
    return {"caseId": str(caseid), "windowEndMs": t * 1000.0, "series": series}


class Offline:
    """Training-path predictions for one stored case."""

    def __init__(self, model: str, z: dict, case: dict, models_dir: Path):
        self.model_name = model
        self.m = load_model(model, models_dir)
        self.z = z
        self.case = case
        self.r = clean_readings(z["nibp_t"], z["nibp_sbp"], z["nibp_dbp"], z["nibp_map"])
        self.t_int = (intubation_time(z["num__ETCO2_t"], z["num__ETCO2_v"]) if "num__ETCO2_t" in z else None)

    def predict(self, t: float) -> dict[int, float]:
        if self.model_name == "gbm":
            nums = {lb: (self.z[f"num__{lb}_t"], self.z[f"num__{lb}_v"]) for lb in NUMERIC_LABELS
                    if f"num__{lb}_t" in self.z}
            # the server only knows intubation once it has happened
            t_int = self.t_int if self.t_int is not None and self.t_int + 60 <= t else np.nan
            f = case_features(np.array([t]), self.r, nums, self.case, t_int)[self.m.features]
            return {h: float(mm.predict_proba(f)[0, 1]) for h, mm in self.m.models.items()}
        if self.model_name == "rule":
            return self.m.predict(t, request_from_case(self.z, 0, t, "rule")["series"], None)
        from ioh_testbed.models.cnn import prepare_window, scalars, wave_window
        i = np.searchsorted(self.r.t, t, side="right") - 1
        last_map = float(self.r.map[i]) if i >= 0 else np.nan
        since = float(t - self.r.t[i]) if i >= 0 else np.nan
        w = {lb: (self.z[f"wave__{lb}_t0"], self.z[f"wave__{lb}_n"], self.z[f"wave__{lb}_v"].astype(np.float32))
             for lb in ("ECG_II", "PLETH")}
        x = prepare_window(wave_window(*w["ECG_II"], ECG_HZ, t), wave_window(*w["PLETH"], PLETH_HZ, t))
        s = scalars(np.array([last_map]), np.array([since]))
        torch = self.m.torch
        with torch.no_grad():
            out = torch.sigmoid(self.m.net(torch.from_numpy(x[None]), torch.from_numpy(s))).numpy()[0]
        return {int(h): float(out[k]) for k, h in enumerate(HORIZONS_S)}


def compare_run(run_dir: Path, data: Path, index_path: Path, models_dir: Path) -> dict:
    meta = json.loads((run_dir / "meta.json").read_text())
    model = meta["model"]["name"]
    t0_wall = meta["result"]["t0_wall"]
    speed = meta["result"].get("speed", 1.0)
    static = load_static(index_path)
    preds = [json.loads(line) for line in (run_dir / "predictions.jsonl").read_text().splitlines() if line.strip()]
    rows = []
    offline: dict[int, Offline] = {}
    for p in preds:
        inf = p.get("inference", {})
        stub = inf.get("stub") or {}
        if inf.get("status") != "ok" or not stub.get("risks"):
            continue
        caseid = int(str(p["caseId"]).split("-")[0])
        if caseid not in offline:
            offline[caseid] = Offline(model, load_npz(data / f"{caseid}.npz"), static.get(caseid, {}), models_dir)
        t_case = (p["windowEndMs"] / 1000.0 - t0_wall) * speed
        ref = offline[caseid].predict(t_case)
        for h in (int(x) for x in HORIZONS_S):
            served = stub["risks"].get(str(h))
            if served is None or not np.isfinite(ref[h]):
                continue
            rows.append({"case": caseid, "t": t_case, "h": h, "served": served, "offline": ref[h],
                         "pre_intubation": stub.get("t_intubation_s") is None})
    if not rows:
        return {"model": model, "n": 0}
    d = np.array([abs(r["served"] - r["offline"]) for r in rows])
    post = np.array([abs(r["served"] - r["offline"]) for r in rows if not r["pre_intubation"]])
    return {
        "model": model, "run_id": meta["run_id"], "n": len(rows), "cases": sorted({r["case"] for r in rows}),
        "abs_diff_max": float(d.max()), "abs_diff_p99": float(np.percentile(d, 99)),
        "abs_diff_median": float(np.median(d)), "share_within_1e-6": float((d <= 1e-6).mean()),
        "share_within_0.01": float((d <= 0.01).mean()),
        "post_intubation_abs_diff_max": float(post.max()) if post.size else None,
        "worst": sorted(rows, key=lambda r: -abs(r["served"] - r["offline"]))[:5],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ioh-parity", description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--data", type=Path, default=Path("data/models"))
    ap.add_argument("--index", type=Path, default=Path("data/models/index.json"))
    ap.add_argument("--models-dir", type=Path, default=Path("sprints/07-08_models/models"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    res = compare_run(args.run_dir, args.data, args.index, args.models_dir)
    text = json.dumps(res, indent=1, default=float)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")
    return 0 if res.get("n") else 1


if __name__ == "__main__":
    sys.exit(main())
