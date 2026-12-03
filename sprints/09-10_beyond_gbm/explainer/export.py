"""Data for the model explainer page: one validation patient at one moment.

Every model output here is real: the sprint 07-08 rule, tier 2 gradient
boosting and tier 3 CNN, and the sprint 09-10 GRUs (level A, and level A plus
the arterial line), applied to a level-B validation case none of them trained
on. The case's ECG is fetched again from VitalDB at 500 Hz for the CNN (level
B stores it at 100 Hz).

    uv run --with shap python sprints/09-10_beyond_gbm/explainer/export.py --scan
    uv run --with shap python sprints/09-10_beyond_gbm/explainer/export.py --case 4211 --t 720 --out page/data.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ioh_testbed.models.cnn import ECG_HZ, PLETH_HZ, WaveNet, prepare_window, scalars, wave_window
from ioh_testbed.models.dataset import API, extract_case
from ioh_testbed.models.features import NUMERIC_LABELS, case_features
from ioh_testbed.models.labels import clean_readings
from ioh_testbed.models.seq import ART_RANGES, EXPERIMENTS, STEP_S, SeqData, build_model, rows

H = 300
HK = [150, 300, 600]
K = HK.index(H)
B = Path("data/models_b")
M07 = Path("sprints/07-08_models/models")
SPLIT_B = Path("sprints/09-10_beyond_gbm/split_b.json")
R07 = Path("sprints/07-08_models/results")
CFG = {e["id"]: e for e in EXPERIMENTS}
WIN_BEFORE, WIN_AFTER = 3600.0, 900.0


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def load_b(caseid):
    with np.load(B / f"{caseid}.npz") as z:
        return {k: z[k] for k in z.files}


def case_meta(caseid):
    return next(c for c in json.loads((B / "index.json").read_text())["cases"] if c["caseid"] == caseid)


def ecg500(caseid):
    cache = Path("data/explainer") / f"{caseid}_a.npz"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        pq = cache.with_suffix(".parquet")
        with urllib.request.urlopen(f"{API}/{caseid}.parquet", timeout=300) as r:
            pq.write_bytes(r.read())
        res = extract_case(pq, caseid, "a")
        pq.unlink()
        np.savez_compressed(cache, **{k: v for k, v in res.arrays.items() if k.startswith("wave__")})
    with np.load(cache) as z:
        return {k: z[k] for k in z.files}


def recall_threshold(y, p, recall=0.8):
    """Score at which this share of validation events is flagged (the sprint 07-08 operating point)."""
    pos = np.sort(p[y == 1])
    return float(pos[int(np.floor((1 - recall) * pos.size))])


# ------------------------------------------------------------------ GRUs

class Gru:
    def __init__(self, root, out, exp, extra_root=None):
        self.d = SeqData(Path(root))
        self.out, self.cfg = Path(out), CFG[exp]
        self.nets = []
        for f in sorted(self.out.glob(f"{exp}_s*.pt")):
            if f.stem.split("_s")[-1].isdigit():
                net = build_model(self.cfg, self.d.X.shape[1])
                net.load_state_dict(torch.load(f, map_location="cpu"))
                net.eval()
                self.nets.append(net)
        va = rows(self.d, self.d.ids("val"))
        p = np.mean([np.load(f) for f in sorted(self.out.glob(f"{exp}_s*_val.npy"))], axis=0)
        m = self.d.V[va] & (self.d.Y[va, K] >= 0)
        self.threshold = recall_threshold(self.d.Y[va][m, K], p[m, K])
        self.extra_root = Path(extra_root) if extra_root else None

    def case_x(self, caseid):
        root = self.extra_root or None
        if root is None:
            i = next(j for j, c in enumerate(self.d.cases) if c["caseid"] == caseid)
            return self.d.X[self.d.sl[i]], self.d.names
        meta = json.loads((root / "steps.json").read_text())
        off = np.concatenate([[0], np.cumsum([c["n"] for c in meta["cases"]])])
        i = next(j for j, c in enumerate(meta["cases"]) if c["caseid"] == caseid)
        raw = np.load(root / "steps.npz")["X"][off[i]:off[i + 1]]
        return self.d.transform(raw), meta["names"]

    def run(self, caseid, t):
        x, names = self.case_x(caseid)
        k = round(t / STEP_S) - 1
        risk, grads = [], []
        for net in self.nets:
            xt = torch.from_numpy(x[None].copy()).requires_grad_(True)
            out = torch.sigmoid(net(xt)[0])[0]
            risk.append(out[:, K].detach().numpy())
            out[k, K].backward()
            grads.append((xt.grad[0] * xt[0]).abs().detach().numpy())  # input x gradient per step and input
        risk = np.mean(risk, axis=0)
        g = np.mean(grads, axis=0)[: k + 1]
        return {"risk": risk, "k": k, "influence_step": g.sum(axis=1), "influence_input": g[:, : len(names)],
                "names": names, "x": x[: k + 1, : len(names)]}


# ------------------------------------------------------------------ main pieces

def gbm_models():
    d = pickle.loads((M07 / f"gbm_h{H}.pkl").read_bytes())
    return d["model"], d["features"]


def gbm_features(z, case, grid, t_int):
    r = clean_readings(z["nibp_t"], z["nibp_sbp"], z["nibp_dbp"], z["nibp_map"])
    nums = {lb: (z[f"num__{lb}_t"], z[f"num__{lb}_v"]) for lb in NUMERIC_LABELS if f"num__{lb}_t" in z}
    return case_features(np.asarray(grid, float), r, nums, case, t_int)


def scan(cases):
    s = pd.read_parquet(B / "samples.parquet")
    gbm, feats = gbm_models()
    gru = Gru("data/models/seq", "results/models/seq", "gru_big_more", extra_root=B / "seq_cuff_a")
    for c in cases:
        z, meta = load_b(c), case_meta(c)
        g = s[(s.caseid == c) & s.valid]
        p = gbm.predict_proba(gbm_features(z, meta, g.t, float(g.t_intubation.iloc[0]))[feats])[:, 1]
        r = gru.run(c, float(g.t.iloc[0]))["risk"]
        gr = r[(g.t.to_numpy() / STEP_S).round().astype(int) - 1]
        df = pd.DataFrame({"t": g.t, "map": g.last_map, "y": g[f"y_{H}"], "gbm": p.round(3), "gru": gr.round(3)})
        print(c, "gru thr", round(gru.threshold, 3))
        print(df[(df.y == 1) | (df.y.shift(-4) == 1)].head(25).to_string())


def art_models(caseid, t, z, meta, r, grid, rnd):
    """The arterial-line versions of the rule, gradient boosting and CNN,
    trained on the arterial-line cohort's training patients (cuff label)."""
    import shap
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression

    from ioh_testbed.models import cnn_art
    from ioh_testbed.models.seq import GBM, history_features
    out = {}
    sp = json.loads(SPLIT_B.read_text())
    part = {c: k for k in ("train", "val", "test") for c in sp[k]}
    s = pd.read_parquet(B / "samples.parquet")
    s = s[s["valid"]].assign(part=lambda d: d["caseid"].map(part))
    y = s[f"y_{H}"].to_numpy()
    tr = ((s["part"] == "train") & (y >= 0)).to_numpy()
    va = ((s["part"] == "val") & (y >= 0)).to_numpy()
    here = (s["caseid"] == caseid).to_numpy()

    # rule on the current arterial MAP (last cleaned value within 60 s), calibrated on training patients
    X = history_features(B, B / "samples.parquet", art=True).loc[s.index]
    # current arterial MAP, or the last cuff reading while the line is not reading
    a = X["art_mbp_last"].fillna(s["last_map"]).to_numpy()
    lr = LogisticRegression().fit(-a[tr & np.isfinite(a)].reshape(-1, 1), y[tr & np.isfinite(a)])
    score = -np.nan_to_num(a, nan=1e3)
    thr_map = -recall_threshold(y[va], score[va])
    now = float(a[here & (s["t"] == t).to_numpy()][0])
    prob = lambda v: lr.predict_proba(-np.nan_to_num(v, nan=1e3).reshape(-1, 1))[:, 1]
    gm = here & (s["t"] <= t).to_numpy()
    out["rule_art"] = {"risk": float(prob(np.array([now]))[0]), "alarm": now <= thr_map, "threshold_map": round(thr_map, 1),
                       "last_map": round(now, 1), "since_s": 0.0,
                       "trace": {"t": s["t"].to_numpy()[gm].tolist(), "risk": rnd(prob(a[gm]))}}

    # gradient boosting with the arterial window statistics
    gbm = HistGradientBoostingClassifier(**GBM, random_state=0).fit(X[tr], y[tr])
    pv = gbm.predict_proba(X[va])[:, 1]
    thr = recall_threshold(y[va], pv)
    row = X[here & (s["t"] == t).to_numpy()]
    p = float(gbm.predict_proba(row)[0, 1])
    ex = shap.TreeExplainer(gbm)
    sv = np.asarray(ex.shap_values(row)).reshape(-1)
    out["gbm_art"] = {"risk": p, "alarm": p >= thr, "threshold": thr, "base_logodds": float(np.ravel(ex.expected_value)[0]),
                      "features": [{"name": n, "value": None if not np.isfinite(v) else round(float(v), 3), "shap": round(float(c), 4)}
                                   for n, v, c in zip(X.columns, row.iloc[0].to_numpy(float), sv)],
                      "n_features": int(X.shape[1]),
                      "trace": {"t": s["t"].to_numpy()[gm].tolist(), "risk": rnd(gbm.predict_proba(X[gm])[:, 1])}}

    # CNN on the arterial waveform (three seeds averaged)
    nets = []
    for f in sorted(Path("results/models/cnn_art").glob("art_cuff_s*.pt")):
        net = cnn_art.ArtNet(1)
        net.load_state_dict(torch.load(f, map_location="cpu"))
        net.eval()
        nets.append(net)
    vfs = sorted(Path("results/models/cnn_art").glob("art_cuff_s*_val.npz"))
    vp = np.mean([np.load(f)["pv"][:, K] for f in vfs], axis=0)
    keys = list(map(tuple, np.load(vfs[0])["keys"]))
    vy = s.set_index(["caseid", "t"]).loc[keys, f"y_{H}"].to_numpy()
    thr = recall_threshold(vy[vy >= 0], vp[vy >= 0])
    w = (z["wave__ART_t0"], z["wave__ART_n"], z["wave__ART_v"].astype(np.float32), 100.0)

    def inp(tt):
        x = cnn_art.channels(cnn_art.resample(wave_window(*w[:3], 100.0, tt), 100.0), np.full(cnn_art.N, np.nan), np.full(cnn_art.N, np.nan))[:1]
        j = np.searchsorted(r.t, tt, side="right") - 1
        sc = np.array([[(r.map[j] - 80.0) / 15.0, min(tt - r.t[j], 600.0) / 300.0]], np.float32)
        return torch.from_numpy(x[None].copy()), torch.from_numpy(sc)

    x, sc = inp(t)
    x.requires_grad_(True)
    risk = torch.stack([torch.sigmoid(n(x, sc))[0, K] for n in nets]).mean()
    risk.backward()
    sal = (x.grad[0, 0] * x[0, 0]).abs().detach().numpy()
    with torch.no_grad():
        tr_ = [float(np.mean([torch.sigmoid(n(*inp(g)))[0, K].item() for n in nets])) for g in grid]
    out["cnn_art"] = {"risk": float(risk), "alarm": float(risk) >= thr, "threshold": thr,
                      "layers": [[16, 750], [32, 187], [64, 46], [64, 11], [128, 2]],
                      "saliency": {"bin_s": 1.0, "ART": rnd(sal.reshape(-1, int(cnn_art.HZ)).sum(1), 4)},
                      "trace": {"t": [float(g) for g in grid], "risk": rnd(np.array(tr_))}}
    return out


def export(caseid, t, out):
    z, meta = load_b(caseid), case_meta(caseid)
    s = pd.read_parquet(B / "samples.parquet")
    row = s[(s.caseid == caseid) & (s.t == t)].iloc[0]
    t_int = float(row.t_intubation)
    lo, hi = max(0.0, t - WIN_BEFORE), t + WIN_AFTER
    data = {"caseid": caseid, "t": t, "t_intubation": t_int, "horizon_s": H, "window": [lo, hi],
            "static": {k: meta.get(k) for k in ("age", "sex", "bmi", "asa", "emop", "department", "optype")}}

    # sources
    def series(lb, step=10.0):
        tt, vv = z[f"num__{lb}_t"].astype(float), z[f"num__{lb}_v"].astype(float)
        m = (tt >= lo) & (tt <= hi) & np.isfinite(vv)
        if lb in ART_RANGES:  # line setup and flushes, cleaned as the models do
            m &= (vv >= ART_RANGES[lb][0]) & (vv <= ART_RANGES[lb][1])
        if not m.any():
            return None
        b = np.floor(tt[m] / step) * step
        d = pd.Series(vv[m]).groupby(b).median()
        return {"t": d.index.tolist(), "v": d.round(1).tolist(), "n_raw": int(m.sum())}
    data["numerics"] = {lb: series(lb) for lb in (*NUMERIC_LABELS, "ART_MBP", "ART_SBP", "ART_DBP")
                        if f"num__{lb}_t" in z and series(lb)}
    r = clean_readings(z["nibp_t"], z["nibp_sbp"], z["nibp_dbp"], z["nibp_map"])
    m = (r.t >= lo) & (r.t <= hi)
    data["cuff"] = {"t": r.t[m].tolist(), "sbp": r.sbp[m].tolist(), "dbp": r.dbp[m].tolist(), "map": r.map[m].tolist()}
    a5 = ecg500(caseid)
    w = {lb: (a5[f"wave__{lb}_t0"], a5[f"wave__{lb}_n"], a5[f"wave__{lb}_v"].astype(np.float32)) for lb in ("ECG_II", "PLETH")}
    ecg, pl = wave_window(*w["ECG_II"], ECG_HZ, t), wave_window(*w["PLETH"], PLETH_HZ, t)
    art = wave_window(z["wave__ART_t0"], z["wave__ART_n"], z["wave__ART_v"].astype(np.float32), 100.0, t)
    e125 = np.nanmean(ecg.reshape(-1, 4), axis=1)
    rnd = lambda a, d=3: [None if not np.isfinite(v) else round(float(v), d) for v in a]
    data["waves"] = {"ECG_II": {"hz": 125, "native_hz": 500, "v": rnd(e125)}, "PLETH": {"hz": 125, "native_hz": 125, "v": rnd(pl, 2)},
                     "ART": {"hz": 100, "native_hz": 500, "v": rnd(art, 1)}}

    models = {}
    # rule
    pl_ = json.loads((M07 / "rule_last_map.json").read_text())["platt"][str(H)]
    i = np.searchsorted(r.t, t, side="right") - 1
    last_map, since = float(r.map[i]), float(t - r.t[i])
    thr_map = -json.loads((R07 / "tier1.json").read_text())["models"]["last_map"][f"h{H}"]["threshold"]
    grid = s[(s.caseid == caseid) & s.valid & (s.t >= lo) & (s.t <= t)].t.to_numpy()
    lm = np.array([float(r.map[np.searchsorted(r.t, g, side="right") - 1]) for g in grid])
    models["rule"] = {"risk": sigmoid(pl_["a"] * -last_map + pl_["b"]), "alarm": last_map <= thr_map,
                      "threshold_map": thr_map, "last_map": last_map, "last_t": float(r.t[i]), "since_s": since,
                      "trace": {"t": grid.tolist(), "risk": rnd(sigmoid(pl_["a"] * -lm + pl_["b"]))}}
    # gradient boosting with SHAP
    import shap
    gbm, feats = gbm_models()
    f = gbm_features(z, meta, [t], t_int)[feats]
    p = float(gbm.predict_proba(f)[0, 1])
    ex = shap.TreeExplainer(gbm)
    sv = np.asarray(ex.shap_values(f)).reshape(-1)
    base = float(np.ravel(ex.expected_value)[0])
    thr = json.loads((R07 / "tier2.json").read_text())["models"]["gbm"][f"h{H}"]["threshold"]
    ptrace = gbm.predict_proba(gbm_features(z, meta, grid, t_int)[feats])[:, 1]
    models["gbm"] = {"risk": p, "alarm": p >= thr, "threshold": thr, "base_logodds": base,
                     "features": [{"name": n, "value": None if not np.isfinite(v) else round(float(v), 3), "shap": round(float(c), 4)}
                                  for n, v, c in zip(feats, f.iloc[0].to_numpy(float), sv)],
                     "trace": {"t": grid.tolist(), "risk": rnd(ptrace)}}
    # CNN with input x gradient saliency
    ck = torch.load(M07 / "cnn.pt", map_location="cpu")
    net = WaveNet()
    net.load_state_dict(ck["state_dict"])
    net.eval()

    def cnn_at(tt, grad=False):
        j = np.searchsorted(r.t, tt, side="right") - 1
        x = torch.from_numpy(prepare_window(wave_window(*w["ECG_II"], ECG_HZ, tt), wave_window(*w["PLETH"], PLETH_HZ, tt))[None])
        sc = torch.from_numpy(scalars(np.array([float(r.map[j])]), np.array([float(tt - r.t[j])])))
        x.requires_grad_(grad)
        sc.requires_grad_(grad)
        o = torch.sigmoid(net(x, sc))[0, K]
        if not grad:
            return float(o)
        o.backward()
        return float(o), (x.grad[0] * x[0]).abs().detach().numpy(), (sc.grad[0] * sc[0]).abs().detach().numpy(), x[0].detach().numpy()
    pc, sal, ssal, xin = cnn_at(t, True)
    acts, h = [], torch.from_numpy(xin[None])
    with torch.no_grad():
        for layer in net.conv:
            h = layer(h)
            if isinstance(layer, torch.nn.MaxPool1d):
                acts.append(list(h.shape[1:]))
    thr = json.loads((R07 / "tier3.json").read_text())["models"]["cnn"][f"h{H}"]["threshold"]
    with torch.no_grad():
        ctrace = [cnn_at(g) for g in grid]
    models["cnn"] = {"risk": pc, "alarm": pc >= thr, "threshold": thr, "layers": acts,
                     "saliency": {"bin_s": 1.0, "ECG_II": rnd(sal[0].reshape(-1, 125).sum(1), 4),
                                  "PLETH": rnd(sal[1].reshape(-1, 125).sum(1), 4)},
                     "saliency_share": {"waveforms": float(sal.sum() / (sal.sum() + ssal.sum())), "last_map": float(ssal[0] / (sal.sum() + ssal.sum())),
                                        "since": float(ssal[1] / (sal.sum() + ssal.sum()))},
                     "input": {"ECG_II": rnd(xin[0], 2), "PLETH": rnd(xin[1], 2)},
                     "trace": {"t": grid.tolist(), "risk": rnd(np.array(ctrace))}}
    # GRUs
    for key, args in {"gru": ("data/models/seq", "results/models/seq", "gru_big_more", B / "seq_cuff_a"),
                      "gru_art": ("data/models_b/seq_cuff_ab", "results/models/seq_b_cuff_ab", "gru_big_aux", None)}.items():
        g = Gru(*args)
        o = g.run(caseid, t)
        steps = (np.arange(o["k"] + 1) + 1) * STEP_S
        groups = {}
        for j, n in enumerate(o["names"]):
            src = n.split("_")[0] if not n.startswith(("cuff", "hours", "intubated", "ART")) else (
                "cuff" if n.startswith("cuff") else "time" if n.startswith(("hours", "intub")) else "ART")
            if n in ("age", "bmi", "asa", "emergency", "sex_male") or n.startswith("dept"):
                src = "static"
            if n.startswith("PLETH_HR"):
                src = "PLETH_HR"
            groups.setdefault(src, []).append(j)
        models[key] = {"risk": float(o["risk"][o["k"]]), "alarm": bool(o["risk"][o["k"]] >= g.threshold), "threshold": g.threshold,
                       "n_steps": int(o["k"] + 1), "n_inputs": len(o["names"]),
                       "influence": {"t": steps.tolist(), "v": rnd(o["influence_step"] / o["influence_step"].max(), 4)},
                       "influence_by_source": {src: round(float(o["influence_input"][:, js].sum() / o["influence_input"].sum()), 4) for src, js in groups.items()},
                       "trace": {"t": steps.tolist(), "risk": rnd(o["risk"][: o["k"] + 1])},
                       "influence_grid": {src: rnd(o["influence_input"][:, js].sum(1) / o["influence_input"].sum(1).max(), 4)
                                          for src, js in groups.items()}}
    models.update(art_models(caseid, t, z, meta, r, grid, rnd))
    for mdl in models.values():
        mdl["alarm"] = bool(mdl["alarm"])
        mdl["risk"] = float(mdl["risk"])
    data["models"] = models

    # how many raw values each model reads at t, per source
    def count(lb, a, b):
        tt = z[f"num__{lb}_t"]
        return int(((tt > a) & (tt <= b)).sum()) if f"num__{lb}_t" in z else 0
    nums = [lb for lb in NUMERIC_LABELS if f"num__{lb}_t" in z]
    n_cuff = lambda a: int(((r.t > a) & (r.t <= t)).sum())
    data["consumed"] = {
        "rule": {"cuff": 1},
        "gbm": {"cuff": n_cuff(t - 1800), **{lb: count(lb, t - 600, t) for lb in nums}, "static": 9},
        "cnn": {"cuff": 1, "ECG_II": int(60 * ECG_HZ), "PLETH": int(60 * PLETH_HZ)},
        "gru": {"cuff": n_cuff(-1), **{lb: count(lb, -1, t) for lb in nums}, "static": 9},
        "rule_art": {"ART_MBP": 1},
        "gbm_art": {"cuff": n_cuff(t - 1800), **{lb: count(lb, t - 600, t) for lb in nums},
                    **{lb: count(lb, t - 1800, t) for lb in ("ART_MBP", "ART_SBP", "ART_DBP")}, "static": 9},
        "cnn_art": {"cuff": 1, "ART": 3000},
        "gru_art": {"cuff": n_cuff(-1), **{lb: count(lb, -1, t) for lb in (*nums, "ART_MBP", "ART_SBP", "ART_DBP")}, "static": 9},
    }
    data["outcome"] = {"y": int(row[f"y_{H}"]), "y_150": int(row.y_150), "y_600": int(row.y_600)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    print(out, f"{out.stat().st_size / 1e6:.2f} MB")
    print({k: (round(v["risk"], 3), v["alarm"]) for k, v in models.items()})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--case", type=int, default=4211)
    ap.add_argument("--t", type=float, default=720.0)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if a.scan:
        scan([4211, 5299, 3532, 5252, 5305, 6134])
    else:
        export(a.case, a.t, a.out)


if __name__ == "__main__":
    main()
