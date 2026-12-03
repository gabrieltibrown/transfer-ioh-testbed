"""Data for the explainer's performance page: validation predictions of the
four models on the same points, at 5 and 10 minutes.

- ``a``: level A (cuff only, 147 validation patients): the sprint 07-08 rule,
  tier 2 gradient boosting and tier 3 CNN, and the GRU with extra patients.
- ``b``: the arterial-line cohort (cuff label): each model without and with
  the arterial line, trained on that cohort's training patients.

Curves are thinned for the page; areas and their 95% intervals (patient
bootstrap) are computed on all points. Test patients are not used.

    uv run python sprints/09-10_beyond_gbm/explainer/export_perf.py --out page/perf.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from ioh_testbed.models.baselines import load_frame
from ioh_testbed.models.cnn import WaveNet, scalars, select_points
from ioh_testbed.models.seq import (
    EXPERIMENTS,
    STEP_S,
    SeqData,
    build_model,
    history_features,
    static_columns,
)

HS = (300, 600)
M07 = Path("sprints/07-08_models/models")
B = Path("data/models_b")
SPLIT_B = Path("sprints/09-10_beyond_gbm/split_b.json")
CFG = {e["id"]: e for e in EXPERIMENTS}
N_BOOT = 200


def step_keys(d: SeqData, ids):
    return pd.MultiIndex.from_tuples([(c["caseid"], (k + 1) * STEP_S) for i in ids for c in [d.cases[i]]
                                      for k in range(d.sl[i].stop - d.sl[i].start)], names=["caseid", "t"])


def seeds_mean(out: Path, exp: str, d: SeqData) -> pd.DataFrame:
    p = np.mean([np.load(f) for f in sorted(out.glob(f"{exp}_s*_val.npy"))], axis=0)
    return pd.DataFrame({h: p[:, k] for k, h in enumerate((150, 300, 600)) if h in HS}, index=step_keys(d, d.ids("val")))


def gbm_npz(out: Path, d: SeqData) -> pd.DataFrame:
    g = np.load(out / "gbm_tier2_val.npz")
    keys = step_keys(d, range(len(d.cases)))
    return pd.DataFrame({h: g["pv"][:, k] for k, h in enumerate((150, 300, 600)) if h in HS}, index=keys[g["rows"]])


# ------------------------------------------------------------------ level A

def level_a():
    s, _, _ = load_frame(Path("data/models"), Path("data/models/samples.parquet"), Path("sprints/07-08_models/split.json"))
    v = s[s["part"] == "val"].set_index(["caseid", "t"])
    preds = {}
    pl = json.loads((M07 / "rule_last_map.json").read_text())["platt"]
    preds["rule"] = pd.DataFrame({h: 1 / (1 + np.exp(-(pl[str(h)]["a"] * -v["last_map"] + pl[str(h)]["b"]))) for h in HS}, index=v.index)
    X = pd.read_parquet("data/models/features_tier2.parquet")
    sv = s[s["part"] == "val"]
    g = {}
    for h in HS:
        m = pickle.loads((M07 / f"gbm_h{h}.pkl").read_bytes())
        g[h] = m["model"].predict_proba(X.loc[sv.index, m["features"]])[:, 1]
    preds["gbm"] = pd.DataFrame(g, index=v.index)
    # CNN on the cached tier 3 windows
    pts = select_points(s)
    from ioh_testbed.models.cnn import N
    W = np.memmap("data/models/windows_tier3.f16", dtype=np.float16, mode="r", shape=(len(pts), 2, N))
    S = scalars(pts["last_map"].to_numpy(), pts["since_reading"].to_numpy())
    net = WaveNet()
    net.load_state_dict(torch.load(M07 / "cnn.pt", map_location="cpu")["state_dict"])
    net.eval()
    va = np.flatnonzero(pts["part"].to_numpy() == "val")
    out = []
    with torch.no_grad():
        for a in range(0, va.size, 1024):
            b = va[a:a + 1024]
            out.append(torch.sigmoid(net(torch.from_numpy(np.asarray(W[b], np.float32)), torch.from_numpy(S[b]))).numpy())
    p = np.concatenate(out)
    preds["cnn"] = pd.DataFrame({300: p[:, 1], 600: p[:, 2]},
                                index=pd.MultiIndex.from_frame(pts.iloc[va][["caseid", "t"]]))
    d = SeqData(Path("data/models/seq"))
    preds["gru"] = seeds_mean(Path("results/models/seq"), "gru_big_more", d)
    return v, preds


# ------------------------------------------------------------------ level B

def level_b():
    sp = json.loads(SPLIT_B.read_text())
    part = {c: k for k in ("train", "val", "test") for c in sp[k]}
    s = pd.read_parquet(B / "samples.parquet")
    s = s[s["valid"]].assign(part=lambda x: x["caseid"].map(part))
    v = s[s["part"] == "val"].set_index(["caseid", "t"])
    preds = {}
    pl = json.loads((M07 / "rule_last_map.json").read_text())["platt"]
    preds["rule"] = pd.DataFrame({h: 1 / (1 + np.exp(-(pl[str(h)]["a"] * -v["last_map"] + pl[str(h)]["b"]))) for h in HS}, index=v.index)
    X = history_features(B, B / "samples.parquet", art=True).loc[s.index]
    tr = (s["part"] == "train").to_numpy()
    # current arterial MAP, or the last cuff reading while the line is not reading (40% of points)
    a = X["art_mbp_last"].fillna(s["last_map"]).to_numpy()
    r = {}
    for h in HS:
        y = s[f"y_{h}"].to_numpy()
        m = tr & (y >= 0) & np.isfinite(a)
        lr = LogisticRegression().fit(-a[m].reshape(-1, 1), y[m])
        r[h] = lr.predict_proba(-np.nan_to_num(a[(s["part"] == "val").to_numpy()], nan=1e3).reshape(-1, 1))[:, 1]
    preds["rule_art"] = pd.DataFrame(r, index=v.index)
    for key, r in (("gbm", "cuff_a"), ("gbm_art", "cuff_ab")):
        preds[key] = gbm_npz(Path(f"results/models/seq_b_{r}"), SeqData(B / f"seq_{r}"))
    for key, exp in (("cnn", "noart_cuff"), ("cnn_art", "art_cuff")):
        fs = sorted(Path("results/models/cnn_art").glob(f"{exp}_s*_val.npz"))
        p = np.mean([np.load(f)["pv"] for f in fs], axis=0)
        keys = np.load(fs[0])["keys"]
        preds[key] = pd.DataFrame({300: p[:, 1], 600: p[:, 2]}, index=pd.MultiIndex.from_arrays([keys[:, 0].astype(int), keys[:, 1]], names=["caseid", "t"]))
    for key, r in (("gru", "cuff_a"), ("gru_art", "cuff_ab")):
        preds[key] = seeds_mean(Path(f"results/models/seq_b_{r}"), "gru_big_aux", SeqData(B / f"seq_{r}"))
    return v, preds


# ------------------------------------------------------------------ metrics

def thin(x, y, n=160):
    idx = np.unique(np.linspace(0, len(x) - 1, min(n, len(x))).round().astype(int))
    return [round(float(a), 4) for a in x[idx]], [round(float(b), 4) for b in y[idx]]


def metrics(y, p, case, gt75, post):
    out = {}
    fpr, tpr, _ = roc_curve(y, p)
    pr, rc, _ = precision_recall_curve(y, p)
    out["roc"] = dict(zip(("x", "y"), thin(fpr, tpr)))
    o = np.argsort(rc)
    out["pr"] = dict(zip(("x", "y"), thin(rc[o], pr[o])))
    out["auroc"], out["auprc"] = float(roc_auc_score(y, p)), float(average_precision_score(y, p))
    cases = np.unique(case)
    members = [np.flatnonzero(case == c) for c in cases]
    rng = np.random.default_rng(0)
    bs = {"auroc": [], "auprc": []}
    for _ in range(N_BOOT):
        sel = np.concatenate([members[i] for i in rng.integers(0, len(cases), len(cases))])
        if y[sel].min() == y[sel].max():
            continue
        bs["auroc"].append(roc_auc_score(y[sel], p[sel]))
        bs["auprc"].append(average_precision_score(y[sel], p[sel]))
    for k, v in bs.items():
        out[f"{k}_ci"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    # alarm at the threshold that flags 80% of events
    thr = np.sort(p[y == 1])[int(0.2 * (y == 1).sum())]
    al = p >= thr
    hours = len(y) * STEP_S / 3600
    tp, fp = int((al & (y == 1)).sum()), int((al & (y == 0)).sum())
    out["at80"] = {"ppv": tp / max(1, tp + fp), "spec": float(1 - fp / max(1, (y == 0).sum())),
                   "alarm_frac": float(al.mean()), "false_per_h": fp / hours}
    # calibration in ten bins of equal size
    o = np.argsort(p)
    out["calib"] = [[float(p[b].mean()), float(y[b].mean())] for b in np.array_split(o, 10)]
    for name, m in (("gt75", gt75), ("post", post), ("later", ~post)):
        out[f"auprc_{name}"] = float(average_precision_score(y[m], p[m]))
        out[f"auroc_{name}"] = float(roc_auc_score(y[m], p[m]))
        out[f"prev_{name}"] = float(y[m].mean())
    return out


def evaluate(v: pd.DataFrame, preds: dict) -> dict:
    keys = v.index
    for p in preds.values():
        keys = keys.intersection(p.index)
    res = {"n_points": {}, "patients": int(keys.get_level_values(0).nunique()), "models": {}}
    vv = v.loc[keys]
    for h in HS:
        y = vv[f"y_{h}"].to_numpy()
        m = y >= 0
        res["n_points"][h] = int(m.sum())
        res.setdefault("prevalence", {})[h] = float(y[m].mean())
        for name, p in preds.items():
            pp = p.loc[keys, h].to_numpy()
            res["models"].setdefault(name, {})[h] = metrics(y[m].astype(int), pp[m], keys.get_level_values(0).to_numpy()[m],
                                                           vv["last_map_gt75"].to_numpy()[m], vv["post_induction"].to_numpy()[m])
    return res


def gru_cost():
    d = SeqData(Path("data/models/seq"))
    net = build_model(CFG["gru_big_more"], d.X.shape[1], static_columns(d))
    net.load_state_dict(torch.load("results/models/seq/gru_big_more_s0.pt", map_location="cpu"))
    net.eval()
    torch.set_num_threads(1)
    x = torch.from_numpy(d.X[:240][None])
    with torch.no_grad():
        net(x)
        t0 = time.perf_counter()
        for _ in range(50):
            net(x)
    return {"params": int(sum(p.numel() for p in net.parameters())), "ms_2h_case": (time.perf_counter() - t0) / 50 * 1000}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    res = {"a": evaluate(*level_a())}
    print("a done", round(time.time() - t0), res["a"]["patients"], res["a"]["n_points"], flush=True)
    res["b"] = evaluate(*level_b())
    print("b done", round(time.time() - t0), res["b"]["patients"], res["b"]["n_points"], flush=True)
    res["gru_cost"] = gru_cost()
    a.out.write_text(json.dumps(res, separators=(",", ":"), default=float))
    for lev in ("a", "b"):
        for k, m in res[lev]["models"].items():
            print(lev, k, {h: (round(m[h]["auroc"], 3), round(m[h]["auprc"], 3), round(m[h]["at80"]["ppv"], 3), round(m[h]["auprc_gt75"], 3)) for h in HS})
    print(res["gru_cost"])


if __name__ == "__main__":
    main()
