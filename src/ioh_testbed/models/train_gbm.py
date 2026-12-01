"""Tier 2: gradient boosting on level-A features, one model per horizon.

Trains ``HistGradientBoostingClassifier`` on the training patients, picks a
small set of settings by validation AUPRC, and scores the chosen model once
on the test patients with the same report card as tier 1. Its probabilities
are reported as they come (no recalibration). Permutation importance on the
validation patients shows which inputs matter.

    uv run ioh-tier2      # writes sprints/07-08_models/results/tier2.json and the models
"""

from __future__ import annotations

import argparse
import itertools
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

from ioh_testbed.benchmark.stamp import file_digest, git_provenance
from ioh_testbed.models.baselines import load_frame
from ioh_testbed.models.evaluate import evaluate_scores
from ioh_testbed.models.features import NUMERIC_LABELS, case_features
from ioh_testbed.models.labels import HORIZONS_S

GRID = {"learning_rate": (0.05, 0.1), "max_leaf_nodes": (15, 31), "max_iter": (200, 400)}
FIXED = {"min_samples_leaf": 100, "l2_regularization": 1.0, "random_state": 0}


def build_features(data: Path, s: pd.DataFrame, readings, cache: Path | None) -> pd.DataFrame:
    if cache is not None and cache.exists():
        return pd.read_parquet(cache)
    index = {c["caseid"]: c for c in json.loads((data / "index.json").read_text())["cases"]}
    parts = []
    for caseid, g in s.groupby("caseid"):
        with np.load(data / f"{caseid}.npz") as z:
            nums = {lb: (z[f"num__{lb}_t"], z[f"num__{lb}_v"]) for lb in NUMERIC_LABELS if f"num__{lb}_t" in z.files}
        f = case_features(g["t"].to_numpy(), readings[int(caseid)], nums, index[int(caseid)],
                          float(g["t_intubation"].iloc[0]))
        f.index = g.index
        parts.append(f)
    feats = pd.concat(parts)
    if cache is not None:
        feats.to_parquet(cache)
    return feats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ioh-tier2", description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=Path("data/models"))
    ap.add_argument("--samples", type=Path, default=Path("data/models/samples.parquet"))
    ap.add_argument("--split", type=Path, default=Path("sprints/07-08_models/split.json"))
    ap.add_argument("--out", type=Path, default=Path("sprints/07-08_models/results/tier2.json"))
    ap.add_argument("--models", type=Path, default=Path("sprints/07-08_models/models"))
    ap.add_argument("--cache", type=Path, default=Path("data/models/features_tier2.parquet"))
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--drop", default="", help="comma-separated features to leave out (ablation)")
    ap.add_argument("--name", default="gbm", help="model name in results and model files")
    args = ap.parse_args(argv)

    t0 = time.time()
    s, readings, events = load_frame(args.data, args.samples, args.split)
    X = build_features(args.data, s, readings, args.cache)
    drop = [c for c in args.drop.split(",") if c]
    unknown = set(drop) - set(X.columns)
    if unknown:
        raise SystemExit(f"unknown features to drop: {sorted(unknown)}")
    X = X.drop(columns=drop)
    cols = list(X.columns)
    print(f"features: {len(cols)} columns, {len(X)} rows ({time.time() - t0:.0f} s)")

    frame = s.copy()
    results = {"git": git_provenance(), "split": file_digest(args.split),
               "config": {"grid": GRID, "fixed": FIXED, "features": cols, "dropped": drop, "n_boot": args.n_boot,
                          "selection": "validation AUPRC", "calibration": "none (model probabilities)",
                          "operating_point": "80% of positive val points flagged"},
               "selection": {}, "importance": {}, "timing": {}, "models": {}}
    args.models.mkdir(parents=True, exist_ok=True)
    for h in HORIZONS_S:
        hk = int(h)
        y = s[f"y_{hk}"]
        tr = (s["part"] == "train") & (y != -1)
        va = (s["part"] == "val") & (y != -1)
        trials = []
        for lr, leaves, iters in itertools.product(*GRID.values()):
            m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, max_iter=iters, **FIXED)
            t1 = time.time()
            m.fit(X[tr], y[tr])
            ap_val = average_precision_score(y[va], m.predict_proba(X[va])[:, 1])
            trials.append({"learning_rate": lr, "max_leaf_nodes": leaves, "max_iter": iters,
                           "val_auprc": float(ap_val), "fit_s": time.time() - t1, "model": m})
            print(f"  h{hk} lr={lr} leaves={leaves} iters={iters}: val AUPRC {ap_val:.3f} ({time.time() - t1:.0f} s)")
        best = max(trials, key=lambda r: r["val_auprc"])
        model = best["model"]
        results["selection"][f"h{hk}"] = [{k: v for k, v in r.items() if k != "model"} for r in trials]
        prob = model.predict_proba(X)[:, 1]
        frame[f"score_{hk}"] = prob
        frame[f"prob_{hk}"] = prob
        # single-row latency, the shape the model server will see
        row = X.iloc[[0]]
        model.predict_proba(row)
        lat = []
        for _ in range(200):
            t1 = time.perf_counter()
            model.predict_proba(row)
            lat.append(time.perf_counter() - t1)
        path = args.models / f"{args.name}_h{hk}.pkl"
        path.write_bytes(pickle.dumps({"model": model, "features": cols, "horizon_s": h}))
        results["timing"][f"h{hk}"] = {"fit_s": best["fit_s"], "predict_one_ms_p50": float(np.median(lat) * 1000),
                                       "predict_one_ms_p99": float(np.percentile(lat, 99) * 1000),
                                       "model_bytes": path.stat().st_size}
        if hk == 300:
            sub = X[va].sample(n=min(10000, int(va.sum())), random_state=0)
            pi = permutation_importance(model, sub, y[sub.index], scoring="average_precision",
                                        n_repeats=3, random_state=0)
            order = np.argsort(pi.importances_mean)[::-1][:20]
            results["importance"]["h300"] = [{"feature": cols[i], "auprc_drop": float(pi.importances_mean[i])}
                                             for i in order]
    results["models"][args.name] = evaluate_scores(frame, events, HORIZONS_S, n_boot=args.n_boot,
                                               needs_calibration=False)
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    from ioh_testbed.models.baselines import summary
    print(summary(results))
    print("top inputs (h300, AUPRC drop when shuffled):")
    for r in results["importance"].get("h300", [])[:12]:
        print(f"  {r['feature']:24} {r['auprc_drop']:.4f}")
    print(json.dumps(results["timing"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
