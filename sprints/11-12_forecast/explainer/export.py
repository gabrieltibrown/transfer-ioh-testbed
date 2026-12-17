"""Data for the forecast and uncertainty explainer page.

One arterial-cohort validation case over its whole anaesthetic (every 30 s
step), and the validation summaries behind the performance view. All model
outputs are real validation predictions:

- arterial MAP fans: persistence, straight-line trend (both with training
  residual quantiles) and the direct-head forecast GRU (3 seeds averaged)
- hypotension risk: from the fan, and from the risk-only arterial GRU
- cuff-only GRU with its last-layer Laplace posterior (per seed), and the
  three seeds side by side

    uv run python sprints/11-12_forecast/explainer/export.py --case 5252 --t 5400 --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from ioh_testbed.models import forecast as F
from ioh_testbed.models import laplace as LP
from ioh_testbed.models.labels import clean_readings
from ioh_testbed.models.seq import EXPERIMENTS, HK, SeqData, build_model, rows, static_columns

FC = Path("results/models/forecast")
ARTGRU = Path("results/models/seq_b_art_ab")
LAP = Path("results/models/laplace")
CUFF_B = Path("data/models_b/seq_cuff_a")
H_USE = (300, 600)
R = lambda a, n=1: np.round(np.asarray(a, float), n)  # noqa: E731


def lst(a, n=1):
    a = R(a, n)
    return [None if not np.isfinite(v) else float(v) for v in a.ravel()] if a.ndim == 1 else \
        [lst(x, n) for x in a]


def boot_auprc(y, p, case_of, n=200, seed=0):
    rng = np.random.default_rng(seed)
    cs = np.unique(case_of)
    mem = [np.flatnonzero(case_of == c) for c in cs]
    v = []
    for _ in range(n):
        sel = np.concatenate([mem[i] for i in rng.integers(0, len(cs), len(cs))])
        if y[sel].max() > 0:
            v.append(average_precision_score(y[sel], p[sel]))
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--case", type=int, default=5252)
    ap.add_argument("--t", type=int, default=5400, help="moment the page opens at, s")
    args = ap.parse_args()
    CASE = args.case
    args.out.mkdir(parents=True, exist_ok=True)

    # ---------------- arterial cohort: fans and risks
    d = F.FcData(F.ROOT)
    va = rows(d, d.ids("val"))
    pos = {r: i for i, r in enumerate(va)}
    ci = next(i for i, c in enumerate(d.cases) if c["caseid"] == CASE)
    cr = np.arange(d.sl[ci].start, d.sl[ci].stop)
    ci_va = np.array([pos[r] for r in cr])
    q_all = np.mean([np.load(f).astype(np.float32) for f in sorted(FC.glob("fc_direct_s*_val.npy"))], axis=0)
    art_all = np.mean([np.load(f) for f in sorted(ARTGRU.glob("gru_big_aux_s*_val.npy"))], axis=0)
    tr = F.eval_rows(d, "train")
    pers = lambda r: np.repeat(d.now[r][:, None], F.N_AHEAD, axis=1)  # noqa: E731
    fans_case = {"fc": q_all[ci_va],
                 "persistence": F.fan_from_residuals(pers(tr), d.F[tr], pers(cr)),
                 "trend": F.fan_from_residuals(F.trend_point(d, tr), d.F[tr], F.trend_point(d, cr))}
    steps = 30.0 * np.arange(1, len(cr) + 1)

    with np.load(Path("data/models_b") / f"{CASE}.npz") as z:
        rd = clean_readings(z["nibp_t"], z["nibp_sbp"], z["nibp_dbp"], z["nibp_map"])
    meta = json.loads((F.ROOT / "steps.json").read_text())
    st = {n: float(d.X[cr[0], j] * d.sd[j] + d.mu[j]) for j, n in enumerate(meta["names"])
          if n in ("age", "sex", "bmi", "asa")}
    import pandas as pd
    s_art = pd.read_parquet("data/models_b/samples_art.parquet")
    t_int = float(s_art.loc[s_art.caseid == CASE, "t_intubation"].iloc[0])

    case = {"caseid": CASE, "t_default": args.t, "t": lst(steps, 0), "t_intubation": round(t_int), "static": {k: round(v, 1) for k, v in st.items()},
            "art": lst(d.now[cr]), "cuff": {"t": lst(rd.t, 0), "map": lst(rd.map, 0), "sbp": lst(rd.sbp, 0), "dbp": lst(rd.dbp, 0)},
            "y_art": d.Y[cr][:, [HK.index(h) for h in H_USE]].astype(int).tolist(), "valid_art": d.V[cr].astype(int).tolist(),
            "fans": {k: lst(v[:, :, 1:6]) for k, v in fans_case.items()},
            "risk_fan": lst(F.risk_from_fan(fans_case["fc"])[:, [HK.index(h) for h in H_USE]], 3),
            "risk_art_gru": lst(art_all[ci_va][:, [HK.index(h) for h in H_USE]], 3)}

    # ---------------- cuff-only GRU + Laplace on the same case
    cfg = next(e for e in EXPERIMENTS if e["id"] == LP.EXP)
    dA = SeqData(LP.ROOT, Path(cfg["extra"]))
    zb = np.load(CUFF_B / "steps.npz")
    mb = json.loads((CUFF_B / "steps.json").read_text())
    off = np.concatenate([[0], np.cumsum([c["n"] for c in mb["cases"]])])
    bi = next(i for i, c in enumerate(mb["cases"]) if c["caseid"] == CASE)
    xr = zb["X"][off[bi]:off[bi + 1]]
    xb = torch.from_numpy(dA.transform(xr)[None])
    post = np.load(LAP / "posterior.npz")
    lap = {}
    for seed in (0, 1, 2):
        model = build_model(cfg, dA.X.shape[1], static_columns(dA))
        model.load_state_dict(torch.load(LP.RUNS / f"{LP.EXP}_s{seed}.pt"))
        model.eval()
        with torch.no_grad():
            h, _ = model.rnn(model.inp(xb))
            phi = np.concatenate([h[0].numpy().astype(np.float64), np.ones((h.shape[1], 1))], axis=1)
        for hz in H_USE:
            w, S = post[f"w_{hz}_s{seed}"], post[f"Sigma_{hz}_s{seed}"]
            mu = phi @ w
            s = np.sqrt(np.einsum("ij,jk,ik->i", phi, S, phi))
            lap.setdefault(str(hz), {})[seed] = {"plain": lst(LP.sigmoid(mu), 3),
                                                  "lo": lst(LP.sigmoid(mu - LP.Z90 * s), 3),
                                                  "hi": lst(LP.sigmoid(mu + LP.Z90 * s), 3),
                                                  "laplace": lst(LP.sigmoid(mu / np.sqrt(1 + np.pi * s ** 2 / 8)), 3)}
    case["bayes"] = lap
    case["y_cuff"] = zb["Y"][off[bi]:off[bi + 1]][:, [HK.index(h) for h in H_USE]].astype(int).tolist()
    case["valid_cuff"] = zb["V"][off[bi]:off[bi + 1]].astype(int).tolist()
    (args.out / "case.json").write_text(json.dumps(case, separators=(",", ":")))

    # ---------------- performance: forecasts
    ev = F.eval_rows(d, "val")
    ev_va = np.array([pos[r] for r in ev])
    case_of = np.repeat(np.arange(len(d.cases)), [c["n"] for c in d.cases])[ev]
    fans = {"fc": q_all[ev_va], "persistence": F.fan_from_residuals(pers(tr), d.F[tr], pers(ev)),
            "trend": F.fan_from_residuals(F.trend_point(d, tr), d.F[tr], F.trend_point(d, ev))}
    y = d.F[ev]
    perf = {"forecast": {"n_points": int(len(ev)), "patients": int(len(np.unique(case_of))), "models": {}},
            "risk": {}, "bayes": {}}
    for k, q in fans.items():
        med, lo, hi = q[..., 3], q[..., 1], q[..., 5]
        by = {"mae": [], "cover": [], "width": [], "below": []}
        for j in range(F.N_AHEAD):
            m = np.isfinite(y[:, j]) & np.isfinite(med[:, j])
            by["mae"].append(float(np.median(np.abs(med[m, j] - y[m, j]))))
            by["cover"].append(float(((y[m, j] >= lo[m, j]) & (y[m, j] <= hi[m, j])).mean()))
            by["below"].append(float((y[m, j] < lo[m, j]).mean()))
            by["width"].append(float(np.median(hi[m, j] - lo[m, j])))
        drop = {}
        for hz in H_USE:
            j, kk = int(hz // 30) - 1, HK.index(hz)
            for name, sel in (("drop", d.Y[ev][:, kk] == 1), ("stable", d.Y[ev][:, kk] == 0)):
                m = sel & np.isfinite(y[:, j]) & np.isfinite(med[:, j])
                drop[f"{name}_{hz}"] = {"cover": float(((y[m, j] >= lo[m, j]) & (y[m, j] <= hi[m, j])).mean()),
                                        "below": float((y[m, j] < lo[m, j]).mean()), "n": int(m.sum())}
        perf["forecast"]["models"][k] = {**{a: R(b, 3).tolist() for a, b in by.items()}, "drop": drop}
    yl = d.Y[ev]
    for hz in H_USE:
        kk = HK.index(hz)
        risks = {"fc": F.risk_from_fan(fans["fc"])[:, kk], "persistence": F.risk_from_fan(np.nan_to_num(fans["persistence"], nan=200))[:, kk],
                 "art_gru": art_all[ev_va][:, kk]}
        m = yl[:, kk] >= 0
        perf["risk"][hz] = {"prevalence": float(yl[m, kk].mean()), "n": int(m.sum()),
                            **{k: {"auprc": round(float(average_precision_score(yl[m, kk], p[m])), 3),
                                   "ci": boot_auprc(yl[m, kk], p[m], case_of[m])} for k, p in risks.items()}}
    cmp = json.loads((FC / "compare.jsonl").read_text().splitlines()[-1])
    perf["risk"]["diff_fc_minus_art_gru"] = cmp["fan_minus_ref"]

    # ---------------- performance: Bayesian last layer
    lj = json.loads((LAP / "laplace.json").read_text())
    vo = np.load(LAP / "val_outputs.npz")
    rng = np.random.default_rng(0)
    for hz in H_USE:
        hh = lj["horizons"][str(hz)]
        mus = np.stack([vo[f"mu_{hz}_s{s}"] for s in (0, 1, 2)])
        ss = np.stack([vo[f"s_{hz}_s{s}"] for s in (0, 1, 2)])
        width = LP.sigmoid(mus[0] + LP.Z90 * ss[0]) - LP.sigmoid(mus[0] - LP.Z90 * ss[0])
        p_ens = LP.sigmoid(mus)
        spread = p_ens.max(axis=0) - p_ens.min(axis=0)
        pick = rng.choice(mus.shape[1], 1500, replace=False)
        perf["bayes"][hz] = {
            "n": hh["n_points"], "prevalence": hh["prevalence"],
            "seeds": {s: {k: e[k] for k in ("auprc_plain", "auprc_laplace", "logloss_plain", "logloss_laplace", "tau",
                                            "lambda", "interval90_width_median", "interval90_width_p90")}
                      for s, e in hh["seeds"].items()},
            "quintiles": hh["seeds"]["0"]["by_s_quintile"],
            "width_hist": np.histogram(width, bins=np.linspace(0, 0.5, 26))[0].tolist(),
            "width_median": float(np.median(width)), "spread_median": float(np.median(spread)),
            "scatter": {"width": lst(width[pick], 4), "spread": lst(spread[pick], 4)},
            "spearman": hh["ensemble"]["spearman_s_vs_spread"]}
    perf["provenance"] = {"forecast": cmp["git"], "laplace": lj["git"]}
    (args.out / "perf.json").write_text(json.dumps(perf, separators=(",", ":"), default=float))
    print("case steps", len(cr), "risk_fan>0.3 steps",
          [int(steps[i]) for i in np.flatnonzero(np.array(case["risk_fan"])[:, 0] > 0.3)][:20])
    print("art label 1 at 5 min:", [int(steps[i]) for i in np.flatnonzero(d.Y[cr][:, HK.index(300)] == 1)][:30])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
