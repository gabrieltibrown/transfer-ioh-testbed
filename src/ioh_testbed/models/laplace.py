"""Last-layer Bayesian GRU (Laplace approximation) for the K1 cuff label.

The trained cuff-only GRU (``gru_big_more``, level A plus the arterial cohort's
training patients) stays fixed. Only its last layer, 128 weights and a bias
per horizon, gets a posterior: a Gaussian centred on the trained weights with
covariance the inverse of

    H = tau * sum_i p_i (1 - p_i) phi_i phi_i^T + lambda * I

over the training points the GRU was trained on (labelled, valid), where
phi_i is the GRU state with a 1 appended. ``lambda`` is the prior precision;
``tau`` scales the evidence (1 = every 30 s moment counts as independent;
smaller = neighbouring moments of one patient are nearly duplicates).

A prediction's logit is then Gaussian with mean mu = w^T phi and variance
s^2 = phi^T H^-1 phi. The risk is the probit-approximated predictive
sigmoid(mu / sqrt(1 + pi s^2 / 8)), and the 90 % credible interval is
sigmoid(mu +- 1.645 s). (lambda, tau) are chosen by validation log loss.

Reported per horizon (5 and 10 min), on validation valid points:
AUPRC and log loss of the plain and the Laplace risk, the interval width,
how error grows with s, s by situation, and the agreement of s with the
spread of the three seeds (an ensemble's view of the same uncertainty).

    uv run ioh-laplace
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from ioh_testbed.models.seq import EXPERIMENTS, HK, SeqData, build_model, rows, static_columns

ROOT = Path("data/models/seq")
RUNS = Path("results/models/seq")
OUT = Path("results/models/laplace")
EXP = "gru_big_more"
H_USE = (300, 600)
LAMBDAS = (1e-2, 1e-1, 1.0, 10.0, 100.0)
TAUS = (1.0, 0.1, 0.01, 0.001)
Z90 = 1.645


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def features(model, d: SeqData, ids: list[int]) -> np.ndarray:
    """GRU state (after the dropout, i.e. what the last layer reads) at every
    step of the given cases, with a 1 appended for the bias."""
    g = model
    out = []
    model.eval()
    with torch.no_grad():
        for i in ids:
            x = torch.from_numpy(d.X[d.sl[i]][None])
            h, _ = g.rnn(g.inp(x))
            out.append(g.drop(h)[0].numpy())
    f = np.concatenate(out).astype(np.float64)
    return np.concatenate([f, np.ones((f.shape[0], 1))], axis=1)


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_seed(d: SeqData, seed: int, tr_ids, va_ids) -> dict:
    cfg = next(e for e in EXPERIMENTS if e["id"] == EXP)
    model = build_model(cfg, d.X.shape[1], static_columns(d))
    model.load_state_dict(torch.load(RUNS / f"{EXP}_s{seed}.pt"))
    w_all = np.concatenate([model.cls.weight.detach().numpy(), model.cls.bias.detach().numpy()[:, None]], axis=1)
    Ftr, Fva = features(model, d, tr_ids), features(model, d, va_ids)
    rtr, rva = rows(d, tr_ids), rows(d, va_ids)
    out = {}
    for h in H_USE:
        k = HK.index(h)
        w = w_all[k].astype(np.float64)
        mtr = d.V[rtr] & (d.Y[rtr, k] >= 0)
        mva = d.V[rva] & (d.Y[rva, k] >= 0)
        phi = Ftr[mtr]
        p = sigmoid(phi @ w)
        G = (phi * (p * (1 - p))[:, None]).T @ phi            # data term of the Hessian
        fv, yv = Fva[mva], d.Y[rva, k][mva]
        mu = fv @ w
        best = None
        grid = []
        for tau in TAUS:
            for lam in LAMBDAS:
                Sigma = np.linalg.inv(tau * G + lam * np.eye(G.shape[0]))
                s = np.sqrt(np.einsum("ij,jk,ik->i", fv, Sigma, fv))
                pl = sigmoid(mu / np.sqrt(1 + np.pi * s ** 2 / 8))
                ll = logloss(yv, pl)
                grid.append({"tau": tau, "lambda": lam, "val_logloss": ll, "median_s": float(np.median(s))})
                if best is None or ll < best[0]:
                    best = (ll, tau, lam, s, pl, Sigma)
        # also the textbook setting (tau = 1) with its best lambda, for the write-up
        out[h] = {"mu": mu, "s": best[3], "p_laplace": best[4], "y": yv, "rows": rva[mva], "tau": best[1],
                  "lambda": best[2], "w": w, "Sigma": best[5], "grid": grid, "n_train_points": int(mtr.sum())}
    return out


def evaluate(d: SeqData, per_seed: dict, va_ids) -> dict:
    hrs_col = d.names.index("hours_since_intubation")
    res = {}
    for h in H_USE:
        k = HK.index(h)
        s0 = per_seed[0][h]
        y, r = s0["y"], s0["rows"]
        post = (d.X[r, hrs_col] * d.sd[hrs_col] + d.mu[hrs_col]) < 0.25
        gt75 = d.G[r]
        r_h = {"n_points": int(len(y)), "prevalence": float(y.mean()), "seeds": {}}
        mus = np.stack([per_seed[sd][h]["mu"] for sd in per_seed])
        ss = np.stack([per_seed[sd][h]["s"] for sd in per_seed])
        for sd in per_seed:
            e = per_seed[sd][h]
            pp, pl = sigmoid(e["mu"]), e["p_laplace"]
            lo, hi = sigmoid(e["mu"] - Z90 * e["s"]), sigmoid(e["mu"] + Z90 * e["s"])
            q = np.quantile(e["s"], [0.2, 0.4, 0.6, 0.8])
            b = np.digitize(e["s"], q)
            by_s = []
            for g in range(5):
                m = b == g
                by_s.append({"s_median": float(np.median(e["s"][m])), "prevalence": float(y[m].mean()),
                             "mean_risk": float(pp[m].mean()), "brier": float(np.mean((pp[m] - y[m]) ** 2)),
                             "auroc": float(roc_auc_score(y[m], pp[m])) if 0 < y[m].mean() < 1 else None})
            r_h["seeds"][sd] = {
                "tau": e["tau"], "lambda": e["lambda"], "n_train_points": e["n_train_points"],
                "auprc_plain": float(average_precision_score(y, pp)), "auprc_laplace": float(average_precision_score(y, pl)),
                "logloss_plain": logloss(y, pp), "logloss_laplace": logloss(y, pl),
                "interval90_width_median": float(np.median(hi - lo)),
                "interval90_width_p90": float(np.quantile(hi - lo, 0.9)),
                "s_median": float(np.median(e["s"])),
                "s_by_situation": {"first_15_min": float(np.median(e["s"][post])), "later": float(np.median(e["s"][~post])),
                                   "map_gt75": float(np.median(e["s"][gt75])), "map_65_75": float(np.median(e["s"][~gt75]))},
                "by_s_quintile": by_s, "grid": e["grid"]}
        spread = mus.std(axis=0)
        r_h["ensemble"] = {
            "auprc_mean_of_seeds": float(average_precision_score(y, sigmoid(mus).mean(axis=0))),
            "logit_spread_median": float(np.median(spread)),
            "laplace_s_median_mean_seeds": float(np.median(ss.mean(axis=0))),
            "spearman_s_vs_spread": float(pd_spearman(ss.mean(axis=0), spread))}
        res[h] = r_h
    return res


def pd_spearman(a, b) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ioh-laplace", description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    t0 = time.time()
    cfg = next(e for e in EXPERIMENTS if e["id"] == EXP)
    d = SeqData(args.root, Path(cfg["extra"]))
    tr, va = d.ids("train"), d.ids("val")
    per_seed = {}
    for seed in (0, 1, 2):
        print(f"seed {seed} ...", flush=True)
        per_seed[seed] = fit_seed(d, seed, tr, va)
    res = evaluate(d, per_seed, va)
    from ioh_testbed.benchmark.stamp import git_provenance
    res = {"exp": EXP, "runs": str(RUNS), "data": str(args.root), "extra": cfg["extra"],
           "git": git_provenance()["commit"], "seconds": time.time() - t0, "horizons": res}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "laplace.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    np.savez(args.out / "val_outputs.npz", **{f"{k}_{h}_s{sd}": per_seed[sd][h][k] for sd in per_seed for h in H_USE
                                              for k in ("mu", "s", "p_laplace", "y", "rows")})
    np.savez(args.out / "posterior.npz", **{f"{k}_{h}_s{sd}": per_seed[sd][h][k] for sd in per_seed for h in H_USE
                                            for k in ("w", "Sigma")})
    for h in H_USE:
        for sd, e in res["horizons"][h]["seeds"].items():
            print(f"{h // 60} min s{sd}: tau {e['tau']} lambda {e['lambda']}  AUPRC {e['auprc_plain']:.3f} -> "
                  f"{e['auprc_laplace']:.3f}  logloss {e['logloss_plain']:.4f} -> {e['logloss_laplace']:.4f}  "
                  f"90% width median {e['interval90_width_median']:.3f} p90 {e['interval90_width_p90']:.3f}  "
                  f"s {e['s_by_situation']}")
        print(f"   ensemble {res['horizons'][h]['ensemble']}")
    print(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
