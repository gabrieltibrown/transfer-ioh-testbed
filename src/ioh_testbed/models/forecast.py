"""Forecast the arterial MAP over the next 10 minutes, as a fan chart.

Arterial-line cohort only (level B, arterial inputs). At every 30 s step t
the target is the pressure the arterial labels use (median cleaned MAP over
the minute before u) at u = t + 30 s, t + 60 s, ..., t + 600 s: 20 future
steps. Steps whose pressure is undefined (flush, disconnection) are left out
of the loss and the metrics, never filled in.

The model is the arterial GRU with one more output layer (a "direct head"):
from the GRU state at t it gives quantiles 5/10/25/50/75/90/95 % of all 20
future steps at once. It keeps the hypotension risk output and trains on
both (pinball loss plus the usual cross-entropy).

Baselines, with fans from training-set residual quantiles per horizon:
- persistence: MAP stays at its current value
- trend: straight line through the last 5 minutes of 30 s pressures

Metrics on validation patients' labelled grid points that are valid (pressure
now >= 65): per horizon, median absolute error, pinball loss, how often the
truth falls inside the 10-90 % band and how wide it is. The fan also gives a
hypotension risk (largest probability of MAP < 65 at a check from t + 60 s
to t + h, read off the quantiles), scored by AUPRC against the arterial
labels next to the GRU's own risk output.

    uv run ioh-forecast targets
    uv run ioh-forecast baselines
    uv run ioh-forecast run --only fc_direct
    uv run ioh-forecast summary
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ioh_testbed.models.labels_art import THRESHOLD, clean_art, pressure_at
from ioh_testbed.models.seq import HK, STEP_S, GRUNet, SeqData, _aps, rows, static_columns

N_AHEAD = 20                                   # 30 s steps -> 10 min
AHEAD_S = STEP_S * np.arange(1, N_AHEAD + 1)
QS = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95], np.float32)
MU, SD = 80.0, 15.0                            # target scaling, as the auxiliary targets in seq.py
ROOT = Path("data/models_b/seq_art_ab")
OUT = Path("results/models/forecast")
TREND_STEPS = 10                               # 5 minutes of history for the straight line


# ------------------------------------------------------------------ targets

def case_targets(z, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """(now, future): pressure at each step and at the 20 steps after it."""
    steps = STEP_S * np.arange(1, n_steps + 1)
    if "num__ART_MBP_t" not in z.files:
        return np.full(n_steps, np.nan, np.float32), np.full((n_steps, N_AHEAD), np.nan, np.float32)
    sbp = z["num__ART_SBP_v"] if "num__ART_SBP_v" in z.files and z["num__ART_SBP_t"].size == z["num__ART_MBP_t"].size else None
    dbp = z["num__ART_DBP_v"] if "num__ART_DBP_v" in z.files and z["num__ART_DBP_t"].size == z["num__ART_MBP_t"].size else None
    t, v = clean_art(z["num__ART_MBP_t"], z["num__ART_MBP_v"], sbp, dbp)
    now = pressure_at(t, v, steps)
    fut = pressure_at(t, v, (steps[:, None] + AHEAD_S[None]).ravel()).reshape(n_steps, N_AHEAD)
    return now.astype(np.float32), fut.astype(np.float32)


def targets(root: Path, data: Path) -> None:
    meta = json.loads((root / "steps.json").read_text())
    now, fut = [], []
    t0 = time.time()
    for c in meta["cases"]:
        with np.load(data / f"{c['caseid']}.npz") as z:
            a, b = case_targets(z, c["n"])
        now.append(a)
        fut.append(b)
    now, fut = np.concatenate(now), np.concatenate(fut)
    np.savez(root / "forecast.npz", now=now, future=fut)
    print(f"targets for {len(meta['cases'])} cases, {now.size} steps; defined now {np.isfinite(now).mean():.1%}, "
          f"future {np.isfinite(fut).mean():.1%} ({time.time() - t0:.0f} s)")


class FcData(SeqData):
    def __init__(self, root: Path):
        super().__init__(root)
        z = np.load(root / "forecast.npz")
        self.now, self.F = z["now"], z["future"]
        self.Fn = ((self.F - MU) / SD).astype(np.float32)


def eval_rows(d: FcData, part: str = "val") -> np.ndarray:
    """Labelled, valid grid points (pressure now >= 65) of one split."""
    r = rows(d, d.ids(part))
    return r[d.V[r] & (d.Y[r] >= 0).any(axis=1)]


# ------------------------------------------------------------------ metrics

def pinball(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean pinball loss per horizon (mmHg); q (n, H, Q), y (n, H)."""
    e = y[..., None] - q
    loss = np.maximum(QS * e, (QS - 1) * e).mean(axis=-1)
    loss[~np.isfinite(y)] = np.nan
    return np.nanmean(loss, axis=0)


def risk_from_fan(q: np.ndarray) -> np.ndarray:
    """P(MAP < 65) at each future step, linear between the quantiles and with
    exponential tails beyond 5 % and 95 % (so far-off risks still rank); then
    the largest over the checks from t + 60 s to t + h, as the arterial labels
    look. Returns (n, len(HK))."""
    qs = np.sort(q, axis=-1)
    x = THRESHOLD
    j = (qs < x).sum(axis=-1)                                   # quantiles below the threshold
    p = np.empty(qs.shape[:-1], np.float64)
    lo, hi = j == 0, j == len(QS)
    s_lo = np.maximum(qs[..., 1] - qs[..., 0], 0.5) / np.log(2)
    p[lo] = QS[0] * np.exp(-(qs[..., 0][lo] - x) / s_lo[lo])
    s_hi = np.maximum(qs[..., -1] - qs[..., -2], 0.5) / np.log(2)
    p[hi] = 1 - (1 - QS[-1]) * np.exp(-(x - qs[..., -1][hi]) / s_hi[hi])
    mid = ~(lo | hi)
    jm = j[mid]
    a = np.take_along_axis(qs[mid], (jm - 1)[:, None], -1)[:, 0]
    b = np.take_along_axis(qs[mid], jm[:, None], -1)[:, 0]
    w = (x - a) / np.maximum(b - a, 1e-6)
    p[mid] = QS[jm - 1] + w * (QS[jm] - QS[jm - 1])
    out = np.zeros((q.shape[0], len(HK)), np.float32)
    for k, h in enumerate(HK):
        out[:, k] = p[:, 1:int(h // STEP_S)].max(axis=1)
    return out


def score(d: FcData, r: np.ndarray, q: np.ndarray, risk: np.ndarray | None = None) -> dict:
    """q in mmHg, (len(r), 20, 7). Horizons reported at 1, 2.5, 5 and 10 min."""
    y = d.F[r]
    med = q[..., QS == 0.5][..., 0]
    lo, hi = q[..., QS == 0.10][..., 0], q[..., QS == 0.90][..., 0]
    ok = np.isfinite(y)
    pick = {60: 1, 150: 4, 300: 9, 600: 19}
    out = {"n_points": int(len(r)), "pinball": {}, "mae": {}, "cover80": {}, "width80": {}}
    pb = pinball(q, y)
    for s, j in pick.items():
        m = ok[:, j]
        out["pinball"][s] = float(pb[j])
        out["mae"][s] = float(np.median(np.abs(med[m, j] - y[m, j])))
        out["cover80"][s] = float(((y[m, j] >= lo[m, j]) & (y[m, j] <= hi[m, j])).mean())
        out["width80"][s] = float(np.median(hi[m, j] - lo[m, j]))
    # where it matters: moments before a drop (label 1 at that horizon) vs
    # the rest; "below" = truth under the 10 % line, i.e. the fan missed low
    out["before_drop"] = {}
    for s, k in ((300, HK.index(300)), (600, HK.index(600))):
        j = pick[s]
        for name, sel in (("drop", d.Y[r][:, k] == 1), ("stable", d.Y[r][:, k] == 0)):
            m = ok[:, j] & sel
            out["before_drop"][f"{name}_{s}"] = {
                "n": int(m.sum()),
                "cover80": float(((y[m, j] >= lo[m, j]) & (y[m, j] <= hi[m, j])).mean()),
                "below10": float((y[m, j] < lo[m, j]).mean()),
                "width80": float(np.median(hi[m, j] - lo[m, j]))}
    out["pinball_mean"] = float(np.nanmean(pb))
    p = risk_from_fan(q) if risk is None else risk
    out["auprc_fan"] = _aps(d.Y[r], p, np.ones(len(r), bool))
    return out


# ------------------------------------------------------------------ baselines

def trend_point(d: FcData, r: np.ndarray) -> np.ndarray:
    """Straight line through the last 10 step pressures (or persistence when
    fewer than 3 are defined), extrapolated 1..20 steps."""
    out = np.empty((len(r), N_AHEAD), np.float32)
    case_start = np.empty(len(d.now), np.int64)
    for s in d.sl:
        case_start[s] = s.start
    x = np.arange(-TREND_STEPS + 1, 1, dtype=float)
    for i, row in enumerate(r):
        a = max(case_start[row], row - TREND_STEPS + 1)
        yy = d.now[a:row + 1].astype(float)
        xx = x[TREND_STEPS - yy.size:]
        m = np.isfinite(yy)
        if m.sum() >= 3:
            b, c = np.polyfit(xx[m], yy[m], 1)
            b = np.clip(b, -3.0, 3.0)                  # mmHg per 30 s, keeps the line sane
            out[i] = c + b * np.arange(1, N_AHEAD + 1)
        else:
            out[i] = d.now[row]
    return out


def fan_from_residuals(point_tr, y_tr, point_va) -> np.ndarray:
    """Quantiles = point forecast + training residual quantiles per horizon."""
    res = y_tr - point_tr
    rq = np.stack([np.nanquantile(res[:, j], QS) for j in range(N_AHEAD)])   # (20, 7)
    return point_va[..., None] + rq[None]


def baselines(d: FcData) -> dict:
    tr, va = eval_rows(d, "train"), eval_rows(d, "val")
    res = {}
    for name, fn in (("persistence", lambda r: np.repeat(d.now[r][:, None], N_AHEAD, axis=1)),
                     ("trend", lambda r: trend_point(d, r))):
        q = fan_from_residuals(fn(tr), d.F[tr], fn(va))
        res[name] = score(d, va, q)
    return res


# ------------------------------------------------------------------ model

class FanGRU(nn.Module):
    """The arterial GRU plus a direct head: all 20 future steps x 7 quantiles
    from the state at t. Quantiles are built as the median plus cumulative
    positive gaps, so they never cross."""

    def __init__(self, n_in: int, hidden: int, layers: int, dropout: float, static: list[int]):
        super().__init__()
        self.gru = GRUNet(n_in, hidden, layers, dropout, static=static)
        self.mid = int(np.flatnonzero(QS == 0.5)[0])
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, N_AHEAD * len(QS)))

    def forward(self, x):
        g = self.gru
        h, _ = g.rnn(g.inp(x))
        h = g.drop(h)
        raw = self.head(h).view(*h.shape[:2], N_AHEAD, len(QS))
        med = raw[..., self.mid:self.mid + 1]
        gaps = nn.functional.softplus(raw) + 1e-3
        up = med + torch.cumsum(gaps[..., self.mid + 1:], dim=-1)
        down = med - torch.flip(torch.cumsum(torch.flip(gaps[..., :self.mid], [-1]), dim=-1), [-1])
        return g.cls(h), torch.cat([down, med, up], dim=-1)


def pinball_t(q, y, qs):
    e = y.unsqueeze(-1) - q
    return torch.maximum(qs * e, (qs - 1) * e).mean(-1)


def predict_fan(model, d: FcData, ids: list[int], device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    P, Q = [], []
    with torch.no_grad():
        for i in ids:
            logit, q = model(torch.from_numpy(d.X[d.sl[i]][None]).to(device))
            P.append(torch.sigmoid(logit)[0].cpu().numpy())
            Q.append(q[0].cpu().numpy() * SD + MU)
    return np.concatenate(P), np.concatenate(Q)


def train(d: FcData, cfg: dict, seed: int, device) -> tuple[dict, dict, np.ndarray]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va = d.ids("train"), d.ids("val")
    model = FanGRU(d.X.shape[1], cfg.get("hidden", 128), cfg.get("layers", 2), cfg.get("dropout", 0.2),
                   static_columns(d)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("wd", 1e-3))
    lam, bs, qs = cfg.get("cls", 0.2), cfg.get("batch", 8), torch.tensor(QS, device=device)
    vr_all, ev = rows(d, va), eval_rows(d, "val")
    pos = {r: i for i, r in enumerate(vr_all)}
    ev_idx = np.array([pos[r] for r in ev])

    def batch(ids):
        L = max(d.sl[i].stop - d.sl[i].start for i in ids)
        x = np.zeros((len(ids), L, d.X.shape[1]), np.float32)
        y = np.full((len(ids), L, len(HK)), -1.0, np.float32)
        f = np.full((len(ids), L, N_AHEAD), np.nan, np.float32)
        for j, i in enumerate(ids):
            s = d.sl[i]
            n = s.stop - s.start
            x[j, :n], y[j, :n], f[j, :n] = d.X[s], d.Y[s], d.Fn[s]
            # forecast loss on steps after intubation-era grid starts (labelled at any horizon)
            f[j, :n][(d.Y[s] < 0).all(axis=1)] = np.nan
        return [torch.from_numpy(a).to(device) for a in (x, y, f)]

    best, best_state, wait, hist = np.inf, None, 0, []
    t0 = time.time()
    for ep in range(cfg.get("epochs", 60)):
        model.train()
        order = rng.permutation(len(tr))
        losses = []
        for k in range(0, order.size, bs):
            x, y, f = batch([tr[i] for i in order[k:k + bs]])
            logit, q = model(x)
            fm = torch.isfinite(f)
            loss = pinball_t(q[fm], f[fm], qs).mean()
            if lam > 0:
                m = (y >= 0).float()
                bce = nn.functional.binary_cross_entropy_with_logits(logit, y.clamp(min=0), reduction="none")
                loss = loss + lam * (bce * m).sum() / m.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        _, q = predict_fan(model, d, va, device)
        vl = float(np.nanmean(pinball(q[ev_idx], d.F[ev])))
        hist.append({"epoch": ep, "loss": float(np.mean(losses)), "val_pinball": vl})
        print(f"    ep {ep} loss {hist[-1]['loss']:.4f} val pinball {vl:.3f} mmHg", flush=True)
        if vl < best:
            best, wait = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.get("patience", 5):
                break
    model.load_state_dict(best_state)
    p, q = predict_fan(model, d, va, device)
    res = score(d, ev, q[ev_idx])
    res["auprc_cls"] = _aps(d.Y[ev], p[ev_idx], np.ones(len(ev), bool))
    res.update({"epochs": len(hist), "history": hist, "seconds": time.time() - t0,
                "params": int(sum(x.numel() for x in model.parameters()))})
    return res, best_state, q


EXPERIMENTS = [
    {"id": "fc_direct", "hidden": 128, "layers": 2, "cls": 0.2,
     "note": "arterial GRU (gru_big size) plus a direct 20-step quantile head, keeps the risk output"},
]
SEEDS = (0, 1, 2)


def run(root: Path, only: set[str] | None, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    from ioh_testbed.benchmark.stamp import git_provenance
    git = git_provenance()["commit"]
    d = FcData(root)
    log = out / "runs.jsonl"
    done = {(r["id"], r["seed"]) for r in map(json.loads, log.read_text().splitlines())} if log.exists() else set()
    for cfg in EXPERIMENTS:
        if only and cfg["id"] not in only:
            continue
        for seed in cfg.get("seeds", SEEDS):
            if (cfg["id"], seed) in done:
                continue
            print(f"{cfg['id']} seed {seed} ...", flush=True)
            r, state, q = train(d, cfg, seed, torch.device("cpu"))
            torch.save(state, out / f"{cfg['id']}_s{seed}.pt")
            np.save(out / f"{cfg['id']}_s{seed}_val.npy", q.astype(np.float16))
            r.update({"id": cfg["id"], "seed": seed, "config": cfg, "git": git, "data": str(root)})
            with log.open("a") as f:
                f.write(json.dumps(r, default=float) + "\n")
            print(f"  pinball {r['pinball_mean']:.2f}, MAE 5/10 min {r['mae'][300]:.1f}/{r['mae'][600]:.1f}, "
                  f"cover80 {r['cover80'][300]:.2f}/{r['cover80'][600]:.2f}, AUPRC fan {r['auprc_fan'][300]:.3f} "
                  f"cls {r['auprc_cls'][300]:.3f} ({r['seconds']:.0f} s)", flush=True)


def compare(d: FcData, out: Path, exp: str, ref_dir: Path, ref: str, n_boot: int = 1000, seed: int = 0) -> dict:
    """Seed ensemble (mean quantiles) of a forecast experiment, scored like
    the baselines, and a paired patient bootstrap of its fan risk AUPRC
    against the seed ensemble of an earlier risk-only GRU on the same rows."""
    va, ev = rows(d, d.ids("val")), eval_rows(d, "val")
    pos = {r: i for i, r in enumerate(va)}
    idx = np.array([pos[r] for r in ev])
    q = np.mean([np.load(f).astype(np.float32) for f in sorted(out.glob(f"{exp}_s*_val.npy"))], axis=0)[idx]
    a = risk_from_fan(q)
    b = np.mean([np.load(f) for f in sorted(ref_dir.glob(f"{ref}_s*_val.npy"))], axis=0)[idx]
    y = d.Y[ev]
    res = {"exp": exp, "ref": f"{ref_dir}/{ref}", "seeds": score(d, ev, q),
           "ref_auprc": _aps(y, b, np.ones(len(ev), bool))}
    case_of = np.repeat(np.arange(len(d.cases)), [c["n"] for c in d.cases])[ev]
    members = [np.flatnonzero(case_of == c) for c in np.unique(case_of)]
    rng = np.random.default_rng(seed)

    def diff(sel):
        da, db = _aps(y[sel], a[sel], np.ones(len(sel), bool)), _aps(y[sel], b[sel], np.ones(len(sel), bool))
        return [da[h] - db[h] for h in (300, 600)]

    point = diff(np.arange(len(ev)))
    boot = np.array([diff(np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))]))
                     for _ in range(n_boot)])
    res["fan_minus_ref"] = {h: {"diff": round(point[k], 4),
                                "ci95": [round(float(np.percentile(boot[:, k], v)), 4) for v in (2.5, 97.5)],
                                "p_le_0": round(float(np.mean(boot[:, k] <= 0)), 4)} for k, h in enumerate((300, 600))}
    res["val_cases"], res["n_boot"] = len(members), n_boot
    return res


def fmt(name: str, r: dict) -> str:
    return (f"{name:14s} pinball {r['pinball_mean']:5.2f}  MAE 1/5/10 {r['mae'][60]:4.1f} {r['mae'][300]:4.1f} "
            f"{r['mae'][600]:4.1f}  cover80 5/10 {r['cover80'][300]:.2f} {r['cover80'][600]:.2f}  "
            f"width80 5/10 {r['width80'][300]:4.1f} {r['width80'][600]:4.1f}  "
            f"AUPRC fan 5/10 {r['auprc_fan'][300]:.3f} {r['auprc_fan'][600]:.3f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ioh-forecast", description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("targets", "baselines", "run", "summary", "compare"))
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--data", type=Path, default=Path("data/models_b"))
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--only", default="")
    ap.add_argument("--ref-dir", type=Path, default=Path("results/models/seq_b_art_ab"))
    ap.add_argument("--ref", default="gru_big_aux", help="compare: risk-only GRU whose seeds to ensemble")
    args = ap.parse_args(argv)
    if args.cmd == "targets":
        targets(args.root, args.data)
    elif args.cmd == "baselines":
        d = FcData(args.root)
        res = baselines(d)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "baselines.json").write_text(json.dumps(res, indent=1))
        for k, v in res.items():
            print(fmt(k, v))
    elif args.cmd == "run":
        run(args.root, set(filter(None, args.only.split(","))) or None, args.out)
    elif args.cmd == "compare":
        from ioh_testbed.benchmark.stamp import git_provenance
        d = FcData(args.root)
        res = [compare(d, args.out, e, args.ref_dir, args.ref) for e in args.only.split(",")]
        with (args.out / "compare.jsonl").open("a") as f:
            for r in res:
                r["git"] = git_provenance()["commit"]
                f.write(json.dumps(r, default=float) + "\n")
                print(fmt(f"{r['exp']} seeds", r["seeds"]))
                print("ref AUPRC", r["ref_auprc"], "fan - ref", r["fan_minus_ref"])
    else:
        b = json.loads((args.out / "baselines.json").read_text())
        for k, v in b.items():
            print(fmt(k, {kk: ({int(a): c for a, c in vv.items()} if isinstance(vv, dict) else vv) for kk, vv in v.items()}))
        for r in map(json.loads, (args.out / "runs.jsonl").read_text().splitlines()):
            rr = {kk: ({int(a): c for a, c in vv.items()} if isinstance(vv, dict) else vv) for kk, vv in r.items()}
            print(fmt(f"{r['id']} s{r['seed']}", rr) + f"  cls {rr['auprc_cls'][300]:.3f} {rr['auprc_cls'][600]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
