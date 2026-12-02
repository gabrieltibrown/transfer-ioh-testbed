"""Why does the tier 3 CNN underperform? Controlled experiments on validation.

Three questions, each with experiments whose outcomes point different ways:

- **Is there information in the waveforms?** A1 scalars-only network (the CNN
  with its waveform branch removed); A2 gradient boosting on tier 2 inputs plus
  hand-crafted beat features (``waveform_features``); A3 a hybrid network, CNN
  branch plus tier 2 inputs, against the same network without the CNN branch.
- **Would more data help?** B1 learning curves (share of training patients) for
  the CNN and for gradient boosting; B2 the CNN with every negative instead of a
  quarter.
- **Would a bigger or different model help?** C1 CNN size (about 30k, 114k and
  1M parameters); C2 the CNN plus the amplitude its per-window normalisation
  removes; C4 a recurrent network over the tier 2 inputs every 30 s (a minimal
  latent-state model) against a per-step network on the same inputs.

Everything is selected and reported on the validation patients. Network
results use three seeds. The test patients are touched once, by ``final``.

    uv run ioh-exp prepare                 # windows, amplitude stats, beat features (~10 min)
    uv run ioh-exp run --only A1,A3        # experiments, appended to results/models/exp/runs.jsonl
    uv run ioh-exp summary                 # table of mean and spread over seeds
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from torch import nn

from ioh_testbed.models.baselines import load_frame
from ioh_testbed.models.cnn import ECG_HZ, PLETH_HZ, N, prepare_window, scalars, wave_window
from ioh_testbed.models.labels import HORIZONS_S
from ioh_testbed.models.waveform_features import NAMES as WF_NAMES
from ioh_testbed.models.waveform_features import add_trends, window_features

DATA = Path("data/models")
EXP = DATA / "exp"
OUT = Path("results/models/exp")
TIMING = ["nibp_since_s", "nibp_prev_interval_s", "nibp_n_10m"]
HK = [int(h) for h in HORIZONS_S]
STAT_NAMES = [f"{c}_{s}" for c in ("ecg", "pl") for s in ("std", "p5", "p95", "missing")]


# ------------------------------------------------------------------ prepare

def _case_windows(args):
    caseid, ts = args
    with np.load(DATA / f"{caseid}.npz") as z:
        e = (z["wave__ECG_II_t0"], z["wave__ECG_II_n"], z["wave__ECG_II_v"].astype(np.float32))
        p = (z["wave__PLETH_t0"], z["wave__PLETH_n"], z["wave__PLETH_v"].astype(np.float32))
    xs, stats, feats = [], [], []
    for t in ts:
        ecg, pl = wave_window(*e, ECG_HZ, t), wave_window(*p, PLETH_HZ, t)
        xs.append(prepare_window(ecg, pl).astype(np.float16))
        row = []
        for x in (ecg, pl):
            ok = np.isfinite(x)
            if ok.sum() > 10:
                q5, q95 = np.percentile(x[ok], [5, 95])
                row += [float(x[ok].std()), float(q5), float(q95), float(1 - ok.mean())]
            else:
                row += [np.nan, np.nan, np.nan, 1.0]
        stats.append(row)
        feats.append([window_features(ecg, pl)[k] for k in WF_NAMES])
    return caseid, np.stack(xs), np.array(stats), np.array(feats)


def prepare(workers: int = 4) -> None:
    """Network inputs, raw amplitude statistics and beat features for every
    valid grid point, in the row order of the valid sample table."""
    EXP.mkdir(parents=True, exist_ok=True)
    s, _, _ = load_frame(DATA, DATA / "samples.parquet", Path("sprints/07-08_models/split.json"))
    s = s.reset_index().rename(columns={"index": "sample_index"})
    s[["sample_index", "caseid", "t", "part"]].to_parquet(EXP / "rows.parquet")
    mm = np.memmap(EXP / "windows_all.f16", dtype=np.float16, mode="w+", shape=(len(s), 2, N))
    stats = np.full((len(s), len(STAT_NAMES)), np.nan)
    feats = np.full((len(s), len(WF_NAMES)), np.nan)
    rows_of = {c: g.index.to_numpy() for c, g in s.groupby("caseid", sort=False)}
    jobs = [(c, s.loc[idx, "t"].to_numpy()) for c, idx in rows_of.items()]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (caseid, x, st, f) in enumerate(ex.map(_case_windows, jobs, chunksize=4)):
            idx = rows_of[caseid]
            mm[idx] = x
            stats[idx] = st
            feats[idx] = f
            if k % 50 == 0:
                print(f"  {k}/{len(jobs)} cases ({time.time() - t0:.0f} s)", flush=True)
    mm.flush()
    wf = pd.DataFrame(feats, columns=WF_NAMES)
    wf["caseid"], wf["t"] = s["caseid"].to_numpy(), s["t"].to_numpy()
    wf = add_trends(wf).drop(columns=["caseid", "t"])
    wf.to_parquet(EXP / "wave_features.parquet")
    pd.DataFrame(stats, columns=STAT_NAMES).to_parquet(EXP / "amp_stats.parquet")
    print(f"prepared {len(s)} points in {time.time() - t0:.0f} s")


# ------------------------------------------------------------------ data

class Data:
    def __init__(self):
        rows = pd.read_parquet(EXP / "rows.parquet")
        samples = pd.read_parquet(DATA / "samples.parquet")
        tier2 = pd.read_parquet(DATA / "features_tier2.parquet")
        self.rows = rows
        self.part = rows["part"].to_numpy()
        self.case = rows["caseid"].to_numpy()
        si = rows["sample_index"].to_numpy()
        sm = samples.loc[si]
        self.Y = sm[[f"y_{h}" for h in HK]].to_numpy().astype(np.float32)
        self.gt75 = sm["last_map_gt75"].to_numpy()
        self.S = scalars(sm["last_map"].to_numpy(), sm["since_reading"].to_numpy())
        self.tier2 = tier2.loc[si].drop(columns=TIMING).reset_index(drop=True)
        self.wf = pd.read_parquet(EXP / "wave_features.parquet").reset_index(drop=True)
        self.amp = pd.read_parquet(EXP / "amp_stats.parquet").reset_index(drop=True)
        self.X = np.memmap(EXP / "windows_all.f16", dtype=np.float16, mode="r", shape=(len(rows), 2, N))
        self.train_mask = self.part == "train"

    def standardized(self, df: pd.DataFrame, log_cols=()) -> np.ndarray:
        a = df.to_numpy(dtype=np.float64).copy()
        for j, c in enumerate(df.columns):
            if c in log_cols:
                a[:, j] = np.log1p(np.maximum(a[:, j], 0))
        tr = a[self.train_mask]
        mu, sd = np.nanmean(tr, axis=0), np.nanstd(tr, axis=0)
        sd[~np.isfinite(sd) | (sd < 1e-9)] = 1.0
        mu[~np.isfinite(mu)] = 0.0
        z = (a - mu) / sd
        return np.clip(np.nan_to_num(z, nan=0.0), -8, 8).astype(np.float32)


# ------------------------------------------------------------------ networks

class DiagNet(nn.Module):
    """Optional CNN branch on the (2, N) window plus an extra input vector, an
    MLP head with one output per horizon."""

    def __init__(self, channels: tuple[int, ...] | None, n_extra: int, pools: tuple[int, ...] | None = None):
        super().__init__()
        self.conv = None
        z = 0
        if channels:
            pools = pools or (4,) * len(channels)
            layers, c_in = [], 2
            for c_out, p in zip(channels, pools):
                layers += [nn.Conv1d(c_in, c_out, 7, padding=3), nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(p)]
                c_in = c_out
            self.conv = nn.Sequential(*layers)
            z = channels[-1]
        hidden = 128 if n_extra > 8 else 64
        self.head = nn.Sequential(nn.Linear(z + n_extra, hidden), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(hidden, len(HK)))

    def forward(self, x, e):
        parts = []
        if self.conv is not None:
            parts.append(self.conv(x).mean(dim=-1))
        parts.append(e)
        return self.head(torch.cat(parts, dim=1))


SIZES = {"small": ((8, 16, 32, 32, 64), None), "base": ((16, 32, 64, 64, 128), None),
         "large": ((32, 64, 128, 128, 256, 256), (4, 4, 4, 4, 2, 2))}


def _aps(y, p, mask=None):
    out = {}
    for k, h in enumerate(HK):
        m = y[:, k] >= 0
        if mask is not None:
            m &= mask
        out[h] = float(average_precision_score(y[m, k], p[m, k])) if m.any() and y[m, k].max() > 0 else None
    return out


def train_net(d: Data, cfg: dict, seed: int, device) -> dict:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    extra = [d.S]
    if cfg.get("tier2"):
        extra.append(d.standardized(d.tier2))
    if cfg.get("amp"):
        extra.append(d.standardized(d.amp, log_cols=[c for c in d.amp.columns if c.endswith("std")]))
    if not cfg.get("scalars", True):
        extra = extra[1:] or [np.zeros((len(d.part), 1), np.float32)]
    E = np.concatenate(extra, axis=1).astype(np.float32)
    channels, pools = SIZES[cfg["size"]] if cfg.get("waves", True) else (None, None)

    # training rows: patient share, negative sampling with inverse-probability weights
    tr = np.flatnonzero(d.train_mask)
    cases = np.unique(d.case[tr])
    share = cfg.get("patients", 1.0)
    if share < 1.0:
        keep_cases = rng.choice(cases, size=max(1, round(share * cases.size)), replace=False)
        tr = tr[np.isin(d.case[tr], keep_cases)]
    any_pos = (d.Y[tr] == 1).any(axis=1)
    neg_keep = cfg.get("neg_keep", 0.25)
    keep = any_pos | (rng.random(tr.size) < neg_keep)
    tr = tr[keep]
    W = np.where((d.Y == 1).any(axis=1), 1.0, 1.0 / neg_keep).astype(np.float32)
    va = np.flatnonzero(d.part == "val")
    tr_probe = rng.choice(tr, size=min(5000, tr.size), replace=False)

    model = DiagNet(channels, E.shape[1], pools).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=1e-4)
    uses_x = model.conv is not None

    def batches(idx, bs):
        for a in range(0, idx.size, bs):
            b = np.sort(idx[a:a + bs])
            x = torch.from_numpy(np.asarray(d.X[b], dtype=np.float32)).to(device) if uses_x else None
            yield b, x, torch.from_numpy(E[b]).to(device)

    def predict(idx):
        model.eval()
        out = np.empty((idx.size, len(HK)), np.float32)
        order = np.argsort(idx)
        pos = 0
        with torch.no_grad():
            for b, x, e in batches(idx[order], 4 * cfg.get("batch", 256)):
                out[order[pos:pos + b.size]] = torch.sigmoid(model(x, e)).cpu().numpy()
                pos += b.size
        return out

    best, best_state, wait, hist = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(cfg.get("epochs", 15)):
        model.train()
        perm = rng.permutation(tr)
        losses = []
        for b, x, e in batches(perm, cfg.get("batch", 256)):
            y = torch.from_numpy(d.Y[b]).to(device)
            w = torch.from_numpy(W[b]).to(device)
            mask = (y >= 0).float()
            loss = nn.functional.binary_cross_entropy_with_logits(model(x, e), y.clamp(min=0), reduction="none")
            loss = (loss * mask * w[:, None]).sum() / (mask * w[:, None]).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        pv = predict(va)
        ap = _aps(d.Y[va], pv)[300]
        hist.append({"epoch": ep, "loss": float(np.mean(losses)), "val_auprc_300": ap})
        if ap > best:
            best, wait = ap, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.get("patience", 3):
                break
    model.load_state_dict(best_state)
    pv, pt = predict(va), predict(tr_probe)
    return {
        "val_auprc": _aps(d.Y[va], pv), "val_auprc_gt75": _aps(d.Y[va], pv, d.gt75[va]),
        "train_auprc": _aps(d.Y[tr_probe], pt), "epochs": len(hist), "best_epoch": int(np.argmax([h["val_auprc_300"] for h in hist])),
        "history": hist, "seconds": time.time() - t0, "n_train": int(tr.size),
        "params": int(sum(p.numel() for p in model.parameters())),
    }


# ------------------------------------------------------------------ gradient boosting

GBM = {"learning_rate": 0.05, "max_leaf_nodes": 15, "max_iter": 300, "min_samples_leaf": 100,
       "l2_regularization": 1.0}


def train_gbm(d: Data, cfg: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    cols = []
    if cfg.get("tier2", True):
        cols.append(d.tier2)
    if cfg.get("wave_features"):
        cols.append(d.wf)
    if cfg.get("scalars_only"):
        cols = [pd.DataFrame(d.S, columns=["last_map_z", "since_z"])]
    X = pd.concat(cols, axis=1)
    tr = np.flatnonzero(d.train_mask)
    share = cfg.get("patients", 1.0)
    if share < 1.0:
        cases = np.unique(d.case[tr])
        tr = tr[np.isin(d.case[tr], rng.choice(cases, size=max(1, round(share * cases.size)), replace=False))]
    va = np.flatnonzero(d.part == "val")
    t0 = time.time()
    pv = np.full((va.size, len(HK)), np.nan, np.float32)
    pt_idx = rng.choice(tr, size=min(5000, tr.size), replace=False)
    pt = np.full((pt_idx.size, len(HK)), np.nan, np.float32)
    for k, h in enumerate(HK):
        m = d.Y[tr, k] >= 0
        model = HistGradientBoostingClassifier(**GBM, random_state=seed)
        model.fit(X.iloc[tr[m]], d.Y[tr[m], k])
        pv[:, k] = model.predict_proba(X.iloc[va])[:, 1]
        pt[:, k] = model.predict_proba(X.iloc[pt_idx])[:, 1]
    return {"val_auprc": _aps(d.Y[va], pv), "val_auprc_gt75": _aps(d.Y[va], pv, d.gt75[va]),
            "train_auprc": _aps(d.Y[pt_idx], pt), "seconds": time.time() - t0, "n_train": int(tr.size),
            "n_features": X.shape[1]}


# ------------------------------------------------------------------ recurrent (C4)

class SeqNet(nn.Module):
    def __init__(self, n_in: int, recurrent: bool, hidden: int = 64):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU())
        self.rnn = nn.GRU(hidden, hidden, batch_first=True) if recurrent else None
        self.out = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden, len(HK)))

    def forward(self, x):
        h = self.inp(x)
        if self.rnn is not None:
            h, _ = self.rnn(h)
        return self.out(h)


def train_seq(d: Data, cfg: dict, seed: int, device) -> dict:
    """Per case, the valid grid points in time order. Inputs: tier 2 features
    (standardized) plus minutes since the previous valid point, so the GRU sees
    gaps. The per-step variant is the same network without the GRU."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    F = d.standardized(d.tier2)
    t = d.rows["t"].to_numpy()
    seqs = {}
    for c, g in d.rows.groupby("caseid", sort=False):
        idx = g.index.to_numpy()[np.argsort(g["t"].to_numpy())]
        dt = np.diff(t[idx], prepend=t[idx[0]]) / 60.0
        seqs[c] = (idx, np.concatenate([F[idx], np.minimum(dt, 30.0)[:, None] / 10.0], axis=1).astype(np.float32))
    part_of = {c: d.part[v[0][0]] for c, v in seqs.items()}
    tr_cases = [c for c in seqs if part_of[c] == "train"]
    va_cases = [c for c in seqs if part_of[c] == "val"]
    model = SeqNet(F.shape[1] + 1, cfg["recurrent"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    def batch(cases):
        L = max(seqs[c][0].size for c in cases)
        x = np.zeros((len(cases), L, F.shape[1] + 1), np.float32)
        y = np.full((len(cases), L, len(HK)), -1.0, np.float32)
        for i, c in enumerate(cases):
            idx, f = seqs[c]
            x[i, :idx.size] = f
            y[i, :idx.size] = d.Y[idx]
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)

    def predict(cases):
        model.eval()
        out = {}
        with torch.no_grad():
            for a in range(0, len(cases), 16):
                cs = cases[a:a + 16]
                x, _ = batch(cs)
                p = torch.sigmoid(model(x)).cpu().numpy()
                for i, c in enumerate(cs):
                    out[c] = p[i, :seqs[c][0].size]
        idx = np.concatenate([seqs[c][0] for c in cases])
        return idx, np.concatenate([out[c] for c in cases])

    best, best_state, wait, hist = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(cfg.get("epochs", 40)):
        model.train()
        order = rng.permutation(len(tr_cases))
        losses = []
        for a in range(0, order.size, 16):
            x, y = batch([tr_cases[i] for i in order[a:a + 16]])
            mask = (y >= 0).float()
            loss = nn.functional.binary_cross_entropy_with_logits(model(x), y.clamp(min=0), reduction="none")
            loss = (loss * mask).sum() / mask.sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        vi, pv = predict(va_cases)
        ap = _aps(d.Y[vi], pv)[300]
        hist.append({"epoch": ep, "loss": float(np.mean(losses)), "val_auprc_300": ap})
        if ap > best:
            best, wait = ap, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.get("patience", 5):
                break
    model.load_state_dict(best_state)
    vi, pv = predict(va_cases)
    ti, pt = predict(list(rng.choice(tr_cases, size=min(100, len(tr_cases)), replace=False)))
    return {"val_auprc": _aps(d.Y[vi], pv), "val_auprc_gt75": _aps(d.Y[vi], pv, d.gt75[vi]),
            "train_auprc": _aps(d.Y[ti], pt), "epochs": len(hist), "history": hist,
            "seconds": time.time() - t0, "params": int(sum(p.numel() for p in model.parameters()))}


# ------------------------------------------------------------------ experiment list

SEEDS = (0, 1, 2)
EXPERIMENTS: list[dict] = [
    {"id": "CNN", "kind": "net", "size": "base", "note": "the tier 3 design, rerun as the reference"},
    {"id": "A1", "kind": "net", "waves": False, "size": "base", "note": "scalars only: CNN branch removed"},
    {"id": "A2_tier2", "kind": "gbm", "note": "GBM on tier 2 inputs (no timing)"},
    {"id": "A2_tier2_wave", "kind": "gbm", "wave_features": True, "note": "GBM on tier 2 inputs plus beat features"},
    {"id": "A2_wave_only", "kind": "gbm", "tier2": False, "wave_features": True, "note": "GBM on beat features alone"},
    {"id": "A3_mlp", "kind": "net", "waves": False, "tier2": True, "size": "base", "note": "network on tier 2 inputs, no CNN"},
    {"id": "A3_hybrid", "kind": "net", "tier2": True, "size": "base", "note": "CNN branch plus tier 2 inputs"},
    {"id": "B1_cnn_25", "kind": "net", "size": "base", "patients": 0.25},
    {"id": "B1_cnn_50", "kind": "net", "size": "base", "patients": 0.5},
    {"id": "B1_gbm_10", "kind": "gbm", "patients": 0.1},
    {"id": "B1_gbm_25", "kind": "gbm", "patients": 0.25},
    {"id": "B1_gbm_50", "kind": "gbm", "patients": 0.5},
    {"id": "C1_small", "kind": "net", "size": "small"},
    {"id": "C1_large", "kind": "net", "size": "large", "batch": 64, "note": "batch 64 to fit 8 GB"},
    {"id": "C2_amp", "kind": "net", "size": "base", "amp": True, "note": "CNN plus the window amplitude statistics"},
    {"id": "C4_step", "kind": "seq", "recurrent": False, "note": "per-step network on tier 2 inputs, all points"},
    {"id": "C4_gru", "kind": "seq", "recurrent": True, "note": "GRU over the case's 30 s steps (minimal latent state)"},
    {"id": "B2_cnn_allneg", "kind": "net", "size": "base", "neg_keep": 1.0, "seeds": (0, 1), "note": "every negative"},
]


def run(only: set[str] | None, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    d = Data()
    done = set()
    log = out / "runs.jsonl"
    if log.exists():
        done = {(r["id"], r["seed"]) for r in map(json.loads, log.read_text().splitlines())}
    from ioh_testbed.benchmark.stamp import git_provenance
    git = git_provenance()["commit"]
    for cfg in EXPERIMENTS:
        if only and cfg["id"] not in only:
            continue
        for seed in cfg.get("seeds", SEEDS):
            if (cfg["id"], seed) in done:
                continue
            print(f"{cfg['id']} seed {seed} ...", flush=True)
            if cfg["kind"] == "net":
                r = train_net(d, cfg, seed, device)
            elif cfg["kind"] == "gbm":
                r = train_gbm(d, cfg, seed)
            else:
                r = train_seq(d, cfg, seed, device)
            r.update({"id": cfg["id"], "seed": seed, "config": cfg, "git": git})
            with log.open("a") as f:
                f.write(json.dumps(r, default=float) + "\n")
            v = r["val_auprc"]
            print(f"  val AUPRC {v[150]:.3f} / {v[300]:.3f} / {v[600]:.3f}, >75 {r['val_auprc_gt75'][300]:.3f}, "
                  f"train {r['train_auprc'][300]:.3f} ({r['seconds']:.0f} s)", flush=True)


def summary(out: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in (out / "runs.jsonl").read_text().splitlines()]
    recs = []
    for r in rows:
        recs.append({"id": r["id"], "seed": r["seed"], **{f"val_{h}": r["val_auprc"][str(h)] for h in HK},
                     "val_300_gt75": r["val_auprc_gt75"]["300"], "train_300": r["train_auprc"]["300"],
                     "params": r.get("params"), "n_train": r.get("n_train"), "seconds": r["seconds"],
                     "epochs": r.get("epochs")})
    df = pd.DataFrame(recs)
    agg = df.groupby("id", sort=False).agg(
        n=("seed", "size"), val_150=("val_150", "mean"), val_300=("val_300", "mean"), val_300_sd=("val_300", "std"),
        val_600=("val_600", "mean"), gt75=("val_300_gt75", "mean"), train_300=("train_300", "mean"),
        params=("params", "first"), n_train=("n_train", "first"), minutes=("seconds", lambda s: s.mean() / 60),
        epochs=("epochs", "mean"))
    return agg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ioh-exp", description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["prepare", "run", "summary"])
    ap.add_argument("--only", default="")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        prepare(args.workers)
    elif args.cmd == "run":
        run({x for x in args.only.split(",") if x} or None, args.out)
    else:
        pd.set_option("display.width", 200)
        print(summary(args.out).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
