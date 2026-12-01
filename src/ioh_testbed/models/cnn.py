"""Tier 3: a small 1D CNN on the last 60 s of ECG II and pleth.

Input at grid time t: ECG II (500 Hz) and pleth (125 Hz) over (t - 60 s, t],
plus the last cuff MAP and the time since that reading. ``prepare_window``
turns raw samples into the network input and is shared by training and the
model server: ECG is averaged down to 125 Hz (4-sample means), each channel
is z-scored within the window, and gaps become 0. The pipeline still carries
ECG at 500 Hz; the reduction is the model's own first step.

One network predicts all three horizons (three outputs, loss masked where a
label is masked). Training keeps every point that is positive at any horizon
and a seeded quarter of the rest; the dropped negatives are compensated by
weighting kept negatives by 4, so the outputs stay probabilities for the full
population.

    uv run ioh-tier3          # writes sprints/07-08_models/results/tier3.json and the model
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch import nn

from ioh_testbed.benchmark.stamp import file_digest, git_provenance
from ioh_testbed.models.baselines import load_frame
from ioh_testbed.models.evaluate import evaluate_scores
from ioh_testbed.models.labels import HORIZONS_S

WINDOW_S = 60.0
HZ = 125.0
N = int(WINDOW_S * HZ)  # 7500 samples per channel at the model rate
ECG_HZ, PLETH_HZ = 500.0, 125.0
NEG_KEEP = 0.25


# ------------------------------------------------------------------ input

def wave_window(t0s: np.ndarray, ns: np.ndarray, v: np.ndarray, hz: float, t_end: float,
                span: float = WINDOW_S) -> np.ndarray:
    """Samples covering (t_end - span, t_end] from contiguous segments, NaN where
    there is no data. Sample k of the result is at t_end - span + (k + 1) / hz."""
    n = round(span * hz)
    out = np.full(n, np.nan, dtype=np.float32)
    start = t_end - span
    offsets = np.concatenate([[0], np.cumsum(ns)])
    for i, (t0, cnt) in enumerate(zip(t0s, ns)):
        t1 = t0 + cnt / hz
        if t1 <= start or t0 > t_end:
            continue
        # sample j of the segment is at t0 + j / hz; output index k holds time start + (k + 1) / hz
        j0 = max(0, int(np.ceil((start - t0) * hz + 1e-9)))
        j1 = min(cnt, int(np.floor((t_end - t0) * hz + 1e-9)) + 1)
        if j1 <= j0:
            continue
        k0 = round((t0 + j0 / hz - start) * hz) - 1
        k0 = max(k0, 0)
        m = min(j1 - j0, n - k0)
        out[k0:k0 + m] = v[offsets[i] + j0: offsets[i] + j0 + m]
    return out


def prepare_window(ecg: np.ndarray, pleth: np.ndarray) -> np.ndarray:
    """(2, N) float32 network input from 60 s of ECG at 500 Hz and pleth at 125 Hz."""
    e = np.asarray(ecg, dtype=np.float32).reshape(-1, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN groups are gaps
        e = np.nanmean(e, axis=1)
    x = np.stack([e, np.asarray(pleth, dtype=np.float32)])
    for c in range(2):
        ok = np.isfinite(x[c])
        if ok.sum() > 10:
            mu, sd = x[c, ok].mean(), x[c, ok].std()
            x[c] = (x[c] - mu) / (sd if sd > 1e-6 else 1.0)
        x[c, ~ok] = 0.0
    return np.clip(x, -10, 10)


def scalars(last_map: np.ndarray, since_s: np.ndarray) -> np.ndarray:
    return np.stack([(np.asarray(last_map) - 80.0) / 15.0,
                     np.minimum(np.asarray(since_s), 600.0) / 300.0], axis=-1).astype(np.float32)


# ------------------------------------------------------------------ network

class WaveNet(nn.Module):
    def __init__(self, n_out: int = len(HORIZONS_S)):
        super().__init__()
        layers, c_in = [], 2
        for c_out in (16, 32, 64, 64, 128):
            layers += [nn.Conv1d(c_in, c_out, 7, padding=3), nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(4)]
            c_in = c_out
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(128 + 2, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, n_out))

    def forward(self, x, s):
        z = self.conv(x).mean(dim=-1)
        return self.head(torch.cat([z, s], dim=1))


# ------------------------------------------------------------------ data

def select_points(s: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Training points: every point positive at any horizon, a seeded quarter of
    the rest, with weight 1/NEG_KEEP on kept negatives. Val and test keep all."""
    ycols = [f"y_{int(h)}" for h in HORIZONS_S]
    any_pos = (s[ycols] == 1).any(axis=1)
    rng = np.random.default_rng(seed)
    keep_neg = rng.random(len(s)) < NEG_KEEP
    is_train = s["part"] == "train"
    keep = ~is_train | any_pos | keep_neg
    out = s[keep].copy()
    out["weight"] = np.where(out["part"].eq("train") & ~any_pos[keep], 1.0 / NEG_KEEP, 1.0)
    return out


def build_windows(data: Path, pts: pd.DataFrame, cache: Path) -> np.memmap:
    """Network inputs for every selected point, as a float16 memmap in the
    order of ``pts``. Reused if it already matches."""
    meta = cache.with_suffix(".json")
    key = {"n": len(pts), "first": int(pts.index[0]), "last": int(pts.index[-1]),
           "sum_t": float(pts["t"].sum())}
    if cache.exists() and meta.exists() and json.loads(meta.read_text()) == key:
        return np.memmap(cache, dtype=np.float16, mode="r", shape=(len(pts), 2, N))
    mm = np.memmap(cache, dtype=np.float16, mode="w+", shape=(len(pts), 2, N))
    row = 0
    t0 = time.time()
    for k, (caseid, g) in enumerate(pts.groupby("caseid", sort=False)):
        with np.load(data / f"{caseid}.npz") as z:
            w = {lb: (z[f"wave__{lb}_t0"], z[f"wave__{lb}_n"], z[f"wave__{lb}_v"].astype(np.float32))
                 for lb in ("ECG_II", "PLETH")}
        for t in g["t"].to_numpy():
            ecg = wave_window(*w["ECG_II"], ECG_HZ, t)
            pl = wave_window(*w["PLETH"], PLETH_HZ, t)
            mm[row] = prepare_window(ecg, pl)
            row += 1
        if k % 100 == 0:
            print(f"  windows: {row}/{len(pts)} ({time.time() - t0:.0f} s)", flush=True)
    mm.flush()
    meta.write_text(json.dumps(key))
    return mm


# ------------------------------------------------------------------ training

def predict(model: nn.Module, X, S, idx: np.ndarray, device, batch: int = 512) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for a in range(0, idx.size, batch):
            b = idx[a:a + batch]
            x = torch.from_numpy(np.asarray(X[b], dtype=np.float32)).to(device)
            s = torch.from_numpy(S[b]).to(device)
            out.append(torch.sigmoid(model(x, s)).cpu().numpy())
    return np.concatenate(out) if out else np.empty((0, len(HORIZONS_S)))


def train(X, S, Y, W, tr: np.ndarray, va: np.ndarray, device, epochs: int, patience: int, seed: int = 0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = WaveNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, best_state, wait, history = -1.0, None, 0, []
    h_sel = list(HORIZONS_S).index(300.0)
    for ep in range(epochs):
        model.train()
        t1 = time.time()
        order = rng.permutation(tr)
        losses = []
        for a in range(0, order.size, 256):
            b = np.sort(order[a:a + 256])  # sorted reads are faster from the memmap
            x = torch.from_numpy(np.asarray(X[b], dtype=np.float32)).to(device)
            s = torch.from_numpy(S[b]).to(device)
            y = torch.from_numpy(Y[b]).to(device)
            w = torch.from_numpy(W[b]).to(device)
            mask = (y >= 0).float()
            logits = model(x, s)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, y.clamp(min=0), reduction="none")
            loss = (loss * mask * w[:, None]).sum() / (mask * w[:, None]).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        p = predict(model, X, S, va, device)
        yv = Y[va, h_sel]
        ap_val = average_precision_score(yv[yv >= 0], p[yv >= 0, h_sel])
        history.append({"epoch": ep, "loss": float(np.mean(losses)), "val_auprc_h300": float(ap_val),
                        "seconds": time.time() - t1})
        print(f"  epoch {ep}: loss {np.mean(losses):.4f}, val AUPRC h300 {ap_val:.3f} ({time.time() - t1:.0f} s)",
              flush=True)
        if ap_val > best:
            best, wait = ap_val, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, history


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ioh-tier3", description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", type=Path, default=Path("data/models"))
    ap.add_argument("--samples", type=Path, default=Path("data/models/samples.parquet"))
    ap.add_argument("--split", type=Path, default=Path("sprints/07-08_models/split.json"))
    ap.add_argument("--out", type=Path, default=Path("sprints/07-08_models/results/tier3.json"))
    ap.add_argument("--models", type=Path, default=Path("sprints/07-08_models/models"))
    ap.add_argument("--cache", type=Path, default=Path("data/models/windows_tier3.f16"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=200)
    args = ap.parse_args(argv)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    s, _, events = load_frame(args.data, args.samples, args.split)
    pts = select_points(s)
    print(f"points: {len(pts)} ({(pts['part'] == 'train').sum()} train)", flush=True)
    t0 = time.time()
    X = build_windows(args.data, pts, args.cache)
    t_windows = time.time() - t0
    S = scalars(pts["last_map"].to_numpy(), pts["since_reading"].to_numpy())
    Y = pts[[f"y_{int(h)}" for h in HORIZONS_S]].to_numpy().astype(np.float32)
    W = pts["weight"].to_numpy().astype(np.float32)
    part = pts["part"].to_numpy()
    tr, va = np.flatnonzero(part == "train"), np.flatnonzero(part == "val")

    t0 = time.time()
    model, history = train(X, S, Y, W, tr, va, device, args.epochs, args.patience)
    t_train = time.time() - t0

    probs = predict(model, X, S, np.arange(len(pts)), device)
    frame = pts.copy()
    for k, h in enumerate(HORIZONS_S):
        frame[f"score_{int(h)}"] = probs[:, k]
        frame[f"prob_{int(h)}"] = probs[:, k]
    # Event-level metrics need every valid point; the training part is not reported.
    frame = frame[frame["part"] != "train"]

    args.models.mkdir(parents=True, exist_ok=True)
    path = args.models / "cnn.pt"
    model_cpu = model.to("cpu").eval()
    torch.save({"state_dict": model_cpu.state_dict(), "horizons_s": list(HORIZONS_S), "window_s": WINDOW_S,
                "hz": HZ}, path)
    # single-window CPU latency, the shape the model server will see
    x1 = torch.from_numpy(np.asarray(X[:1], dtype=np.float32))
    s1 = torch.from_numpy(S[:1])
    ecg_raw, pl_raw = np.random.default_rng(0).normal(size=30000), np.random.default_rng(1).normal(size=7500)
    lat, prep = [], []
    with torch.no_grad():
        model_cpu(x1, s1)
        for _ in range(200):
            a = time.perf_counter()
            prepare_window(ecg_raw, pl_raw)
            b = time.perf_counter()
            model_cpu(x1, s1)
            c = time.perf_counter()
            prep.append(b - a)
            lat.append(c - b)
    results = {
        "git": git_provenance(), "split": file_digest(args.split),
        "config": {"window_s": WINDOW_S, "model_hz": HZ, "ecg_hz_in": ECG_HZ, "pleth_hz_in": PLETH_HZ,
                   "neg_keep": NEG_KEEP, "epochs_max": args.epochs, "patience": args.patience,
                   "selection": "validation AUPRC at h=300 per epoch", "device": str(device),
                   "params": int(sum(p.numel() for p in model_cpu.parameters())), "n_boot": args.n_boot,
                   "operating_point": "80% of positive val points flagged"},
        "history": history,
        "timing": {"windows_s": t_windows, "train_s": t_train,
                   "prepare_ms_p50": float(np.median(prep) * 1000),
                   "predict_one_cpu_ms_p50": float(np.median(lat) * 1000),
                   "predict_one_cpu_ms_p99": float(np.percentile(lat, 99) * 1000),
                   "model_bytes": path.stat().st_size,
                   "request_bytes_raw_float32": (30000 + 7500) * 4},
        "models": {"cnn": evaluate_scores(frame, {k: v for k, v in events.items() if k != "train"},
                                          HORIZONS_S, n_boot=args.n_boot, needs_calibration=False)},
    }
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    from ioh_testbed.models.baselines import summary
    print(summary(results))
    print(json.dumps(results["timing"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
