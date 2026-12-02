"""Does a CNN do better when it can see the arterial waveform? (level B)

The tier 3 CNN saw only ECG and pleth, each rescaled within its window. Here,
on the arterial-line cohort, a CNN reads the last 60 s of:

- ``art``: the arterial waveform alone, kept in mmHg (shifted and scaled the
  same way for every window, so the pressure level is visible)
- ``all``: the arterial waveform plus ECG and pleth (these two rescaled within
  the window as before)
- ``noart``: ECG and pleth only, the same patients without the arterial
  waveform

plus the last cuff MAP and its age. All channels are resampled to 50 Hz, which
keeps the pulse shape (its content is below about 15 Hz). Both labels are
trained and scored: the cuff label (K1) and the arterial label. Training keeps
every point positive at any horizon and a seeded quarter of the rest
(weighted back); validation keeps every valid point, the same points as the
sequence-model baselines. Selection on validation only.

    uv run ioh-cnn-art windows
    uv run ioh-cnn-art run --only art_cuff,all_cuff,art_art,all_art
    uv run ioh-cnn-art summary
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

from ioh_testbed.models.cnn import wave_window
from ioh_testbed.models.labels import HORIZONS_S, clean_readings

HZ = 50.0
WINDOW_S = 60.0
N = int(HZ * WINDOW_S)
HK = [int(h) for h in HORIZONS_S]
NEG_KEEP = 0.25
DATA = Path("data/models_b")
SPLIT = Path("sprints/09-10_beyond_gbm/split_b.json")
CACHE = DATA / "windows_cnn_art.f16"
OUT = Path("results/models/cnn_art")
LABELS = {"cuff": DATA / "samples.parquet", "art": DATA / "samples_art.parquet"}
EXPERIMENTS = {f"{c}_{lab}": {"channels": c, "label": lab} for c in ("art", "all", "noart") for lab in LABELS}
CHANNELS = {"art": [0], "all": [0, 1, 2], "noart": [1, 2]}
SEEDS = (0, 1, 2)


def resample(v: np.ndarray, hz: float) -> np.ndarray:
    """A 60 s window at ``hz`` to N samples at 50 Hz (block means or linear interpolation)."""
    if hz == 100.0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(v.reshape(-1, 2), axis=1)
    src = (np.arange(v.size) + 1) / hz
    dst = (np.arange(N) + 1) / HZ
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.full(N, np.nan, np.float32)
    out = np.interp(dst, src[ok], v[ok])
    gap = np.interp(dst, src, (~ok).astype(float)) > 0.5
    out[gap] = np.nan
    return out.astype(np.float32)


def channels(art, ecg, pleth) -> np.ndarray:
    """(3, N) network input: arterial in mmHg (gaps filled with the window
    median), ECG and pleth z-scored within the window, gaps 0."""
    x = np.zeros((3, N), np.float32)
    ok = np.isfinite(art)
    if ok.any():
        a = np.where(ok, art, np.median(art[ok]))
        x[0] = np.clip((a - 80.0) / 20.0, -5, 8)
    for c, v in ((1, ecg), (2, pleth)):
        ok = np.isfinite(v)
        if ok.sum() > 10:
            mu, sd = v[ok].mean(), v[ok].std()
            x[c] = np.where(ok, np.clip((v - mu) / (sd if sd > 1e-6 else 1.0), -10, 10), 0.0)
    return x


def select(label: str) -> pd.DataFrame:
    """This label's points: training points positive at any horizon plus a
    seeded quarter of the rest (weighted by 1/NEG_KEEP), and every valid
    validation point. Test points are never touched."""
    sp = json.loads(SPLIT.read_text())
    part = {c: k for k in ("train", "val", "test") for c in sp[k]}
    s = pd.read_parquet(LABELS[label])
    s = s[s["valid"]].assign(part=lambda d: d["caseid"].map(part))
    s = s[s["part"].isin(["train", "val"])].reset_index(drop=True)
    any_pos = (s[[f"y_{h}" for h in HK]] == 1).any(axis=1)
    keep = (s["part"] == "val") | any_pos | (np.random.default_rng(0).random(len(s)) < NEG_KEEP)
    s["w"] = np.where((s["part"] == "train") & ~any_pos, 1.0 / NEG_KEEP, 1.0)
    return s[keep]


def points() -> pd.DataFrame:
    """Every (case, grid time) either label needs, in case order."""
    keys = pd.concat([select(lab)[["caseid", "t"]] for lab in LABELS])
    return keys.drop_duplicates().sort_values(["caseid", "t"]).reset_index(drop=True)


def build_windows() -> tuple[pd.DataFrame, np.memmap, np.ndarray]:
    meta = CACHE.with_suffix(".parquet")
    if CACHE.exists() and meta.exists():
        pts = pd.read_parquet(meta)
        return pts, np.memmap(CACHE, dtype=np.float16, mode="r", shape=(len(pts), 3, N)), pts[["s0", "s1"]].to_numpy(np.float32)
    pts = points()
    mm = np.memmap(CACHE, dtype=np.float16, mode="w+", shape=(len(pts), 3, N))
    S = np.zeros((len(pts), 2), np.float32)
    t0 = time.time()
    row = 0
    for k, (caseid, g) in enumerate(pts.groupby("caseid", sort=False)):
        with np.load(DATA / f"{caseid}.npz") as z:
            w = {lb: (z[f"wave__{lb}_t0"], z[f"wave__{lb}_n"], z[f"wave__{lb}_v"].astype(np.float32), float(z[f"wave__{lb}_hz"]))
                 for lb in ("ART", "ECG_II", "PLETH")}
            r = clean_readings(z["nibp_t"], z["nibp_sbp"], z["nibp_dbp"], z["nibp_map"])
        for t in g["t"].to_numpy():
            v = {lb: resample(wave_window(t0s, ns, vv, hz, t), hz) for lb, (t0s, ns, vv, hz) in w.items()}
            mm[row] = channels(v["ART"], v["ECG_II"], v["PLETH"])
            i = np.searchsorted(r.t, t, side="right") - 1
            S[row] = [(r.map[i] - 80.0) / 15.0, min(t - r.t[i], 600.0) / 300.0] if i >= 0 else [0.0, 2.0]
            row += 1
        if k % 50 == 0:
            print(f"  windows {row}/{len(pts)} ({time.time() - t0:.0f} s)", flush=True)
    mm.flush()
    pts["s0"], pts["s1"] = S[:, 0], S[:, 1]
    pts.to_parquet(meta)
    return pts, mm, S


class ArtNet(nn.Module):
    def __init__(self, c_in: int, n_out: int = len(HK)):
        super().__init__()
        layers = []
        for c_out in (16, 32, 64, 64, 128):
            layers += [nn.Conv1d(c_in, c_out, 7, padding=3), nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(4)]
            c_in = c_out
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(128 * 2 + 2, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, n_out))

    def forward(self, x, s):
        z = self.conv(x)
        return self.head(torch.cat([z.mean(dim=-1), z.amax(dim=-1), s], dim=1))


def task(pts: pd.DataFrame, label: str) -> pd.DataFrame:
    """This label's points with their row in the window store (``index``)."""
    return select(label).merge(pts.reset_index()[["index", "caseid", "t"]], on=["caseid", "t"], how="inner")


def aps(Y, P):
    return {h: float(average_precision_score(Y[Y[:, k] >= 0, k], P[Y[:, k] >= 0, k])) for k, h in enumerate(HK)}


def train_one(X, S, m: pd.DataFrame, cin: list[int], seed: int, device, epochs=15, patience=3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va = m[m["part"] == "train"], m[m["part"] == "val"]
    tri, vai = tr["index"].to_numpy(), va["index"].to_numpy()
    Ytr = tr[[f"y_{h}" for h in HK]].to_numpy(np.float32)
    Wtr = tr["w"].to_numpy(np.float32)
    Yva = va[[f"y_{h}" for h in HK]].to_numpy()
    model = ArtNet(len(cin)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ci = torch.tensor(cin)
    best, best_state, wait, hist = -1.0, None, 0, []

    def fwd_pred(idx):
        model.eval()
        out = np.zeros((idx.size, len(HK)), np.float32)
        with torch.no_grad():
            for a in range(0, idx.size, 512):
                b = idx[a:a + 512]
                x = torch.from_numpy(np.asarray(X[b], np.float32))[:, ci].to(device)
                out[a:a + 512] = torch.sigmoid(model(x, torch.from_numpy(S[b]).to(device))).cpu().numpy()
        return out

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        order = rng.permutation(tri.size)
        losses = []
        for a in range(0, order.size, 256):
            j = np.sort(order[a:a + 256])
            b = tri[j]
            x = torch.from_numpy(np.asarray(X[b], np.float32))[:, ci].to(device)
            s = torch.from_numpy(S[b]).to(device)
            y = torch.from_numpy(Ytr[j]).to(device)
            w = torch.from_numpy(Wtr[j]).to(device)
            mask = (y >= 0).float()
            loss = nn.functional.binary_cross_entropy_with_logits(model(x, s), y.clamp(min=0), reduction="none")
            loss = (loss * mask * w[:, None]).sum() / (mask * w[:, None]).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        pv = fwd_pred(vai)
        ap = aps(Yva, pv)
        score = float(np.mean(list(ap.values())))
        hist.append({"epoch": ep, "loss": float(np.mean(losses)), "val_mean": score})
        print(f"    epoch {ep}: loss {np.mean(losses):.4f}, val {ap[150]:.3f} / {ap[300]:.3f} / {ap[600]:.3f} "
              f"({time.time() - t0:.0f} s)", flush=True)
        if score > best:
            best, wait, best_pv = score, 0, pv
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    gt = va["last_map_gt75"].to_numpy()
    return {"val_auprc": aps(Yva, best_pv), "val_auprc_gt75": aps(Yva[gt], best_pv[gt]), "epochs": len(hist),
            "history": hist, "seconds": time.time() - t0, "state": best_state, "val_pred": best_pv,
            "val_keys": va[["caseid", "t"]].to_numpy()}


def run(only: set[str] | None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    pts, X, S = build_windows()
    from ioh_testbed.benchmark.stamp import git_provenance
    git = git_provenance()["commit"]
    log = OUT / "runs.jsonl"
    done = {(r["id"], r["seed"]) for r in map(json.loads, log.read_text().splitlines())} if log.exists() else set()
    for eid, cfg in EXPERIMENTS.items():
        if only and eid not in only:
            continue
        m = task(pts, cfg["label"])
        cin = CHANNELS[cfg["channels"]]
        for seed in SEEDS:
            if (eid, seed) in done:
                continue
            print(f"{eid} seed {seed}: {(m['part'] == 'train').sum()} train, {(m['part'] == 'val').sum()} val points", flush=True)
            r = train_one(X, S, m, cin, seed, device)
            torch.save(r.pop("state"), OUT / f"{eid}_s{seed}.pt")
            np.savez(OUT / f"{eid}_s{seed}_val.npz", keys=r.pop("val_keys"), pv=r.pop("val_pred"))
            r.update({"id": eid, "seed": seed, "config": cfg, "git": git, "device": str(device)})
            with log.open("a") as f:
                f.write(json.dumps(r, default=float) + "\n")
            v = r["val_auprc"]
            print(f"  val AUPRC {v[150]:.3f} / {v[300]:.3f} / {v[600]:.3f}, >75 {r['val_auprc_gt75'][300]:.3f}", flush=True)


def summary() -> pd.DataFrame:
    recs = [{"id": r["id"], "seed": r["seed"], **{f"val_{h}": r["val_auprc"][str(h)] for h in HK},
             "gt75": r["val_auprc_gt75"]["300"], "epochs": r["epochs"], "minutes": r["seconds"] / 60}
            for r in map(json.loads, (OUT / "runs.jsonl").read_text().splitlines())]
    df = pd.DataFrame(recs)
    df["val_mean"] = df[[f"val_{h}" for h in HK]].mean(axis=1)
    res = df.groupby("id", sort=False).agg(n=("seed", "size"), **{f"val_{h}": (f"val_{h}", "mean") for h in HK},
                                           val_mean=("val_mean", "mean"), sd=("val_mean", "std"), gt75=("gt75", "mean"),
                                           epochs=("epochs", "mean"), minutes=("minutes", "mean")).round(3)
    for eid in res.index:  # mean of the seeds' predictions
        fs = sorted(OUT.glob(f"{eid}_s*_val.npz"))
        p = np.mean([np.load(f)["pv"] for f in fs], axis=0)
        keys = np.load(fs[0])["keys"]
        s = pd.read_parquet(LABELS[EXPERIMENTS[eid]["label"]]).set_index(["caseid", "t"])
        Y = s.loc[list(map(tuple, keys)), [f"y_{h}" for h in HK]].to_numpy()
        res.loc[eid, "seeds_mean"] = round(float(np.mean(list(aps(Y, p).values()))), 3)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ioh-cnn-art", description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("windows", "run", "summary"))
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    if a.cmd == "windows":
        pts, _, _ = build_windows()
        print(f"{len(pts)} windows")
    elif a.cmd == "run":
        run(set(filter(None, a.only.split(","))) or None)
    else:
        print(summary().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
