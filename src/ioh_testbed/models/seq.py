"""Sequence models over the whole case: can deep learning beat gradient boosting?

Gradient boosting sees about 90 hand-made summaries of the last 10-30 minutes.
These models see the case from the recording start as a sequence of 30 s
steps, one per prediction grid time, and carry a state forward (GRU) or look
back through dilated causal convolutions (TCN). Each step summarises its bin
(t - 30 s, t]:

- each numeric track: last value carried forward, bin min and max, whether it
  was observed in the bin, minutes since its last observation
- cuff: whether a reading arrived in the bin, its SBP/DBP/MAP, the last
  reading carried forward, minutes since it
- minutes since the recording start and since intubation
- static patient data (age, sex, BMI, ASA, emergency, department)

Everything at step t uses observations at or before t only; the labels look
at readings after t, so nothing leaks. The networks are causal: a step never
sees later steps. Normalisation statistics come from training patients only.

Training signals: the K1 labels at every labelled step (optionally only the
valid ones), plus optional auxiliary regression targets that every cuff
reading provides: the MAP of the next reading and the lowest MAP in the next
10 minutes. Selection uses the mean validation AUPRC over the three horizons.

    uv run ioh-seq prepare                    # per-case step arrays (level A)
    uv run ioh-seq baseline                   # gradient boosting on the same validation points
    uv run ioh-seq run --only gru_base        # experiments -> results/models/seq/runs.jsonl
    uv run ioh-seq summary
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from torch import nn

from ioh_testbed.models.features import RANGES, static_features
from ioh_testbed.models.labels import HORIZONS_S, clean_readings

STEP_S = 30.0
# arterial-line numerics (level B), cleaned like the other tracks
ART_RANGES = {"ART_MBP": (20, 200), "ART_SBP": (30, 300), "ART_DBP": (10, 200)}
HK = [int(h) for h in HORIZONS_S]
OUT = Path("results/models/seq")


# ------------------------------------------------------------------ prepare

def _bin_numeric(t: np.ndarray, v: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """(n_steps, 5): last value carried forward, bin min, bin max, observed in
    bin, minutes since the last observation. NaN where not yet observed."""
    out = np.full((steps.size, 5), np.nan, np.float32)
    out[:, 3] = 0.0
    if t.size == 0:
        return out
    # bin k covers (steps[k] - STEP_S, steps[k]]
    hi = np.searchsorted(t, steps, side="right")
    lo = np.searchsorted(t, steps - STEP_S, side="right")
    seen = hi > 0
    out[seen, 0] = v[hi[seen] - 1]
    out[seen, 4] = np.minimum((steps[seen] - t[hi[seen] - 1]) / 60.0, 30.0)
    has = hi > lo
    out[has, 3] = 1.0
    if has.any():
        # bins are contiguous, so the segments between successive non-empty
        # bins' starts are exactly [lo, hi); cut v after the last one
        starts = lo[has]
        v2 = v[:hi[has][-1]]
        out[has, 1] = np.minimum.reduceat(v2, starts)
        out[has, 2] = np.maximum.reduceat(v2, starts)
    return out


def case_steps(z, case: dict, t_intubation: float, t_last: float, numeric_labels: list[str],
               tier2: bool = False):
    steps = np.arange(STEP_S, t_last + 1e-6, STEP_S)
    cols, names = [], []
    for lb in numeric_labels:
        lo, hi = {**RANGES, **ART_RANGES}[lb]
        if f"num__{lb}_t" in z.files:
            t, v = z[f"num__{lb}_t"].astype(float), z[f"num__{lb}_v"].astype(float)
            ok = np.isfinite(v) & (v >= lo) & (v <= hi)
            o = np.argsort(t[ok], kind="stable")
            t, v = t[ok][o], v[ok][o]
        else:
            t = v = np.empty(0)
        cols.append(_bin_numeric(t, v, steps))
        names += [f"{lb}_{s}" for s in ("last", "min", "max", "obs", "since")]
    r = clean_readings(z["nibp_t"], z["nibp_sbp"], z["nibp_dbp"], z["nibp_map"])
    cuff = np.full((steps.size, 9), np.nan, np.float32)
    hi = np.searchsorted(r.t, steps, side="right")
    lo = np.searchsorted(r.t, steps - STEP_S, side="right")
    seen = hi > 0
    j = hi[seen] - 1
    cuff[seen, 0], cuff[seen, 1], cuff[seen, 2] = r.sbp[j], r.dbp[j], r.map[j]
    cuff[seen, 3] = np.minimum((steps[seen] - r.t[j]) / 60.0, 60.0)
    new = hi > lo
    cuff[:, 4] = new
    cuff[new, 5], cuff[new, 6], cuff[new, 7] = r.sbp[hi[new] - 1], r.dbp[hi[new] - 1], r.map[hi[new] - 1]
    cuff[:, 8] = np.cumsum(new)  # readings so far
    cols.append(cuff)
    names += ["cuff_sbp", "cuff_dbp", "cuff_map", "cuff_since", "cuff_new", "cuff_new_sbp", "cuff_new_dbp",
              "cuff_new_map", "cuff_count"]
    tm = np.stack([steps / 3600.0, np.maximum(steps - t_intubation, 0) / 3600.0,
                   (steps >= t_intubation).astype(float)], axis=1).astype(np.float32)
    cols.append(tm)
    names += ["hours_since_start", "hours_since_intubation", "intubated"]
    if tier2:  # the gradient boosting inputs at every step (all from the past)
        from ioh_testbed.models.features import NUMERIC_LABELS, case_features
        nums = {lb: (z[f"num__{lb}_t"], z[f"num__{lb}_v"]) for lb in NUMERIC_LABELS if f"num__{lb}_t" in z.files}
        f = case_features(steps, r, nums, case, t_intubation).drop(columns=list(static_features(case)))
        cols.append(f.to_numpy(np.float32))
        names += [f"t2_{c}" for c in f.columns]
    st = static_features(case)
    cols.append(np.tile(np.array(list(st.values()), np.float32), (steps.size, 1)))
    names += list(st)
    # auxiliary targets: MAP of the next reading within 15 min, lowest MAP within 10 min
    aux = np.full((steps.size, 2), np.nan, np.float32)
    nxt = np.searchsorted(r.t, steps, side="right")
    ok = (nxt < r.t.size)
    ok[ok] &= r.t[nxt[ok]] - steps[ok] <= 900
    aux[ok, 0] = r.map[nxt[ok]]
    end = np.searchsorted(r.t, steps + 600, side="right")
    for k in np.flatnonzero(end > nxt):
        aux[k, 1] = r.map[nxt[k]:end[k]].min()
    return steps, np.concatenate(cols, axis=1), names, aux


def prepare(data: Path, samples: Path, split: Path, out: Path, numeric_labels: list[str], tier2: bool = False) -> None:
    out.mkdir(parents=True, exist_ok=True)
    s = pd.read_parquet(samples)
    sp = json.loads(split.read_text())
    part = {c: k for k in ("train", "val", "test") for c in sp[k]}
    index = {c["caseid"]: c for c in json.loads((data / "index.json").read_text())["cases"]}
    cases, X, A, Y, V, G, names = [], [], [], [], [], [], None
    t0 = time.time()
    for caseid, g in s.groupby("caseid"):
        with np.load(data / f"{caseid}.npz") as z:
            steps, x, names, aux = case_steps(z, index[int(caseid)], float(g["t_intubation"].iloc[0]),
                                              float(g["t"].max()), numeric_labels, tier2)
        k = np.rint(g["t"].to_numpy() / STEP_S).astype(int) - 1
        y = np.full((steps.size, len(HK)), -1, np.int8)
        valid = np.zeros(steps.size, bool)
        gt75 = np.zeros(steps.size, bool)
        y[k] = g[[f"y_{h}" for h in HK]].to_numpy()
        valid[k] = g["valid"].to_numpy()
        gt75[k] = g["last_map_gt75"].to_numpy()
        cases.append({"caseid": int(caseid), "part": part[int(caseid)], "n": int(steps.size)})
        X.append(x)
        A.append(aux)
        Y.append(y)
        V.append(valid)
        G.append(gt75)
    np.savez(out / "steps.npz", X=np.concatenate(X), A=np.concatenate(A), Y=np.concatenate(Y),
             V=np.concatenate(V), G=np.concatenate(G))
    (out / "steps.json").write_text(json.dumps({"names": names, "cases": cases}))
    print(f"prepared {len(cases)} cases, {sum(c['n'] for c in cases)} steps, {len(names)} inputs "
          f"in {time.time() - t0:.0f} s")


# ------------------------------------------------------------------ data

class SeqData:
    """Step arrays of one prepared cohort. ``extra`` adds the training cases
    of a second cohort prepared with the same inputs (more training patients);
    its validation and test cases are left out, and evaluation stays on this
    cohort's validation patients. Normalisation uses this cohort's training
    patients."""

    def __init__(self, root: Path, extra: Path | None = None):
        meta = json.loads((root / "steps.json").read_text())
        z = dict(np.load(root / "steps.npz"))
        self.names, self.cases = meta["names"], meta["cases"]
        if extra is not None:
            em = json.loads((extra / "steps.json").read_text())
            if em["names"] != self.names:
                raise SystemExit("extra cohort was prepared with different inputs")
            ez = np.load(extra / "steps.npz")
            eoff = np.concatenate([[0], np.cumsum([c["n"] for c in em["cases"]])])
            keep = [i for i, c in enumerate(em["cases"]) if c["part"] == "train"]
            idx = np.concatenate([np.arange(eoff[i], eoff[i + 1]) for i in keep])
            z = {k: np.concatenate([v, ez[k][idx]]) for k, v in z.items()}
            self.cases = self.cases + [{**em["cases"][i], "extra": True} for i in keep]
        off = np.concatenate([[0], np.cumsum([c["n"] for c in self.cases])])
        self.sl = [slice(off[i], off[i + 1]) for i in range(len(self.cases))]
        X = z["X"].astype(np.float64)
        tr = np.concatenate([np.arange(s.start, s.stop) for c, s in zip(self.cases, self.sl)
                             if c["part"] == "train" and not c.get("extra")])
        mu, sd = np.nanmean(X[tr], axis=0), np.nanstd(X[tr], axis=0)
        sd[~np.isfinite(sd) | (sd < 1e-9)] = 1.0
        mu[~np.isfinite(mu)] = 0.0
        # a missing-value flag per input that is ever missing
        self.mu, self.sd, self.mcols = mu, sd, np.flatnonzero((~np.isfinite(X[tr])).any(axis=0))
        self.X = self.transform(X)
        self.A = ((z["A"] - 80.0) / 15.0).astype(np.float32)
        self.Y, self.V, self.G = z["Y"].astype(np.float32), z["V"], z["G"]
        self.raw = {n: z["X"][:, j] for j, n in enumerate(self.names) if n in RULE_INPUTS}

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Raw step inputs to network inputs, with this cohort's normalisation."""
        X = np.asarray(X, np.float64)
        Z = np.clip(np.nan_to_num((X - self.mu) / self.sd, nan=0.0), -8, 8)
        return np.concatenate([Z, ~np.isfinite(X[:, self.mcols])], axis=1).astype(np.float32)

    def ids(self, part: str) -> list[int]:
        return [i for i, c in enumerate(self.cases) if c["part"] == part]


# ------------------------------------------------------------------ models

class GRUNet(nn.Module):
    """``static`` (column indices of the patient data) with ``static_mode``:
    "step" feeds them at every step like any input (default); "init" feeds
    them only to a small network that sets the GRU's starting state; "both"
    does both."""

    def __init__(self, n_in: int, hidden: int, layers: int = 1, dropout: float = 0.2, n_aux: int = 2,
                 static: list[int] | None = None, static_mode: str = "step"):
        super().__init__()
        self.layers, self.hidden, self.mode = layers, hidden, static_mode if static else "step"
        if self.mode != "step":
            self.register_buffer("s_idx", torch.tensor(static, dtype=torch.long))
            keep = [j for j in range(n_in) if j not in set(static)] if self.mode == "init" else list(range(n_in))
            self.register_buffer("x_idx", torch.tensor(keep, dtype=torch.long))
            self.init = nn.Sequential(nn.Linear(len(static), 64), nn.ReLU(), nn.Linear(64, layers * hidden), nn.Tanh())
            n_in = len(keep)
        self.inp = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.rnn = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.cls = nn.Linear(hidden, len(HK))
        self.reg = nn.Linear(hidden, n_aux)

    def forward(self, x):
        if self.mode == "step":
            h, _ = self.rnn(self.inp(x))
        else:
            h0 = self.init(x[:, 0, self.s_idx]).view(x.shape[0], self.layers, self.hidden).transpose(0, 1).contiguous()
            h, _ = self.rnn(self.inp(x[..., self.x_idx]), h0)
        h = self.drop(h)
        return self.cls(h), self.reg(h)


class CausalConv(nn.Module):
    def __init__(self, c: int, dilation: int, k: int = 3, dropout: float = 0.2):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(c, c, k, dilation=dilation)
        self.act = nn.Sequential(nn.ReLU(), nn.Dropout(dropout))

    def forward(self, x):  # (B, C, T)
        return x + self.act(self.conv(nn.functional.pad(x, (self.pad, 0))))


class TCNNet(nn.Module):
    """Dilated causal convolutions: receptive field 2 * (1 + 2 + ... + 2^(L-1))
    steps; with 7 layers about 4 hours."""

    def __init__(self, n_in: int, hidden: int, layers: int = 7, dropout: float = 0.2, n_aux: int = 2):
        super().__init__()
        self.inp = nn.Conv1d(n_in, hidden, 1)
        self.blocks = nn.Sequential(*[CausalConv(hidden, 2 ** i, dropout=dropout) for i in range(layers)])
        self.cls = nn.Linear(hidden, len(HK))
        self.reg = nn.Linear(hidden, n_aux)

    def forward(self, x):
        h = self.blocks(self.inp(x.transpose(1, 2))).transpose(1, 2)
        return self.cls(h), self.reg(h)


class StepNet(nn.Module):
    """No memory: the same inputs, one step at a time (control for the
    recurrence)."""

    def __init__(self, n_in: int, hidden: int, dropout: float = 0.2, n_aux: int = 2):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.cls = nn.Linear(hidden, len(HK))
        self.reg = nn.Linear(hidden, n_aux)

    def forward(self, x):
        h = self.body(x)
        return self.cls(h), self.reg(h)


def _aps(y, p, mask):
    out = {}
    for k, h in enumerate(HK):
        m = mask & (y[:, k] >= 0)
        out[h] = float(average_precision_score(y[m, k], p[m, k])) if m.any() and y[m, k].max() > 0 else None
    return out


def static_columns(d: SeqData) -> list[int]:
    """Network-input columns holding patient data (values and their missing flags)."""
    names = set(static_features({}))
    cols = [j for j, n in enumerate(d.names) if n in names]
    return cols + [len(d.names) + k for k, c in enumerate(d.mcols) if d.names[c] in names]


def build_model(cfg: dict, n_in: int, static: list[int] | None = None) -> nn.Module:
    kind, hidden, drop = cfg.get("model", "gru"), cfg.get("hidden", 64), cfg.get("dropout", 0.2)
    if kind == "gru":
        return GRUNet(n_in, hidden, cfg.get("layers", 1), drop, static=static, static_mode=cfg.get("static", "step"))
    if kind == "tcn":
        return TCNNet(n_in, hidden, cfg.get("layers", 7), drop)
    return StepNet(n_in, hidden, drop)


def predict(model, d: SeqData, ids: list[int], device) -> np.ndarray:
    """Probabilities for every step of the given cases, concatenated in order."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in ids:
            x = torch.from_numpy(d.X[d.sl[i]][None]).to(device)
            out.append(torch.sigmoid(model(x)[0])[0].cpu().numpy())
    return np.concatenate(out)


def rows(d: SeqData, ids: list[int]) -> np.ndarray:
    return np.concatenate([np.arange(d.sl[i].start, d.sl[i].stop) for i in ids])


def train(d: SeqData, cfg: dict, seed: int, device) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, va = d.ids("train"), d.ids("val")
    model = build_model(cfg, d.X.shape[1], static_columns(d)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("wd", 1e-3))
    lam = cfg.get("aux", 0.0)
    only_valid = cfg.get("train_on", "valid") == "valid"
    bs = cfg.get("batch", 8)
    vr = rows(d, va)

    def batch(ids):
        L = max(d.sl[i].stop - d.sl[i].start for i in ids)
        x = np.zeros((len(ids), L, d.X.shape[1]), np.float32)
        y = np.full((len(ids), L, len(HK)), -1.0, np.float32)
        a = np.full((len(ids), L, 2), np.nan, np.float32)
        for j, i in enumerate(ids):
            s = d.sl[i]
            n = s.stop - s.start
            x[j, :n], a[j, :n] = d.X[s], d.A[s]
            yy = d.Y[s].copy()
            if only_valid:
                yy[~d.V[s]] = -1
            y[j, :n] = yy
        return (torch.from_numpy(x).to(device), torch.from_numpy(y).to(device), torch.from_numpy(a).to(device))

    best, best_state, wait, hist = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(cfg.get("epochs", 60)):
        model.train()
        order = rng.permutation(len(tr))
        losses = []
        for k in range(0, order.size, bs):
            x, y, a = batch([tr[i] for i in order[k:k + bs]])
            logit, reg = model(x)
            m = (y >= 0).float()
            loss = (nn.functional.binary_cross_entropy_with_logits(logit, y.clamp(min=0), reduction="none") * m).sum() / m.sum().clamp(min=1)
            if lam > 0:
                am = torch.isfinite(a)
                if am.any():
                    loss = loss + lam * nn.functional.smooth_l1_loss(reg[am], a[am])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        pv = predict(model, d, va, device)
        ap = _aps(d.Y[vr], pv, d.V[vr])
        score = float(np.mean([ap[h] for h in HK]))
        hist.append({"epoch": ep, "loss": float(np.mean(losses)), "val_mean": score, **{f"val_{h}": ap[h] for h in HK}})
        if score > best:
            best, wait = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.get("patience", 6):
                break
    model.load_state_dict(best_state)
    pv = predict(model, d, va, device)
    probe = list(rng.choice(tr, size=min(120, len(tr)), replace=False))
    trr = rows(d, probe)
    pt = predict(model, d, probe, device)
    return {"val_auprc": _aps(d.Y[vr], pv, d.V[vr]), "val_auprc_gt75": _aps(d.Y[vr], pv, d.V[vr] & d.G[vr]),
            "train_auprc": _aps(d.Y[trr], pt, d.V[trr]), "epochs": len(hist), "history": hist,
            "seconds": time.time() - t0, "params": int(sum(p.numel() for p in model.parameters())),
            "state": best_state, "val_pred": pv}


# ------------------------------------------------------------------ baseline on the same points

GBM = {"learning_rate": 0.05, "max_leaf_nodes": 15, "max_iter": 200, "min_samples_leaf": 100,
       "l2_regularization": 1.0}


RULE_INPUTS = ("cuff_map", "ART_MBP_last")


def rule_baselines(d: SeqData) -> dict:
    """Risk = minus the latest pressure (cuff reading, or arterial MAP when
    the cohort has one); missing counts as lowest risk."""
    va = rows(d, d.ids("val"))
    out = {}
    for name, x in d.raw.items():
        score = -np.nan_to_num(x[va].astype(float), nan=1e3)
        p = np.repeat(score[:, None], len(HK), axis=1)
        out[f"rule_{name}"] = {"val_auprc": _aps(d.Y[va], p, d.V[va]), "val_auprc_gt75": _aps(d.Y[va], p, d.V[va] & d.G[va])}
    return out


def gbm_step_baseline(d: SeqData, seed: int = 0) -> dict:
    """Gradient boosting on the step inputs at valid points (a check that the
    step summaries are not simply weaker than the tier 2 features)."""
    tr, va = rows(d, d.ids("train")), rows(d, d.ids("val"))
    tr = tr[d.V[tr]]
    pv = np.zeros((va.size, len(HK)), np.float32)
    for k in range(len(HK)):
        m = d.Y[tr, k] >= 0
        model = HistGradientBoostingClassifier(**GBM, random_state=seed).fit(d.X[tr[m]], d.Y[tr[m], k])
        pv[:, k] = model.predict_proba(d.X[va])[:, 1]
    return {"val_auprc": _aps(d.Y[va], pv, d.V[va]), "val_auprc_gt75": _aps(d.Y[va], pv, d.V[va] & d.G[va])}


def gbm_tier2_baseline(samples: Path, features: Path, split: Path, seed: int = 0) -> dict:
    """The sprint 07-08 tier 2 model (all features, selected settings) scored
    on validation, for the same points as the sequence models."""
    s = pd.read_parquet(samples)
    s = s[s["valid"]]
    X = pd.read_parquet(features).loc[s.index]
    sp = json.loads(split.read_text())
    part = s["caseid"].map({c: k for k in ("train", "val", "test") for c in sp[k]}).to_numpy()
    Y = s[[f"y_{h}" for h in HK]].to_numpy()
    tr, va = np.flatnonzero(part == "train"), np.flatnonzero(part == "val")
    pv = np.zeros((va.size, len(HK)))
    for k in range(len(HK)):
        m = Y[tr, k] >= 0
        model = HistGradientBoostingClassifier(**GBM, random_state=seed).fit(X.iloc[tr[m]], Y[tr[m], k])
        pv[:, k] = model.predict_proba(X.iloc[va])[:, 1]
    all_ = np.ones(va.size, bool)
    keys = s[["caseid", "t"]].to_numpy()[va]
    return ({"val_auprc": _aps(Y[va], pv, all_), "val_auprc_gt75": _aps(Y[va], pv, s["last_map_gt75"].to_numpy()[va])},
            keys, pv)


def history_features(data: Path, samples: Path, art: bool) -> pd.DataFrame:
    """Tier 2 features at every valid point of a cohort; with ``art``, the same
    10-minute window statistics for the arterial MAP, SBP and DBP plus their
    30-minute mean and slope."""
    from ioh_testbed.models.features import (
        CUFF_LONG_S,
        LOOKBACK_S,
        NUMERIC_LABELS,
        SHORT_S,
        case_features,
        last_value,
        window_stats,
    )

    s = pd.read_parquet(samples)
    s = s[s["valid"]]
    index = {c["caseid"]: c for c in json.loads((data / "index.json").read_text())["cases"]}
    parts = []
    for caseid, g in s.groupby("caseid"):
        with np.load(data / f"{caseid}.npz") as z:
            nums = {lb: (z[f"num__{lb}_t"], z[f"num__{lb}_v"]) for lb in NUMERIC_LABELS if f"num__{lb}_t" in z.files}
            r = clean_readings(z["nibp_t"], z["nibp_sbp"], z["nibp_dbp"], z["nibp_map"])
            grid = g["t"].to_numpy()
            f = case_features(grid, r, nums, index[int(caseid)], float(g["t_intubation"].iloc[0]))
            if art:
                for lb, (lo, hi) in ART_RANGES.items():
                    t, v = z[f"num__{lb}_t"].astype(float), z[f"num__{lb}_v"].astype(float)
                    ok = np.isfinite(v) & (v >= lo) & (v <= hi)
                    t, v = t[ok], v[ok]
                    w, sh, lg = (window_stats(t, v, grid, sp) for sp in (LOOKBACK_S, SHORT_S, CUFF_LONG_S))
                    p = lb.lower()
                    f[f"{p}_last"] = last_value(t, v, grid, SHORT_S)
                    f[f"{p}_mean"], f[f"{p}_std"], f[f"{p}_slope"] = w["mean"], w["std"], w["slope"]
                    f[f"{p}_delta"] = sh["mean"] - w["mean"]
                    f[f"{p}_mean_30m"], f[f"{p}_slope_30m"] = lg["mean"], lg["slope"]
        f.index = g.index
        parts.append(f)
    return pd.concat(parts)


def gbm_history_baseline(data: Path, samples: Path, split: Path, art: bool, d: SeqData, seed: int = 0) -> dict:
    s = pd.read_parquet(samples)
    s = s[s["valid"]]
    X = history_features(data, samples, art).loc[s.index]
    sp = json.loads(split.read_text())
    part = s["caseid"].map({c: k for k in ("train", "val", "test") for c in sp[k]}).to_numpy()
    Y = s[[f"y_{h}" for h in HK]].to_numpy()
    tr, va = np.flatnonzero(part == "train"), np.flatnonzero(part == "val")
    pv = np.zeros((va.size, len(HK)))
    for k in range(len(HK)):
        m = Y[tr, k] >= 0
        model = HistGradientBoostingClassifier(**GBM, random_state=seed).fit(X.iloc[tr[m]], Y[tr[m], k])
        pv[:, k] = model.predict_proba(X.iloc[va])[:, 1]
    keys = s[["caseid", "t"]].to_numpy()[va]
    res = {"val_auprc": _aps(Y[va], pv, np.ones(va.size, bool)),
           "val_auprc_gt75": _aps(Y[va], pv, s["last_map_gt75"].to_numpy()[va]), "n_features": X.shape[1]}
    return res, keys, pv


def gbm_more_baseline(samples: Path, features: Path, split: Path, extra_data: Path, extra_samples: Path,
                      extra_split: Path, seed: int = 0):
    """Tier 2 gradient boosting given the same extra training patients as the
    ``*_more`` networks (the arterial-line cohort's training cases, level-A
    features and cuff labels), so a gain from more data is not credited to
    the network alone. Validation stays on this cohort."""
    s = pd.read_parquet(samples)
    s = s[s["valid"]]
    X = pd.read_parquet(features).loc[s.index]
    sp = json.loads(split.read_text())
    part = s["caseid"].map({c: k for k in ("train", "val", "test") for c in sp[k]}).to_numpy()
    es = pd.read_parquet(extra_samples)
    es = es[es["valid"]]
    esp = json.loads(extra_split.read_text())
    es = es[es["caseid"].isin(set(esp["train"]))]
    EX = history_features(extra_data, extra_samples, art=False).loc[es.index][X.columns]
    Y = s[[f"y_{h}" for h in HK]].to_numpy()
    EY = es[[f"y_{h}" for h in HK]].to_numpy()
    tr, va = np.flatnonzero(part == "train"), np.flatnonzero(part == "val")
    Xtr, Ytr = pd.concat([X.iloc[tr], EX], ignore_index=True), np.concatenate([Y[tr], EY])
    pv = np.zeros((va.size, len(HK)))
    for k in range(len(HK)):
        m = Ytr[:, k] >= 0
        model = HistGradientBoostingClassifier(**GBM, random_state=seed).fit(Xtr[m], Ytr[m, k])
        pv[:, k] = model.predict_proba(X.iloc[va])[:, 1]
    keys = s[["caseid", "t"]].to_numpy()[va]
    res = {"val_auprc": _aps(Y[va], pv, np.ones(va.size, bool)),
           "val_auprc_gt75": _aps(Y[va], pv, s["last_map_gt75"].to_numpy()[va]),
           "train_cases": int(len(set(s["caseid"].to_numpy()[tr])) + es["caseid"].nunique())}
    return res, keys, pv


def compare(d: SeqData, out: Path, exp: str, ref: str, n_boot: int = 1000, seed: int = 0) -> dict:
    """Paired patient bootstrap of the mean validation AUPRC difference between
    an experiment's seed ensemble and a gradient-boosting reference
    (``{ref}_val.npz``), on the points both score."""
    va = rows(d, d.ids("val"))
    p = np.mean([np.load(f) for f in sorted(out.glob(f"{exp}_s*_val.npy"))], axis=0)
    g = np.load(out / f"{ref}_val.npz")
    pos = {r: i for i, r in enumerate(va)}
    idx = np.array([pos[r] for r in g["rows"]])
    a, b, y, gt = p[idx], g["pv"], d.Y[g["rows"]], d.G[g["rows"]]
    case_of = np.repeat(np.arange(len(d.cases)), [c["n"] for c in d.cases])[g["rows"]]
    cases = np.unique(case_of)
    members = [np.flatnonzero(case_of == c) for c in cases]
    allm = np.ones(len(idx), bool)

    def diff(sel, mask):
        da, db = _aps(y[sel], a[sel], mask[sel]), _aps(y[sel], b[sel], mask[sel])
        return np.mean(list(da.values())) - np.mean(list(db.values())), da[300] - db[300]

    rng = np.random.default_rng(seed)
    point = {"mean": diff(np.arange(len(idx)), allm)[0], "gt75_300": diff(np.arange(len(idx)), gt)[1]}
    boot = {"mean": [], "gt75_300": []}
    for _ in range(n_boot):
        sel = np.concatenate([members[i] for i in rng.integers(0, len(cases), len(cases))])
        boot["mean"].append(diff(sel, allm)[0])
        boot["gt75_300"].append(diff(sel, gt)[1])
    return {k: {"diff": round(float(point[k]), 4), "ci95": [round(float(np.nanpercentile(v, q)), 4) for q in (2.5, 97.5)],
                "p_le_0": round(float(np.mean(np.array(v) <= 0)), 4)} for k, v in boot.items()} | {
        "exp": exp, "ref": ref, "val_cases": len(cases), "n_boot": n_boot}


def step_rows(d: SeqData, keys: np.ndarray) -> np.ndarray:
    """Step-array row of each (caseid, t)."""
    start = {c["caseid"]: s.start for c, s in zip(d.cases, d.sl)}
    return np.array([start[int(c)] + round(t / STEP_S) - 1 for c, t in keys])


def ensembles(d: SeqData, out: Path, ids: list[str]) -> dict:
    """Mean of the seeds per experiment, and a fixed 50/50 average with the
    tier 2 gradient boosting where its validation predictions exist."""
    va = rows(d, d.ids("val"))
    res = {}
    gb = out / "gbm_tier2_val.npz"
    g = np.load(gb) if gb.exists() else None
    for e in ids:
        preds = [np.load(f) for f in sorted(out.glob(f"{e}_s*_val.npy"))]
        if not preds:
            continue
        p = np.mean(preds, axis=0)
        res[f"{e}_seeds"] = {"n": len(preds), "val_auprc": _aps(d.Y[va], p, d.V[va]),
                             "val_auprc_gt75": _aps(d.Y[va], p, d.V[va] & d.G[va])}
        if g is not None:
            pos = {r: i for i, r in enumerate(va)}
            idx = np.array([pos[r] for r in g["rows"]])
            blend = 0.5 * p[idx] + 0.5 * g["pv"]
            y, gt = d.Y[g["rows"]], d.G[g["rows"]]
            res[f"{e}_seeds+gbm"] = {"val_auprc": _aps(y, blend, np.ones(len(idx), bool)),
                                     "val_auprc_gt75": _aps(y, blend, gt)}
    return res


# ------------------------------------------------------------------ experiments

SEEDS = (0, 1, 2)
EXPERIMENTS: list[dict] = [
    {"id": "step_base", "model": "step", "hidden": 128, "note": "no memory, same inputs"},
    {"id": "gru_base", "model": "gru", "hidden": 64},
    {"id": "gru_aux", "model": "gru", "hidden": 64, "aux": 0.5, "note": "plus next-reading MAP targets"},
    {"id": "gru_all", "model": "gru", "hidden": 64, "aux": 0.5, "train_on": "all",
     "note": "also learn from labelled steps that are not valid for evaluation"},
    {"id": "gru_big", "model": "gru", "hidden": 128, "layers": 2, "aux": 0.5, "train_on": "all"},
    {"id": "tcn_aux", "model": "tcn", "hidden": 64, "aux": 0.5, "train_on": "all"},
    {"id": "gru_big_aux", "model": "gru", "hidden": 128, "layers": 2, "aux": 0.5},
    {"id": "gru_huge", "model": "gru", "hidden": 256, "layers": 2, "aux": 0.5, "dropout": 0.3},
    {"id": "gru_big_more", "model": "gru", "hidden": 128, "layers": 2, "aux": 0.5,
     "extra": "data/models_b/seq_cuff_a", "note": "plus the arterial-line cohort's training patients, level-A inputs"},
    {"id": "gru_huge_more", "model": "gru", "hidden": 256, "layers": 2, "aux": 0.5, "dropout": 0.3,
     "extra": "data/models_b/seq_cuff_a"},
    {"id": "gru_big_init", "model": "gru", "hidden": 128, "layers": 2, "aux": 0.5, "static": "init",
     "note": "patient data only sets the starting state (compare gru_big_aux: patient data at every step)"},
    {"id": "gru_big_initstep", "model": "gru", "hidden": 128, "layers": 2, "aux": 0.5, "static": "both"},
    {"id": "gru_big_more_t2", "model": "gru", "hidden": 128, "layers": 2, "aux": 0.5,
     "extra": "data/models_b/seq_cuff_a_t2", "note": "hybrid (tier 2 features at every step) plus the extra patients; run on seq_t2"},
]


def run(root: Path, only: set[str] | None, out: Path, seeds=SEEDS) -> None:
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")  # small sequences: CPU is as fast as MPS and leaves memory free
    cache: dict = {}
    log = out / "runs.jsonl"
    done = {(r["id"], r["seed"]) for r in map(json.loads, log.read_text().splitlines())} if log.exists() else set()
    from ioh_testbed.benchmark.stamp import git_provenance
    git = git_provenance()["commit"]
    for cfg in EXPERIMENTS:
        if only and cfg["id"] not in only:
            continue
        for seed in cfg.get("seeds", seeds):
            if (cfg["id"], seed) in done:
                continue
            print(f"{cfg['id']} seed {seed} ...", flush=True)
            key = cfg.get("extra")
            if key not in cache:
                cache.clear()
                cache[key] = SeqData(root, Path(key) if key else None)
            d = cache[key]
            r = train(d, cfg, seed, device)
            torch.save(r.pop("state"), out / f"{cfg['id']}_s{seed}.pt")
            np.save(out / f"{cfg['id']}_s{seed}_val.npy", r.pop("val_pred"))
            r.update({"id": cfg["id"], "seed": seed, "config": cfg, "git": git, "data": str(root)})
            with log.open("a") as f:
                f.write(json.dumps(r, default=float) + "\n")
            v = r["val_auprc"]
            print(f"  val AUPRC {v[150]:.3f} / {v[300]:.3f} / {v[600]:.3f}, >75 {r['val_auprc_gt75'][300]:.3f}, "
                  f"train {r['train_auprc'][300]:.3f}, {r['epochs']} ep ({r['seconds']:.0f} s)", flush=True)


def summary(out: Path) -> pd.DataFrame:
    recs = []
    for r in map(json.loads, (out / "runs.jsonl").read_text().splitlines()):
        recs.append({"id": r["id"], "seed": r["seed"], **{f"val_{h}": r["val_auprc"][str(h)] for h in HK},
                     "gt75": r["val_auprc_gt75"]["300"], "train_300": r["train_auprc"]["300"],
                     "epochs": r.get("epochs"), "minutes": r["seconds"] / 60})
    df = pd.DataFrame(recs)
    df["val_mean"] = df[[f"val_{h}" for h in HK]].mean(axis=1)
    return df.groupby("id", sort=False).agg(
        n=("seed", "size"), val_150=("val_150", "mean"), val_300=("val_300", "mean"), val_600=("val_600", "mean"),
        val_mean=("val_mean", "mean"), sd_mean=("val_mean", "std"), gt75=("gt75", "mean"),
        train_300=("train_300", "mean"), epochs=("epochs", "mean"), minutes=("minutes", "mean")).round(3)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ioh-seq", description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("prepare", "baseline", "gbm-more", "compare", "run", "summary", "ensemble"))
    ap.add_argument("--data", type=Path, default=Path("data/models"))
    ap.add_argument("--samples", type=Path, default=Path("data/models/samples.parquet"))
    ap.add_argument("--split", type=Path, default=Path("sprints/07-08_models/split.json"))
    ap.add_argument("--root", type=Path, default=Path("data/models/seq"), help="prepared step arrays")
    ap.add_argument("--numerics", default=",".join(RANGES), help="numeric track labels to use")
    ap.add_argument("--tier2", action="store_true", help="also give every step the tier 2 features")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--only", default="")
    ap.add_argument("--extra-data", type=Path, default=Path("data/models_b"))
    ap.add_argument("--extra-split", type=Path, default=Path("sprints/09-10_beyond_gbm/split_b.json"))
    ap.add_argument("--ref", default="gbm_tier2", help="compare: reference predictions {ref}_val.npz")
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        prepare(args.data, args.samples, args.split, args.root, args.numerics.split(","), args.tier2)
    elif args.cmd == "baseline":
        d = SeqData(args.root)
        res = {**rule_baselines(d), "gbm_on_step_inputs": gbm_step_baseline(d)}
        tier2 = args.data / "features_tier2.parquet"
        if tier2.exists() and args.samples.name == "samples.parquet":
            res["gbm_tier2"], keys, pv = gbm_tier2_baseline(args.samples, tier2, args.split)
        else:
            art = any(n.startswith("ART_") for n in d.names)
            res["gbm_tier2"], keys, pv = gbm_history_baseline(args.data, args.samples, args.split, art, d)
        args.out.mkdir(parents=True, exist_ok=True)
        np.savez(args.out / "gbm_tier2_val.npz", rows=step_rows(d, keys), pv=pv)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "baseline.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
    elif args.cmd == "gbm-more":
        d = SeqData(args.root)
        res, keys, pv = gbm_more_baseline(args.samples, args.data / "features_tier2.parquet", args.split,
                                          args.extra_data, args.extra_data / "samples.parquet", args.extra_split)
        np.savez(args.out / "gbm_tier2_more_val.npz", rows=step_rows(d, keys), pv=pv)
        (args.out / "baseline_more.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
    elif args.cmd == "compare":
        d = SeqData(args.root)
        res = [compare(d, args.out, e, args.ref) for e in args.only.split(",")]
        with (args.out / "compare.jsonl").open("a") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
                print(json.dumps(r))
    elif args.cmd == "run":
        run(args.root, set(filter(None, args.only.split(","))) or None, args.out)
    elif args.cmd == "ensemble":
        ids = [e["id"] for e in EXPERIMENTS if not args.only or e["id"] in args.only.split(",")]
        res = ensembles(SeqData(args.root), args.out, ids)
        (args.out / "ensembles.json").write_text(json.dumps(res, indent=1))
        for k, v in res.items():
            a = v["val_auprc"]
            print(f"{k:28s} {a[150]:.3f} / {a[300]:.3f} / {a[600]:.3f}  mean {np.mean(list(a.values())):.3f}  "
                  f">75 {v['val_auprc_gt75'][300]:.3f}")
    else:
        print(summary(args.out).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
