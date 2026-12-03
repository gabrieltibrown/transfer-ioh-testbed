"""Model server: the tier 1-3 K1 models behind the stub's HTTP contract.

``ioh-model --model rule|gbm|cnn`` replaces ``ioh-stub``. The Flink job runs
in raw mode and sends, per case and grid time, the recent raw records of the
labels this model asks for (``GET /profile``); the server turns them into the
model's input with the same code the trainer used and answers with the risk
for each horizon. ``risk`` is the 5-min horizon.

Per case it keeps the EtCO2 history (to detect intubation, which tier 2 needs
as "minutes since intubation") and looks up static data (age, sex, BMI, ASA,
emergency, department) in the cohort index by the numeric part of the case
key. Live runs must therefore start at the beginning of a recording.

Responses carry the stub's timing fields (``t_recv``, ``t_start``,
``t_done``, ``queue_wait_ms``, ``service_ms``) so the existing analysis
works, plus ``cpu_ms`` and ``request_bytes``. ``/stats`` adds service-time
percentiles, peak RSS, model load time and the first request's service time.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pickle
import re
import resource
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ioh_testbed.inference.stub import Stats
from ioh_testbed.models.features import NUMERIC_LABELS, case_features
from ioh_testbed.models.labels import HORIZONS_S, clean_readings, intubation_time

MODELS_DIR = Path("sprints/07-08_models/models")
INDEX = Path("data/models/index.json")
SLIDE_MS = 30_000
NIBP = {"sbp": "NIBP_SBP", "dbp": "NIBP_DBP", "map": "NIBP_MBP"}
CUFF_LOOKBACK_MS = 1_800_000
NUMERIC_LOOKBACK_MS = 600_000
WAVE_LOOKBACK_MS = 60_000
STEP_LOOKBACK_MS = 30_000
STEP_S = STEP_LOOKBACK_MS / 1000.0
GRU_ROOT, GRU_WEIGHTS, GRU_EXP = Path("data/models/seq"), Path("results/models/seq/gru_big_more_s0.pt"), "gru_big_more"

PROFILES = {
    "rule": {**{v: CUFF_LOOKBACK_MS for v in NIBP.values()}},
    "gbm": {**{v: CUFF_LOOKBACK_MS for v in NIBP.values()}, **{lb: NUMERIC_LOOKBACK_MS for lb in NUMERIC_LABELS}},
    "cnn": {**{v: CUFF_LOOKBACK_MS for v in NIBP.values()}, "ECG_II": WAVE_LOOKBACK_MS, "PLETH": WAVE_LOOKBACK_MS},
    # the GRU keeps its own memory per case, so it only needs the newest step
    "gru": {**{v: STEP_LOOKBACK_MS for v in NIBP.values()}, **{lb: STEP_LOOKBACK_MS for lb in NUMERIC_LABELS}},
}


# ------------------------------------------------------------------ request -> arrays

def numeric_series(series: dict, label: str) -> tuple[np.ndarray, np.ndarray]:
    s = series.get(label)
    if not s:
        return np.empty(0), np.empty(0)
    t = np.asarray(s["tMs"], dtype=float) / 1000.0
    v = np.array([np.nan if x is None else x for x in s["v"]], dtype=float)
    return t, v


def wave_segments(series: dict, label: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Packets as the (t0s, ns, values) segments ``cnn.wave_window`` reads."""
    s = series.get(label)
    if not s or not s.get("packets"):
        return np.empty(0), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32), 0.0
    pk = s["packets"]
    t0 = np.array([p["t0Ms"] / 1000.0 for p in pk])
    vals = [np.array([np.nan if x is None else x for x in p["v"]], dtype=np.float32) for p in pk]
    return t0, np.array([v.size for v in vals], dtype=np.int64), np.concatenate(vals), float(pk[0]["hz"])


def readings_from(series: dict):
    cols = {k: numeric_series(series, lb) for k, lb in NIBP.items()}
    t = cols["map"][0]
    if t.size == 0 or any(cols[k][0].size != t.size or not np.array_equal(cols[k][0], t) for k in cols):
        # components arrive as one reading group; join on time if they ever differ
        common = np.intersect1d(np.intersect1d(cols["sbp"][0], cols["dbp"][0]), cols["map"][0])
        pick = {k: cols[k][1][np.searchsorted(cols[k][0], common)] for k in cols}
        return clean_readings(common, pick["sbp"], pick["dbp"], pick["map"])
    return clean_readings(t, cols["sbp"][1], cols["dbp"][1], cols["map"][1])


class CaseState:
    """What the server remembers per case between requests."""

    def __init__(self, static: dict):
        self.static = static
        self.etco2: dict[float, float] = {}
        self.t_intubation: float | None = None
        self.lock = threading.Lock()

    def update_intubation(self, t: np.ndarray, v: np.ndarray) -> float | None:
        with self.lock:
            if self.t_intubation is None:
                for ti, vi in zip(t.tolist(), v.tolist()):
                    self.etco2[ti] = vi
                ts = np.array(sorted(self.etco2))
                self.t_intubation = intubation_time(ts, np.array([self.etco2[x] for x in ts]))
                if self.t_intubation is not None:
                    self.etco2.clear()  # found once; history no longer needed
            return self.t_intubation


# ------------------------------------------------------------------ models

HORIZONS = tuple(int(h) for h in HORIZONS_S)


def _json_num(v: float | None) -> float | None:
    return None if v is None or not np.isfinite(v) else float(v)


class Model:
    name = ""
    horizons = HORIZONS

    def predict(self, t: float, series: dict, state: CaseState) -> dict[int, float]:
        raise NotImplementedError


class RuleModel(Model):
    name = "rule"

    def __init__(self, models_dir: Path):
        self.platt = json.loads((models_dir / "rule_last_map.json").read_text())["platt"]

    def predict(self, t, series, state):
        r = readings_from(series)
        i = np.searchsorted(r.t, t, side="right") - 1
        if i < 0:
            return {h: float("nan") for h in self.horizons}
        score = -float(r.map[i])
        return {h: float(1.0 / (1.0 + np.exp(-(self.platt[str(h)]["a"] * score + self.platt[str(h)]["b"]))))
                for h in self.horizons}


class GbmModel(Model):
    name = "gbm"

    def __init__(self, models_dir: Path, variant: str = "gbm_no_timing"):
        self.models = {}
        for h in self.horizons:
            d = pickle.loads((models_dir / f"{variant}_h{h}.pkl").read_bytes())
            self.models[h] = d["model"]
            self.features = d["features"]
        self.variant = variant

    def features_at(self, t, series, state):
        r = readings_from(series)
        nums = {lb: numeric_series(series, lb) for lb in NUMERIC_LABELS if lb in series}
        t_int = state.update_intubation(*nums.get("ETCO2", (np.empty(0), np.empty(0))))
        f = case_features(np.array([t]), r, nums, state.static, t_int if t_int is not None else np.nan)
        return f[self.features]

    def predict(self, t, series, state):
        x = self.features_at(t, series, state)
        return {h: float(m.predict_proba(x)[0, 1]) for h, m in self.models.items()}


class CnnModel(Model):
    name = "cnn"

    def __init__(self, models_dir: Path):
        import torch

        from ioh_testbed.models.cnn import WaveNet
        self.torch = torch
        torch.set_num_threads(1)
        ck = torch.load(models_dir / "cnn.pt", map_location="cpu")
        self.net = WaveNet()
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()

    def predict(self, t, series, state):
        from ioh_testbed.models.cnn import ECG_HZ, PLETH_HZ, prepare_window, scalars, wave_window
        r = readings_from(series)
        i = np.searchsorted(r.t, t, side="right") - 1
        last_map = float(r.map[i]) if i >= 0 else np.nan
        since = float(t - r.t[i]) if i >= 0 else np.nan
        e0, en, ev, _ = wave_segments(series, "ECG_II")
        p0, pn, pv, _ = wave_segments(series, "PLETH")
        x = prepare_window(wave_window(e0, en, ev, ECG_HZ, t), wave_window(p0, pn, pv, PLETH_HZ, t))
        s = scalars(np.array([last_map]), np.array([since]))
        with self.torch.no_grad():
            out = self.torch.sigmoid(self.net(self.torch.from_numpy(x[None]), self.torch.from_numpy(s))).numpy()[0]
        return {h: float(out[k]) for k, h in enumerate(self.horizons)}


class GruModel(Model):
    """The sprint 09-10 GRU (one seed), served step by step: each request
    carries the last 30 s; the case's state keeps the GRU memory, the last
    value and time of every signal, the last cuff reading and the reading
    count, so one request advances the network by exactly one step with the
    same inputs ``seq.case_steps`` builds offline."""

    name = "gru"

    def __init__(self, models_dir: Path):
        import torch

        from ioh_testbed.models.seq import EXPERIMENTS, SeqData, build_model, static_columns
        self.torch = torch
        torch.set_num_threads(1)
        norm = GRU_WEIGHTS.with_name("gru_norm.npz")
        if not norm.exists():  # once: the training normalisation, so serving never loads the training set
            d = SeqData(GRU_ROOT)
            np.savez(norm, mu=d.mu, sd=d.sd, mcols=d.mcols, names=np.array(d.names), static=np.array(static_columns(d)),
                     n_in=d.X.shape[1])
            del d
        with np.load(norm) as z:
            self.mu, self.sd, self.mcols, self.names = z["mu"], z["sd"], z["mcols"], z["names"].tolist()
            static, n_in = z["static"].tolist(), int(z["n_in"])
        cfg = next(e for e in EXPERIMENTS if e["id"] == GRU_EXP)
        self.net = build_model(cfg, n_in, static)
        self.net.load_state_dict(torch.load(GRU_WEIGHTS, map_location="cpu"))
        self.net.eval()
        self.numeric = [n[: -len("_last")] for n in self.names if n.endswith("_last")]

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = np.clip(np.nan_to_num((X - self.mu) / self.sd, nan=0.0), -8, 8)
        return np.concatenate([Z, ~np.isfinite(X[:, self.mcols])], axis=1).astype(np.float32)

    def step_inputs(self, t: float, series: dict, state: CaseState) -> np.ndarray:
        from ioh_testbed.models.features import RANGES, static_features
        g = state.gru
        row: list[float] = []
        for lb in self.numeric:
            tt, vv = numeric_series(series, lb)
            lo, hi = RANGES[lb]
            ok = np.isfinite(vv) & (vv >= lo) & (vv <= hi) & (tt <= t)
            tt, vv = tt[ok], vv[ok]
            inb = tt > t - 30.0
            if tt.size:
                j = int(np.argmax(tt))
                if lb not in g["last"] or tt[j] >= g["last"][lb][0]:
                    g["last"][lb] = (float(tt[j]), float(vv[j]))
            last = g["last"].get(lb)
            row += [last[1] if last else np.nan, float(vv[inb].min()) if inb.any() else np.nan,
                    float(vv[inb].max()) if inb.any() else np.nan, float(inb.any()),
                    min((t - last[0]) / 60.0, 30.0) if last else np.nan]
        r = readings_from(series)
        m = (r.t <= t) & (r.t > t - 30.0)
        if (r.t <= t).any():
            i = int(np.flatnonzero(r.t <= t)[-1])
            if g["cuff"] is None or r.t[i] >= g["cuff"][0]:
                g["cuff"] = (float(r.t[i]), float(r.sbp[i]), float(r.dbp[i]), float(r.map[i]))
        new = bool(m.any())
        g["count"] += int(new)
        c = g["cuff"]
        j = int(np.flatnonzero(m)[-1]) if new else -1
        row += [c[1] if c else np.nan, c[2] if c else np.nan, c[3] if c else np.nan,
                min((t - c[0]) / 60.0, 60.0) if c else np.nan, float(new),
                float(r.sbp[j]) if new else np.nan, float(r.dbp[j]) if new else np.nan,
                float(r.map[j]) if new else np.nan, float(g["count"])]
        t_int = state.update_intubation(*numeric_series(series, "ETCO2"))
        ti = t_int if t_int is not None else np.inf
        # the replay shifts case time to wall time; the first request is the first 30 s step
        row += [(t - g["t0"] + STEP_S) / 3600.0, max(t - ti, 0.0) / 3600.0 if np.isfinite(ti) else 0.0, float(t >= ti)]
        row += list(static_features(state.static).values())
        return np.asarray(row, np.float64)[None]

    def predict(self, t, series, state):
        torch = self.torch
        with state.lock:
            if getattr(state, "gru", None) is None:
                state.gru = {"h": None, "last": {}, "cuff": None, "count": 0, "t0": t, "t_last": -np.inf, "risks": None}
            if t <= state.gru["t_last"]:  # a repeated window must not advance the memory twice
                return state.gru["risks"]
        x = self.transform(self.step_inputs(t, series, state))
        with torch.no_grad():
            z = self.net.inp(torch.from_numpy(x)[None])
            out, h = self.net.rnn(z, state.gru["h"])
            state.gru["h"] = h
            p = torch.sigmoid(self.net.cls(out[0, -1])).numpy()
        state.gru["t_last"], state.gru["risks"] = t, {h_: float(p[k]) for k, h_ in enumerate(self.horizons)}
        return state.gru["risks"]


def load_model(name: str, models_dir: Path) -> Model:
    return {"rule": RuleModel, "gbm": GbmModel, "cnn": CnnModel, "gru": GruModel}[name](models_dir)


def load_static(index_path: Path) -> dict[int, dict]:
    if not index_path.exists():
        return {}
    return {int(c["caseid"]): c for c in json.loads(index_path.read_text())["cases"]}


def case_number(case_id: str) -> int | None:
    m = re.match(r"\d+", str(case_id))
    return int(m.group()) if m else None


# ------------------------------------------------------------------ app

class ServerStats(Stats):
    def __init__(self) -> None:
        super().__init__()
        self.service_ms_recent: deque = deque(maxlen=20_000)
        self.cpu_ms_sum = 0.0
        self.request_bytes_sum = 0
        self.first_service_ms: float | None = None
        self.errors = 0

    def snapshot(self) -> dict:
        d = super().snapshot()
        s = np.array(self.service_ms_recent) if self.service_ms_recent else None
        d.update({
            "service_ms_p50": float(np.percentile(s, 50)) if s is not None else None,
            "service_ms_p99": float(np.percentile(s, 99)) if s is not None else None,
            "cpu_ms_mean": self.cpu_ms_sum / self.served if self.served else 0.0,
            "request_bytes_mean": self.request_bytes_sum / self.served if self.served else 0.0,
            "first_service_ms": self.first_service_ms,
            "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024),
            "errors": self.errors,
        })
        return d


def make_app(model_name: str, models_dir: Path = MODELS_DIR, index_path: Path = INDEX, workers: int = 2,
             queue_max: int = 1000) -> FastAPI:
    t0 = time.time()
    model = load_model(model_name, models_dir)
    load_s = time.time() - t0
    static = load_static(index_path)
    cases: dict[str, CaseState] = {}
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="model")
    sem = asyncio.Semaphore(workers)
    stats = ServerStats()
    app = FastAPI(title=f"ioh model server ({model_name})")
    app.state.stats = stats

    def state_for(case_id: str) -> CaseState:
        st = cases.get(case_id)
        if st is None:
            st = cases.setdefault(case_id, CaseState(static.get(case_number(case_id), {})))
        return st

    def run(t: float, series: dict, case_id: str):
        c0 = time.thread_time()
        w0 = time.perf_counter()
        st = state_for(case_id)
        risks = model.predict(t, series, st)
        return risks, (time.perf_counter() - w0) * 1000.0, (time.thread_time() - c0) * 1000.0, st.t_intubation

    @app.post("/predict")
    async def predict(request: Request):
        t_recv = time.time()
        stats.requests += 1
        if stats.queued >= queue_max:
            stats.rejected += 1
            return JSONResponse(status_code=503, content={"status": "rejected", "t_recv": t_recv, "queued": stats.queued})
        raw = await request.body()
        body = json.loads(raw)
        stats.queued += 1
        stats.max_queued = max(stats.max_queued, stats.queued)
        async with sem:
            stats.queued -= 1
            stats.in_flight += 1
            stats.max_in_flight = max(stats.max_in_flight, stats.in_flight)
            t_start = time.time()
            try:
                risks, service_ms, cpu_ms, t_int = await asyncio.get_running_loop().run_in_executor(
                    pool, run, body["windowEndMs"] / 1000.0, body.get("series") or {}, str(body["caseId"]))
            except Exception as e:  # noqa: BLE001
                stats.in_flight -= 1
                stats.errors += 1
                return JSONResponse(status_code=500, content={"status": "error", "error": repr(e)})
            t_done = time.time()
            stats.in_flight -= 1
        queue_wait_ms = (t_start - t_recv) * 1000.0
        stats.served += 1
        if stats.first_service_ms is None:
            stats.first_service_ms = service_ms
        stats.service_ms_sum += service_ms
        stats.service_ms_recent.append(service_ms)
        stats.queue_wait_ms_sum += queue_wait_ms
        stats.queue_wait_ms_max = max(stats.queue_wait_ms_max, queue_wait_ms)
        stats.cpu_ms_sum += cpu_ms
        stats.request_bytes_sum += len(raw)
        r300 = risks.get(300)
        return {
            "status": "ok", "model": model_name,
            "risk": _json_num(r300),
            "risks": {str(h): _json_num(v) for h, v in risks.items()},
            "t_intubation_s": t_int,
            "t_recv": t_recv, "t_start": t_start, "t_done": t_done,
            "queue_wait_ms": queue_wait_ms, "service_ms": service_ms, "cpu_ms": cpu_ms,
            "request_bytes": len(raw), "workers": workers,
        }

    @app.get("/profile")
    async def profile():
        return {"model": model_name, "slide_ms": SLIDE_MS, "raw": PROFILES[model_name]}

    @app.get("/config")
    async def config():
        return {"model": model_name, "models_dir": str(models_dir), "workers": workers, "queue_max": queue_max,
                "load_s": load_s, "static_cases": len(static),
                "variant": getattr(model, "variant", None)}

    @app.get("/stats")
    async def get_stats():
        return {**stats.snapshot(), "model": model_name, "load_s": load_s, "cases": len(cases)}

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    return app


def raw_arg(model_name: str) -> str:
    """The Flink job's ``--raw`` value for a model."""
    return ",".join(f"{k}:{v}" for k, v in PROFILES[model_name].items())


def main(argv=None) -> int:
    import uvicorn

    ap = argparse.ArgumentParser(prog="ioh-model", description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, choices=sorted(PROFILES))
    ap.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    ap.add_argument("--index", type=Path, default=INDEX)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--queue-max", type=int, default=1000)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    app = make_app(args.model, args.models_dir, args.index, args.workers, args.queue_max)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning", access_log=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
