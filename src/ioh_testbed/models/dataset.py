"""Build the level-A training cohort from VitalDB.

Monitoring level A (the K1 concept, 2026-10-14): non-invasive cuff pressure
plus continuous standard monitoring, no arterial line. Per accepted case one
compressed ``data/models/{caseid}.npz`` holds:

- the de-duplicated NIBP readings (``nibp_t``, ``nibp_sbp``, ``nibp_dbp``,
  ``nibp_map``). Solar8000 repeats the last reading every 2 s and carries no
  measurement time, so a reading is a change in the (SBP, DBP, MAP) triple,
  timed at its first appearance. Two identical consecutive readings merge
  into one; that undercount is accepted and documented.
- the raw numeric observations listed in ``NUMERICS`` (``num__{label}_t``,
  ``num__{label}_v``), not resampled
- ECG II at 500 Hz and pleth decimated to 125 Hz by integer stride, the way
  replay emits them (``wave__{label}_t0``/``_n``/``_v``/``_hz``): contiguous
  segments, physical units, float16

Times are seconds from the recording start (VitalDB ``casestart`` = 0, the
time base of ``anestart``/``aneend`` in the clinical table). The Parquet file
is deleted once extracted. ``data/`` is gitignored; only the split is
committed.

    uv run ioh-dataset --n-cases 800
    uv run ioh-dataset --split-only        # rewrite the split from the index
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import random
import shutil
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ioh_testbed.replay.packetize import group_readings
from ioh_testbed.replay.reader import read_vitaldb_case

API = "https://api.vitaldb.net"

NIBP = {"sbp": "Solar8000/NIBP_SBP", "dbp": "Solar8000/NIBP_DBP", "map": "Solar8000/NIBP_MBP"}
NUMERICS = {
    "HR": "Solar8000/HR",
    "SPO2": "Solar8000/PLETH_SPO2",
    "PLETH_HR": "Solar8000/PLETH_HR",
    "ETCO2": "Solar8000/ETCO2",
    "RR": "Solar8000/RR_CO2",
    "BIS": "BIS/BIS",
    "TV": "Primus/TV",
    "MV": "Primus/MV",
    "PEEP": "Primus/PEEP_MBAR",
    "PIP": "Primus/PIP_MBAR",
}
WAVES = {"ECG_II": ("SNUADC/ECG_II", 500.0), "PLETH": ("SNUADC/PLETH", 125.0)}

REQUIRED_TRACKS = ("Solar8000/NIBP_MBP", "SNUADC/ECG_II", "SNUADC/PLETH", "Solar8000/ETCO2")
EXCLUDED_TRACKS = ("SNUADC/ART",)  # level A: no arterial line

# Level B: the same plus an arterial line, kept as its numerics and as a 100 Hz
# waveform (beat-level pressure needs no more). ECG is stored at 100 Hz too: the
# level-A diagnosis found no value in its raw shape, and 500 Hz would not fit
# on disk for a second cohort.
LEVELS = {
    "a": {"required": REQUIRED_TRACKS, "excluded": EXCLUDED_TRACKS, "numerics": NUMERICS, "waves": WAVES},
    "b": {"required": REQUIRED_TRACKS + ("SNUADC/ART", "Solar8000/ART_MBP"), "excluded": (),
          "numerics": {**NUMERICS, "ART_MBP": "Solar8000/ART_MBP", "ART_SBP": "Solar8000/ART_SBP",
                       "ART_DBP": "Solar8000/ART_DBP"},
          "waves": {"ECG_II": ("SNUADC/ECG_II", 100.0), "PLETH": ("SNUADC/PLETH", 125.0),
                    "ART": ("SNUADC/ART", 100.0)}},
}
MIN_READINGS = 6

CLINICAL_KEEP = [
    "caseid", "subjectid", "casestart", "caseend", "anestart", "aneend", "opstart", "opend",
    "age", "sex", "height", "weight", "bmi", "asa", "emop", "department", "optype",
]

MIN_FREE_BYTES = 5 * 1024**3


def _fetch(url: str, timeout: int = 300) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        body = r.read()
    return gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body


def _csv(url: str) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(_fetch(url)))


# ------------------------------------------------------------------ pure parts

def dedup_readings(t: np.ndarray, sbp: np.ndarray, dbp: np.ndarray, mbp: np.ndarray) -> pd.DataFrame:
    """Collapse the held NIBP series into readings: a row starts a reading when
    the (SBP, DBP, MAP) triple differs from the previous complete row."""
    df = pd.DataFrame({"t": t, "sbp": sbp, "dbp": dbp, "map": mbp}).dropna().sort_values("t")
    if df.empty:
        return df.reset_index(drop=True)
    vals = df[["sbp", "dbp", "map"]].to_numpy()
    new = np.ones(len(df), dtype=bool)
    new[1:] = np.any(vals[1:] != vals[:-1], axis=1)
    return df[new].reset_index(drop=True)


def align_nibp(streams: dict[str, tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Readings from the three held NIBP numerics, by the same rule replay uses
    (``replay.packetize.group_readings``), so training and replay agree."""
    t, cols = group_readings(streams)
    return pd.DataFrame({"t": t, "sbp": cols.get("sbp", np.empty(0)), "dbp": cols.get("dbp", np.empty(0)),
                         "map": cols.get("map", np.empty(0))})


def subject_split(subjects: dict[int, int], seed: int, fractions=(0.6, 0.2, 0.2)) -> dict[str, list[int]]:
    """Cases -> train/val/test with every subject's cases in one part. Subjects
    are assigned by a seeded hash mapped to [0, 1), so the part a subject lands
    in never depends on which other cases are in the cohort; the fractions are
    therefore approximate."""
    parts: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for case, subj in subjects.items():
        u = int(hashlib.sha256(f"{seed}:{int(subj)}".encode()).hexdigest()[:12], 16) / 16**12
        part = "train" if u < fractions[0] else "val" if u < fractions[0] + fractions[1] else "test"
        parts[part].append(int(case))
    return {k: sorted(v) for k, v in parts.items()}


@dataclass
class CaseArrays:
    meta: dict
    arrays: dict[str, np.ndarray]


def extract_case(parquet: Path, caseid: int, level: str = "a") -> CaseArrays | str:
    """Arrays for one case, or a rejection reason."""
    numerics, waves = LEVELS[level]["numerics"], LEVELS[level]["waves"]
    wanted = set(NIBP.values()) | set(numerics.values()) | {src for src, _ in waves.values()}
    cd = read_vitaldb_case(parquet, wanted, caseid=caseid)
    t0 = cd.t_start
    if any(NIBP[k] not in cd.numerics for k in NIBP):
        return "no NIBP rows"
    nibp = align_nibp({k: (cd.numerics[src].t - t0, cd.numerics[src].values) for k, src in NIBP.items()})
    if len(nibp) < MIN_READINGS:
        return f"{len(nibp)} NIBP readings"
    arrays: dict[str, np.ndarray] = {
        "nibp_t": nibp["t"].to_numpy(np.float64),
        "nibp_sbp": nibp["sbp"].to_numpy(np.float32),
        "nibp_dbp": nibp["dbp"].to_numpy(np.float32),
        "nibp_map": nibp["map"].to_numpy(np.float32),
    }
    for label, src in numerics.items():
        if src in cd.numerics:
            s = cd.numerics[src]
            arrays[f"num__{label}_t"] = (s.t - t0).astype(np.float64)
            arrays[f"num__{label}_v"] = s.values.astype(np.float32)
    for label, (src, hz) in waves.items():
        if src not in cd.waves:
            return f"no {label} wave rows"
        s = cd.waves[src]
        stride = round(s.srate / hz)
        if stride < 1 or abs(s.srate / hz - stride) > 1e-9:
            return f"{label} at {s.srate} Hz cannot decimate to {hz}"
        segs = [(seg.t0 - t0, s.physical(seg.values[::stride])) for seg in s.segments if seg.n]
        arrays[f"wave__{label}_t0"] = np.array([a for a, _ in segs], dtype=np.float64)
        arrays[f"wave__{label}_n"] = np.array([v.size for _, v in segs], dtype=np.int64)
        arrays[f"wave__{label}_v"] = (np.concatenate([v for _, v in segs]) if segs else np.empty(0)).astype(np.float16)
        arrays[f"wave__{label}_hz"] = np.array(hz)
    meta = {
        "caseid": caseid,
        "duration_s": cd.t_end - t0,
        "n_readings": len(nibp),
        "numerics": sorted(lb for lb in numerics if f"num__{lb}_t" in arrays),
        "wave_seconds": {lb: float(arrays[f"wave__{lb}_n"].sum() / waves[lb][1]) for lb in waves},
    }
    return CaseArrays(meta, arrays)


def load_case(path: Path) -> dict:
    """Arrays of one stored case, plus ``wave(label)`` helpers left to callers."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ cohort

def eligible_cases(clinical: pd.DataFrame, tracks: pd.DataFrame, level: str = "a") -> list[int]:
    req, excl = set(LEVELS[level]["required"]), set(LEVELS[level]["excluded"])
    has = tracks.groupby("caseid")["tname"].agg(set)
    ok_tracks = {int(c) for c, names in has.items() if req <= names and not (excl & names)}
    cl = clinical[(clinical["ane_type"] == "General") & (clinical["age"] >= 18)]
    return sorted(ok_tracks & set(cl["caseid"].astype(int)))


def build(out: Path, n_cases: int, seed: int, workers: int, level: str = "a") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "tmp"
    tmp.mkdir(exist_ok=True)
    clinical = _csv(f"{API}/cases")
    tracks = _csv(f"{API}/trks")
    candidates = eligible_cases(clinical, tracks, level)
    random.Random(seed).shuffle(candidates)
    print(f"eligible by track list and clinical table: {len(candidates)}", file=sys.stderr)

    rejected_path = out / "rejected.json"
    rejected: dict[str, str] = json.loads(rejected_path.read_text()) if rejected_path.exists() else {}
    accepted = {int(p.stem) for p in out.glob("*.npz")}
    lock = threading.Lock()
    stop = threading.Event()

    def work(caseid: int) -> tuple[int, str]:
        if stop.is_set():
            return caseid, "skipped"
        if shutil.disk_usage(out).free < MIN_FREE_BYTES:
            stop.set()
            return caseid, "skipped"
        pq = tmp / f"{caseid}.parquet"
        try:
            pq.write_bytes(_fetch(f"{API}/{caseid}.parquet"))
            res = extract_case(pq, caseid, level)
        except Exception as e:  # noqa: BLE001 - one bad case must not stop the cohort
            return caseid, f"error: {e}"
        finally:
            pq.unlink(missing_ok=True)
        if isinstance(res, str):
            return caseid, res
        np.savez_compressed(out / f"{caseid}.npz", meta=np.array(json.dumps(res.meta)), **res.arrays)
        return caseid, "ok"

    todo = [c for c in candidates if c not in accepted and str(c) not in rejected]
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        it = iter(todo)
        running = set()
        while True:
            while len(running) < workers * 2 and len(accepted) + len(running) < n_cases + workers:
                c = next(it, None)
                if c is None:
                    break
                running.add(ex.submit(work, c))
            if not running:
                break
            done = next(as_completed(running))
            running.remove(done)
            caseid, status = done.result()
            with lock:
                if status == "ok":
                    if len(accepted) < n_cases:
                        accepted.add(caseid)
                    else:  # overshoot from in-flight work: keep the cohort at n
                        (out / f"{caseid}.npz").unlink(missing_ok=True)
                elif status != "skipped":
                    rejected[str(caseid)] = status
                    rejected_path.write_text(json.dumps(rejected, indent=1))
            el = time.time() - t_start
            print(f"  {len(accepted)}/{n_cases} accepted, {len(rejected)} rejected, "
                  f"case {caseid}: {status} ({el / 60:.1f} min)", file=sys.stderr)
            if stop.is_set():
                print("stopping: free disk below 5 GB", file=sys.stderr)
            if len(accepted) >= n_cases or stop.is_set():
                for f in running:
                    f.cancel()
                stop.set()
                for f in running:
                    if not f.cancelled():
                        c, s = f.result()
                        if s == "ok" and c not in accepted:
                            (out / f"{c}.npz").unlink(missing_ok=True)
                break
    shutil.rmtree(tmp, ignore_errors=True)
    return write_index(out, clinical, seed=seed, n_candidates=len(candidates), level=level)


def write_index(out: Path, clinical: pd.DataFrame | None = None, seed: int = 0, n_candidates: int | None = None,
                level: str = "a") -> dict:
    if clinical is None:
        clinical = _csv(f"{API}/cases")
    cl = clinical.set_index("caseid")
    cases = []
    for p in sorted(out.glob("*.npz"), key=lambda p: int(p.stem)):
        with np.load(p) as z:
            meta = json.loads(str(z["meta"]))
        row = cl.loc[int(p.stem), [c for c in CLINICAL_KEEP if c != "caseid"]]
        cases.append({**meta, **{k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
                                 for k, v in row.items()}})
    index = {
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cohort": {
            "level": level, "required_tracks": list(LEVELS[level]["required"]),
            "excluded_tracks": list(LEVELS[level]["excluded"]),
            "ane_type": "General", "min_age": 18, "min_nibp_readings": MIN_READINGS,
            "seed": seed, "n_candidates": n_candidates,
        },
        "cases": cases,
    }
    (out / "index.json").write_text(json.dumps(index, indent=1))
    return index


def write_split(index: dict, path: Path, seed: int) -> dict:
    subjects = {c["caseid"]: c["subjectid"] for c in index["cases"]}
    parts = subject_split(subjects, seed)
    split = {
        "source": "VitalDB open dataset (Lee et al. 2022)",
        "rule": "patient-disjoint by subjectid, 60/20/20, part chosen by sha256(seed:subjectid) mapped to [0,1)",
        "seed": seed,
        "cohort": index["cohort"],
        "counts": {k: {"cases": len(v), "subjects": len({subjects[c] for c in v})} for k, v in parts.items()},
        **parts,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=1) + "\n")
    return split


def write_replay_manifest(index: dict, split: dict, samples: Path, n: int, data_dir: Path, path: Path) -> dict:
    """Pick ``n`` test-split cases for live replay and fetch their Parquet into
    ``data_dir``: at least an hour long, intubated within 20 min (the replay
    window starts at the recording start), most 5-min positives first, so the
    first replay windows contain events. Same shape as the sprint 01-02
    manifest, so ``ioh-replay --manifest`` reads it."""
    from ioh_testbed.replay.fetch_vitaldb import fetch_case, inspect_case

    s = pd.read_parquet(samples)
    s = s[s["caseid"].isin(split["test"]) & s["valid"]]
    g = s.groupby("caseid").agg(t_int=("t_intubation", "first"), pos=("y_300", lambda y: int((y == 1).sum())))
    dur = {c["caseid"]: c["duration_s"] for c in index["cases"]}
    g["dur"] = [dur[c] for c in g.index]
    g = g[(g["dur"] >= 3600) & (g["t_int"] < 1200)].sort_values(["pos", "dur"], ascending=False).head(n)
    data_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    for caseid in g.index:
        f = fetch_case(int(caseid), data_dir)
        raw = f.read_bytes()
        info = inspect_case(f)
        cases.append({"caseid": int(caseid), "file": f.name, "bytes": len(raw),
                      "sha256": hashlib.sha256(raw).hexdigest(),
                      **{k: v for k, v in info.items() if not k.startswith("has_")},
                      "t_intubation_s": round(float(g.loc[caseid, "t_int"]), 1),
                      "positives_h300": int(g.loc[caseid, "pos"])})
        print(f"  replay case {caseid}: {len(raw) / 1e6:.1f} MB", file=sys.stderr)
    manifest = {
        "source": "VitalDB open dataset (Lee et al. 2022)",
        "api": API,
        "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selection": "level-A test-split cases, >= 1 h, intubated within 20 min, most 5-min positives first",
        "split_sha256": hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest(),
        "cases": cases,
    }
    path.write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ioh-dataset", description=__doc__.split("\n\n")[0])
    ap.add_argument("--n-cases", type=int, default=800)
    ap.add_argument("--out", type=Path, default=Path("data/models"))
    ap.add_argument("--split", type=Path, default=Path("sprints/07-08_models/split.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--level", choices=sorted(LEVELS), default="a", help="a: no arterial line; b: with one")
    ap.add_argument("--split-only", action="store_true", help="rebuild index and split from the cases on disk")
    ap.add_argument("--replay-manifest", type=int, default=0, metavar="N",
                    help="only pick N test cases for live replay, fetch them and write the replay manifest")
    ap.add_argument("--replay-dir", type=Path, default=Path("data/vitaldb"))
    ap.add_argument("--replay-path", type=Path, default=Path("src/ioh_testbed/replay/manifest_level_a.json"))
    args = ap.parse_args(argv)
    if args.replay_manifest:
        index = json.loads((args.out / "index.json").read_text())
        write_replay_manifest(index, json.loads(args.split.read_text()), args.out / "samples.parquet",
                              args.replay_manifest, args.replay_dir, args.replay_path)
        return 0
    index = (write_index(args.out, seed=args.seed, level=args.level) if args.split_only
             else build(args.out, args.n_cases, args.seed, args.workers, args.level))
    split = write_split(index, args.split, args.seed)
    print(json.dumps(split["counts"]), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
