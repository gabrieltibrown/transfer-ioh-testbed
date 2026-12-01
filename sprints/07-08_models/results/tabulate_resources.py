"""Resource table for the served K1 models, from the live runs' meta and poller files.

    uv run python sprints/07-08_models/results/tabulate_resources.py
Writes resources.json next to this file. The runs live under results/ (gitignored);
this file and its output are the committed record.
"""

import json
from pathlib import Path

import numpy as np

from ioh_testbed.benchmark.analyze import analyze

RUNS = {"rule": "parity-rule", "gbm": "parity-gbm", "cnn": "parity-cnn", "gbm_4cases": "conc4-gbm"}
HERE = Path(__file__).parent


def row(run: Path) -> dict:
    meta = json.loads((run / "meta.json").read_text())
    a = analyze(run)
    s = meta["stub"]["final_stats"]
    poll = [json.loads(line) for line in (run / "poller.jsonl").read_text().splitlines() if line.strip()]
    ck = [p["flink"]["checkpoints"]["latest_size_bytes"] for p in poll
          if (p.get("flink", {}).get("checkpoints") or {}).get("latest_size_bytes")]
    mem = {k: max((p.get("docker", {}).get(k, {}) or {}).get("mem_bytes") or 0 for p in poll) / 2**20
           for k in ("ioh-flink-tm", "ioh-kafka")}
    cases = len(a["predictions"]["cases"])
    lag = [v["p50"] for v in a.get("progress_lag_s", {}).values() if isinstance(v, dict) and "p50" in v]
    return {
        "run_id": meta["run_id"], "git": meta["git"]["commit"], "model": meta["model"], "cases": cases,
        "duration_s": meta["config"]["observation_window_s"],
        "predictions": a["predictions"]["n"], "by_status": a["predictions"]["by_status"],
        "t_pipeline_s": a["latency_s"]["t_pipeline"],
        "service_ms_p50": s["service_ms_p50"], "service_ms_p99": s["service_ms_p99"],
        "queue_wait_ms_mean": s["queue_wait_ms_mean"], "queue_wait_ms_max": s["queue_wait_ms_max"],
        "cpu_ms_mean": s["cpu_ms_mean"], "first_service_ms": s["first_service_ms"], "load_s": s["load_s"],
        "request_bytes_mean": s["request_bytes_mean"],
        "request_bytes_per_case_per_s": s["request_bytes_mean"] / 30.0,
        "model_server_rss_mb": s["max_rss_mb"],
        "flink_state_bytes": ck[-1] if ck else None,
        "flink_state_bytes_per_case": (ck[-1] / cases) if ck and cases else None,
        "flink_tm_mem_peak_mb": mem["ioh-flink-tm"], "kafka_mem_peak_mb": mem["ioh-kafka"],
        "progress_lag_p50_s_max_case": max(lag) if lag else None,
    }


def main() -> None:
    root = Path("results")
    out = {k: row(root / v) for k, v in RUNS.items() if (root / v / "meta.json").exists()}
    (HERE / "resources.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    for k, r in out.items():
        tp = r["t_pipeline_s"]
        print(f"{k:11} cases {r['cases']} | T_pipeline p50 {tp['p50']:.2f} p99 {tp['p99']:.2f} s | service p50 "
              f"{r['service_ms_p50']:.1f} p99 {r['service_ms_p99']:.1f} ms | cpu {r['cpu_ms_mean']:.1f} ms | "
              f"req {r['request_bytes_mean'] / 1024:.1f} KB | state/case {np.round((r['flink_state_bytes_per_case'] or 0) / 1024, 1)} KB"
              f" | TM {r['flink_tm_mem_peak_mb']:.0f} MB | rss {r['model_server_rss_mb']:.0f} MB")


if __name__ == "__main__":
    main()
