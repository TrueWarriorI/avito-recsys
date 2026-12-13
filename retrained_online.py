import argparse
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from online_benchmark import Clients, load_run, save, server
from online_service import MODEL, SNAPSHOT, Request


def read_trace(path):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return [Request(*row) for row in db.execute("SELECT * FROM trace ORDER BY anchor_ts,request_id")]


def main():
    parser = argparse.ArgumentParser(description="Benchmark the retrained LambdaRank without duplicating serving indexes.")
    parser.add_argument("--baseline-snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--candidate-snapshot", type=Path, default=Path("_work/serving/iteration3.sqlite3"))
    parser.add_argument("--baseline-model", type=Path, default=MODEL)
    parser.add_argument("--work-dir", type=Path, default=Path("_work/iteration4"))
    parser.add_argument("--report", type=Path, default=Path("iteration4_metrics.json"))
    parser.add_argument("--rate", type=int, default=150)
    parser.add_argument("--requests", type=int, default=1200)
    parser.add_argument("--clients", type=int, default=8)
    args = parser.parse_args()
    if min(args.rate, args.requests, args.clients) < 1:
        parser.error("Rate, requests and clients must be positive")
    trace = read_trace(args.baseline_snapshot)
    if trace != read_trace(args.candidate_snapshot) or len(trace) < args.requests:
        parser.error("Both indexes must provide the same request trace with enough requests")
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if len(report["folds"]) != len(report["settings"]["validation_days"]):
        parser.error("Finish temporal validation before measuring serving latency")
    requested = [trace[i] for i in np.linspace(0, len(trace) - 1, args.requests, dtype=int)]
    configs = {
        "previous_system": SimpleNamespace(snapshot=args.baseline_snapshot, model=args.baseline_model),
        "old_ranker_new_pool": SimpleNamespace(snapshot=args.candidate_snapshot, model=args.baseline_model),
        "retrained": SimpleNamespace(snapshot=args.candidate_snapshot, model=args.work_dir / "model.txt",
                                     model_manifest=args.work_dir / "model-manifest.json"),
    }
    report["online_benchmark"] = {"clients": args.clients, "requests_per_run": args.requests, "runs": []}
    for name, cfg in configs.items():
        with server(cfg, "lambdarank") as port, ThreadPoolExecutor(args.clients) as pool:
            measured = load_run(Clients(port, 2), requested, pool, args.rate, warmed=True)
        result = {"system": name, **measured}
        report["online_benchmark"]["runs"].append(result)
        save(args.report, report)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
