import argparse
import json
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np

from candidate_experiment import EXPERIMENTS
from candidates import candidate_batch, materialize
from online_benchmark import Clients, load_run, save, server, update_checks
from online_service import SNAPSHOT, Request
from prepare import connect, sql_path
from prepare_serving import copy_table
from run import fill_short, order_by_model, positions
from session_graph import build_session_edges, merge_recent_neighbors, select_session_neighbors


def offline_reference(db, model, recent, threads):
    sh = db.execute("SELECT q,request_id,uid,anchor,anchor_ts FROM queries ORDER BY q LIMIT 320").fetchall()
    rows = candidate_batch(db, 0, 1, sh[-1][0], False, query_graph=recent)
    take = rows["candidate_rank"] <= 100
    order = order_by_model(rows, take, model, threads)
    q, items = rows["q"][take][order], rows["iid"][take][order]
    top = positions(q) < 10
    selected = {}
    for query, item in zip(q[top].tolist(), items[top].tolist()):
        selected.setdefault(query, []).append(item)
    fill_short(db, selected, 1, sh[-1][0])
    return [(Request(*raw), selected.get(query, [])) for query, *raw in sh]


def attach_source(db, args):
    db.execute(f"ATTACH {sql_path(args.source / 'recsys.duckdb')} AS baseline (READ_ONLY)")
    for name in ("events", "activity", "supply", "personal", "regional_pop", "local_pop", "blocked"):
        db.execute(f"CREATE OR REPLACE TEMP VIEW {name} AS SELECT * FROM baseline.main.{name}")


def prepare_test_graph(db, args, trace):
    start = perf_counter()
    paths = (args.source / "recsys.duckdb", args.snapshot)
    inputs = [{"path": str(path.resolve()), "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
              for path in paths]
    marker = args.work_dir / "prepared.json"
    if marker.is_file():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        tables = {row[0] for row in db.execute("SHOW TABLES").fetchall()}
        if previous["inputs"] == inputs and {"session_edges", "session_seeds", "recent_seeds", "queries"} <= tables:
            return previous["seconds"]
        marker.unlink()
    db.execute("CREATE TEMP TABLE picked_ids AS SELECT unnest(?::VARCHAR[]) AS request_id",
               [[r.request_id for r in trace]])
    materialize(db, "queries", """
        SELECT row_number() OVER (ORDER BY q)::INTEGER AS q, request_id,uid,anchor,anchor_ts,mc,loc,reg
        FROM baseline.main.queries SEMI JOIN picked_ids USING(request_id)
    """)
    if db.execute("SELECT count(*) FROM queries").fetchall()[0][0] != len(trace):
        raise ValueError("The serving trace does not match the test snapshot")
    materialize(db, "segments", "SELECT DISTINCT mc,reg FROM queries WHERE reg IS NOT NULL")
    build_session_edges(db, 0)
    seconds = round(perf_counter() - start, 1)
    save(marker, {"inputs": inputs, "seconds": seconds})
    return seconds


def export_variant(args, variant, trace):
    index = args.candidate_snapshot
    index.parent.mkdir(parents=True, exist_ok=True)
    temp = index.with_suffix(".building.sqlite3")
    temp.unlink(missing_ok=True)
    try:
        with connect(args.work_dir, args.threads) as db:
            attach_source(db, args)
            shared_seconds = prepare_test_graph(db, args, trace)
            start = perf_counter()
            select_session_neighbors(db, variant)
            extra_keys = "UNION SELECT iid,mc,reg FROM recent_seeds" if variant.recent else ""
            shutil.copyfile(args.snapshot, temp)
            destination = sqlite3.connect(temp)
            try:
                destination.execute("DELETE FROM graph")
                destination.executemany("INSERT OR REPLACE INTO metadata VALUES (?,?)", (
                    ("graph_variant", variant.name), ("recent_graph", str(int(variant.recent))),
                ))
                copy_table(db, destination, "graph", 8, f"""
                    WITH graph_keys AS (SELECT DISTINCT anchor AS iid,mc,reg FROM queries {extra_keys})
                    SELECT n.anchor,n.mc,n.reg,n.graph_rank,n.iid,n.support,n.edge_weight,n.similarity
                    FROM neighbors n SEMI JOIN graph_keys k ON (n.anchor,n.mc,n.reg)=(k.iid,k.mc,k.reg)
                    ORDER BY n.anchor,n.mc,n.reg,n.graph_rank
                """)
                destination.commit()
            finally:
                destination.close()
            if variant.recent:
                merge_recent_neighbors(db, labelled_only=False)
            model = lgb.Booster(model_file=str(args.source / "model.txt"))
            reference = offline_reference(db, model, variant.recent, args.threads)
        temp.replace(index)
    finally:
        temp.unlink(missing_ok=True)
    return reference, shared_seconds, round(perf_counter() - start, 1)


def main():
    parser = argparse.ArgumentParser(description="Compare serving latency of the selected i2i generator and baseline.")
    parser.add_argument("--source", type=Path, default=Path("_work"))
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--candidate-snapshot", type=Path, default=Path("_work/serving/iteration3.sqlite3"))
    parser.add_argument("--work-dir", type=Path, default=Path("_work/candidate_serving"))
    parser.add_argument("--report", type=Path, default=Path("candidate_metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("candidate_online_metrics.json"))
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--requests", type=int, default=1200)
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("--rate", type=int, default=150)
    parser.add_argument("--prepare-only", action="store_true", help="Build reusable session edges for the serving trace")
    args = parser.parse_args()
    if min(args.threads, args.requests, args.rate, args.clients) <= 0 or args.snapshot.resolve() == args.candidate_snapshot.resolve():
        parser.error("Use positive limits and a separate path for the candidate snapshot")
    if args.work_dir.resolve() == args.source.resolve():
        parser.error("The experiment work directory must differ from the source directory")
    with closing(sqlite3.connect(args.snapshot.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        trace = [Request(*row) for row in db.execute("SELECT * FROM trace ORDER BY anchor_ts,request_id")]
        meta = dict(db.execute("SELECT name,value FROM metadata"))
    if len(trace) < args.requests or meta["cutoff_us"] != "0" or meta.get("graph_variant"):
        parser.error("Use the original cutoff-0 test index with enough requests")
    if args.prepare_only:
        with connect(args.work_dir, args.threads) as db:
            attach_source(db, args)
            print(f"Serving test graph prepared in {prepare_test_graph(db, args, trace):.1f} s", flush=True)
        return
    results = json.loads(args.report.read_text(encoding="utf-8"))
    variants = {v.name: v for v in EXPERIMENTS}
    winner = results["selected"]
    if winner == "baseline":
        winner = max(variants, key=lambda n: results["aggregate"][n]["target_pairs"]["unviewed"]["at_100"])
    variant = variants[winner]
    reference, shared_seconds, export_seconds = export_variant(args, variant, trace)
    load = [trace[i] for i in np.linspace(0, len(trace) - 1, args.requests, dtype=int)]
    probes = [trace[i] for i in np.linspace(0, len(trace) - 1, min(320, len(trace)), dtype=int)]
    report = {"benchmarked_candidate": asdict(variant), "offline_selection": results["selected"],
              "session_edges_seconds": shared_seconds, "export_seconds": export_seconds,
              "trace_requests": len(trace), "client_threads": args.clients,
              "baseline_snapshot_bytes": args.snapshot.stat().st_size,
              "candidate_snapshot_bytes": args.candidate_snapshot.stat().st_size, "runs": []}
    baseline = SimpleNamespace(snapshot=args.snapshot, model=args.source / "model.txt")
    updated = SimpleNamespace(snapshot=args.candidate_snapshot, model=baseline.model)
    for warm in (False, True):
        for name, cfg in (("baseline", baseline), (variant.name, updated)):
            with server(cfg, "lambdarank") as port, ThreadPoolExecutor(args.clients) as pool:
                loaded = load_run(Clients(port, 2), load, pool, args.rate, warm)
            report["runs"].append({"generator": name, **loaded})
            save(args.output, report)
            print(json.dumps(report["runs"][-1]), flush=True)
    with server(updated, "lambdarank") as port:
        client = Clients(port, 5)
        mismatches = [q.request_id for q, expected in reference
                      if client.success("/recommend", asdict(q))["item_ids"] != expected]
        if mismatches:
            raise AssertionError(f"Experimental online/offline mismatch: {mismatches[:5]}")
        report["offline_online_parity"] = {"checked": len(reference), "exact_matches": len(reference)}
        index = sqlite3.connect(args.candidate_snapshot.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            report["update_checks"] = update_checks(client, probes, index)
        finally:
            index.close()
    save(args.output, report)
    print(json.dumps(report["update_checks"], indent=2), flush=True)


if __name__ == "__main__":
    main()
