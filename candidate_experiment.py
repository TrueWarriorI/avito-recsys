import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np

from candidates import build_snapshot, candidate_batch, replay_requests
from evaluate_replay import target_diagnostics
from online_benchmark import save
from prepare import DAY, connect, sql_path
from run import IDEAL_DCG, dcg, order_by_model
from session_graph import DIRECTED_WEIGHT, RECENT_WEIGHTS, SESSION_GAP, VARIANTS, build_session_edges, merge_recent_neighbors, select_session_neighbors


EXPERIMENTS = (*VARIANTS, *(replace(v, name=v.name + "_recent", recent=True) for v in VARIANTS))


def graph_hits(db, recent):
    if recent:
        query = "SELECT l.q,l.iid FROM labels l JOIN query_neighbors n ON (l.q,l.iid)=(n.q,n.iid)"
    else:
        query = """
            SELECT l.q,l.iid FROM labels l JOIN queries q USING(q)
            JOIN neighbors n ON (q.anchor,q.mc,q.reg,l.iid)=(n.anchor,n.mc,n.reg,n.iid)
        """
    return set(db.execute(query).fetchall())


def measure(db, cutoff, model, threads, profile, recent):
    start = perf_counter()
    size = db.execute("SELECT count(*) FROM queries").fetchall()[0][0]
    hit_pairs = set()
    ndcg = np.zeros(size + 1)
    fusion = np.zeros_like(ndcg)
    for lower in range(1, size + 1, 24_000):
        rows = candidate_batch(db, cutoff, lower, min(size, lower + 23_999), True,
                               labelled_only=True, query_graph=recent)
        take = rows["candidate_rank"] <= 100
        q, item, labels = (rows[name][take] for name in ("q", "iid", "relevant"))
        hit_pairs.update(zip(q[labels].tolist(), item[labels].tolist()))
        dcg(q, labels, fusion)
        order = order_by_model(rows, take, model, threads)
        dcg(q[order], labels[order], ndcg)

    graph = graph_hits(db, recent)
    in_pool, retrieved, counts = (np.zeros(size + 1, dtype=np.int32) for _ in range(3))
    target_counts = {v: {"labels": 0, "graph": 0, "before_top_100": 0, "at_100": 0}
                     for v in ("viewed", "unviewed")}
    for q, item, seen, static in profile:
        pair = q, item
        graph_hit = pair in graph
        available = static or graph_hit
        hit = pair in hit_pairs
        counts[q] += 1
        in_pool[q] += available
        retrieved[q] += hit
        target = target_counts["viewed" if seen else "unviewed"]
        target["labels"] += 1
        target["graph"] += graph_hit
        target["before_top_100"] += available
        target["at_100"] += hit
    labelled = counts > 0
    if not np.any(labelled) or np.any(retrieved > in_pool) or int(retrieved.sum()) != len(hit_pairs):
        raise ValueError("Candidate and label counts are inconsistent")
    ideal = IDEAL_DCG[np.minimum(counts[labelled], 10)]
    for target in target_counts.values():
        for field in ("before_top_100", "at_100"):
            target[f"micro_recall_{field}"] = target[field] / target["labels"] if target["labels"] else None
    return {
        "requests": size, "requests_with_labels": int(labelled.sum()),
        "recall_at_100": float(np.mean(retrieved[labelled] / counts[labelled])),
        "recall_before_top_100": float(np.mean(in_pool[labelled] / counts[labelled])),
        "oracle_ndcg_at_10": float(np.mean(IDEAL_DCG[np.minimum(retrieved[labelled], 10)] / ideal)),
        "fusion_ndcg_at_10": float(np.mean(fusion[labelled] / ideal)),
        "fixed_lambdarank_ndcg_at_10": float(np.mean(ndcg[labelled] / ideal)),
        "target_pairs": target_counts, "measurement_seconds": round(perf_counter() - start, 1),
    }


def assess(db, cutoff, users, model, threads):
    replay_requests(db, cutoff, users, by_user=True)
    build_snapshot(db, cutoff, replay=True)
    profile = [(q, item, seen, personal or regional or local)
               for q, item, seen, personal, _, regional, local in target_diagnostics(db, cutoff)]
    results = {"baseline": measure(db, cutoff, model, threads, profile, recent=False)}
    start = perf_counter()
    build_session_edges(db, cutoff)
    edges_seconds = round(perf_counter() - start, 1)
    for plain in VARIANTS:
        start = perf_counter()
        select_session_neighbors(db, plain)
        build_seconds = round(perf_counter() - start, 1)
        results[plain.name] = measure(db, cutoff, model, threads, profile, recent=False)
        results[plain.name]["build_neighbors_seconds"] = build_seconds
        start = perf_counter()
        merge_recent_neighbors(db)
        recent_seconds = round(perf_counter() - start, 1)
        name = plain.name + "_recent"
        results[name] = measure(db, cutoff, model, threads, profile, recent=True)
        results[name]["build_neighbors_seconds"] = build_seconds + recent_seconds
        for name in (plain.name, name):
            rates = results[name]["target_pairs"]["unviewed"]
            print(f"  {name}: unviewed at 100 {rates['micro_recall_at_100']:.4f}", flush=True)
    return {"cutoff_days": cutoff // DAY, "session_edges_seconds": edges_seconds, "variants": results}


def aggregate(folds):
    totals = {}
    for name in ("baseline", *(v.name for v in EXPERIMENTS)):
        targets = {v: {key: 0 for key in ("labels", "graph", "before_top_100", "at_100")}
                   for v in ("viewed", "unviewed")}
        better = 0
        score_totals = dict.fromkeys(("recall_at_100", "oracle_ndcg_at_10", "fixed_lambdarank_ndcg_at_10"), 0.0)
        for fold in folds:
            row = fold["variants"][name]
            base = fold["variants"]["baseline"]
            better += row["target_pairs"]["unviewed"]["at_100"] > base["target_pairs"]["unviewed"]["at_100"]
            for kind, counts in targets.items():
                for key in counts:
                    counts[key] += row["target_pairs"][kind][key]
            for key in score_totals:
                score_totals[key] += row[key]
        for counts in targets.values():
            for key in ("before_top_100", "at_100"):
                counts[f"micro_recall_{key}"] = counts[key] / counts["labels"] if counts["labels"] else None
        totals[name] = {"target_pairs": targets, "folds_beating_baseline": better,
                        **{key: value / len(folds) for key, value in score_totals.items()}}
    return totals


def main():
    parser = argparse.ArgumentParser(description="Compare session i2i variants on the three fixed replay cohorts.")
    parser.add_argument("--source", type=Path, default=Path("_work"))
    parser.add_argument("--work-dir", type=Path, default=Path("_work/candidates"))
    parser.add_argument("--output", type=Path, default=Path("candidate_metrics.json"))
    parser.add_argument("--users", type=int, default=20_000)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--days", nargs="+", type=int, default=(-3, -2, -1))
    parser.add_argument("--resume", action="store_true", help="Reuse completed folds in this report for the same inputs")
    args = parser.parse_args()
    if (len(set(args.days)) != len(args.days) or any(day not in (-3, -2, -1) for day in args.days)
            or min(args.users, args.threads) < 1):
        parser.error("Use distinct days -3, -2 or -1 and positive user/thread counts")
    if args.work_dir.resolve() == args.source.resolve():
        parser.error("The experiment work directory must differ from the source directory")
    model = lgb.Booster(model_file=str(args.source / "model.txt"))
    settings = {"users_per_fold": args.users, "cutoff_days": list(args.days), "variants": [asdict(v) for v in EXPERIMENTS],
                "session_gap_minutes": SESSION_GAP // 60_000_000, "directed_weight": DIRECTED_WEIGHT,
                "recent_seed_weights": list(RECENT_WEIGHTS)}
    report = {"settings": settings, "folds": []}
    if args.resume and args.output.exists():
        report = json.loads(args.output.read_text(encoding="utf-8"))
        if report["settings"] != settings:
            parser.error("Resume requires the same replay and variant settings")
    done = {fold["cutoff_days"] for fold in report["folds"]}
    with connect(args.work_dir, args.threads) as db:
        db.execute(f"ATTACH {sql_path(args.source / 'recsys.duckdb')} AS baseline (READ_ONLY)")
        for table in ("events", "contacts"):
            db.execute(f"CREATE OR REPLACE TEMP VIEW {table} AS SELECT * FROM baseline.main.{table}")
        for day in args.days:
            if day in done:
                continue
            print(f"Candidate experiment {day}d", flush=True)
            report["folds"].append(assess(db, day * DAY, args.users, model, args.threads))
            save(args.output, report)
    report["aggregate"] = totals = aggregate(report["folds"])
    best = max(totals, key=lambda name: totals[name]["target_pairs"]["unviewed"]["at_100"])
    majority = len(report["folds"]) // 2 + 1
    report["best_by_unviewed_recall"] = best
    report["selected"] = best if totals[best]["folds_beating_baseline"] >= majority else "baseline"
    save(args.output, report)
    print(f"Selected: {report['selected']} (best by unviewed recall: {best})", flush=True)


if __name__ == "__main__":
    main()
