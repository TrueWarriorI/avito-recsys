import argparse
import json
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np

from candidates import build_snapshot, materialize, replay_requests
from prepare import DAY, HOUR, connect, sql_path
from run import IDEAL_DCG, TRAIN, score_replay


def cohort_summary(db, table, cutoff):
    n, users, med_age, region_unknown, p10, p50, p90 = db.execute(f"""
        WITH per_user AS (SELECT uid, count(*) AS n FROM {table} GROUP BY uid)
        SELECT count(*), count(DISTINCT uid), median(({cutoff} - anchor_ts) / {HOUR}.0),
               count(*) FILTER (WHERE reg IS NULL),
               (SELECT quantile_disc(n, 0.1) FROM per_user),
               (SELECT quantile_disc(n, 0.5) FROM per_user),
               (SELECT quantile_disc(n, 0.9) FROM per_user)
        FROM {table}
    """).fetchall()[0]
    return {"requests": n, "users": users, "requests_per_user": n / users,
            "requests_per_user_p10_p50_p90": [p10, p50, p90],
            "median_anchor_age_hours": med_age, "requests_without_region": region_unknown}


def test_query_coverage(db):
    viewed, included, omitted_active = db.execute(f"""
        WITH viewed_pairs AS (
            SELECT DISTINCT e.uid, e.iid FROM baseline.main.events e
            SEMI JOIN (SELECT DISTINCT uid FROM baseline.main.requests) u USING (uid)
            WHERE e.kind = 1 AND e.ts BETWEEN {-6 * HOUR} AND 0
        )
        SELECT count(*), count(*) FILTER (WHERE r.request_id IS NOT NULL),
               count(*) FILTER (WHERE r.request_id IS NULL AND c.iid IS NOT NULL)
        FROM viewed_pairs v LEFT JOIN baseline.main.requests r ON (v.uid, v.iid) = (r.uid, r.anchor)
        LEFT JOIN baseline.main.catalog c USING (iid)
    """).fetchall()[0]
    return {"view_pairs_in_anchor_window": viewed, "view_pairs_in_requests": included,
            "active_view_pairs_outside_requests": omitted_active}


def target_diagnostics(db, cutoff):
    # Labels already meet the segment and contact rules used in the candidate pool.
    return db.execute(f"""
        WITH target_pairs AS (
            SELECT DISTINCT q.uid, l.iid FROM labels l JOIN queries q USING (q)
        ), viewed AS (
            SELECT DISTINCT e.uid, e.iid FROM events e SEMI JOIN target_pairs USING (uid, iid)
            WHERE e.kind = 1 AND e.ts <= {cutoff}
        )
        SELECT l.q, l.iid, v.iid IS NOT NULL AS viewed,
               p.iid IS NOT NULL AS personal, n.iid IS NOT NULL AS graph,
               r.iid IS NOT NULL AS regional, a.iid IS NOT NULL AS local
        FROM labels l JOIN queries q USING (q)
        LEFT JOIN viewed v ON (q.uid, l.iid) = (v.uid, v.iid)
        LEFT JOIN personal p ON (q.uid, q.mc, q.reg, l.iid) = (p.uid, p.mc, p.reg, p.iid)
        LEFT JOIN neighbors n ON (q.anchor, q.mc, q.reg, l.iid) = (n.anchor, n.mc, n.reg, n.iid)
        LEFT JOIN regional_pop r ON (q.mc, q.reg, l.iid) = (r.mc, r.reg, r.iid)
        LEFT JOIN local_pop a ON (q.mc, q.reg, q.loc, l.iid) = (a.mc, a.reg, a.loc, a.iid)
    """).fetchall()


def query_slices(db, cutoff, counts, viewed):
    rows = db.execute(f"""
        WITH history AS (
            SELECT e.uid, count(DISTINCT e.iid) AS n FROM events e
            SEMI JOIN (SELECT DISTINCT uid FROM queries) u USING (uid)
            WHERE e.ts <= {cutoff} GROUP BY e.uid
        ), graph AS (
            SELECT q.q, count(*) AS n FROM queries q JOIN neighbors n USING (anchor, mc, reg)
            ANTI JOIN blocked b ON b.uid = q.uid AND b.iid = n.iid
            GROUP BY q.q
        )
        SELECT coalesce(h.n, 0) AS history_items, coalesce(g.n, 0) AS graph_items
        FROM queries q LEFT JOIN history h USING (uid) LEFT JOIN graph g USING (q) ORDER BY q.q
    """).fetchall()
    history, graph = np.array([(0, 0), *rows]).T
    return {
        "user_history_items": {"0_to_5": history <= 5, "6_to_20": (history > 5) & (history <= 20), "21_plus": history > 20},
        "eligible_graph_neighbors": {"0_to_5": graph <= 5, "6_to_20": (graph > 5) & (graph <= 20), "21_plus": graph > 20},
        "target_views_before_cutoff": {"none_viewed": viewed == 0, "some_viewed": (viewed > 0) & (viewed < counts),
                                       "all_viewed": viewed == counts},
    }


def summarize(mask, counts, retrieved, in_pool, scores):
    result = {"requests": int(mask.sum())}
    relevant = mask & (counts > 0)
    result["requests_with_labels"] = int(relevant.sum())
    result["eligible_labels"] = int(counts[relevant].sum())
    result["retrieved_labels_at_100"] = int(retrieved[relevant].sum())
    if not np.any(relevant):
        return result
    ideal = IDEAL_DCG[np.minimum(counts[relevant], 10)]
    oracle = IDEAL_DCG[np.minimum(retrieved[relevant], 10)] / ideal
    model_ndcg = scores["lambdarank"][relevant] / ideal
    result.update({
        "recall_at_100": float(np.mean(retrieved[relevant] / counts[relevant])),
        "recall_before_top_100": float(np.mean(in_pool[relevant] / counts[relevant])),
        "ndcg_at_10": {name: float(np.mean(value[relevant] / ideal)) for name, value in scores.items()},
        "ndcg_at_10_all_requests": {name: float(np.sum(value[relevant] / ideal) / mask.sum())
                                     for name, value in scores.items()},
        "oracle_ndcg_at_10": float(oracle.mean()),
        "retrieval_gap": float(np.mean(1 - oracle)),
        "ranking_gap": float(np.mean(oracle - model_ndcg)),
    })
    return result


def assess_cutoff(db, cutoff, users, model, threads):
    start = perf_counter()
    replay_requests(db, cutoff, users, by_user=True)
    build_snapshot(db, cutoff, replay=True)
    cohort = cohort_summary(db, "queries", cutoff)
    counts, retrieved, scores, hits = score_replay(db, cutoff, model, threads)
    hit_pairs = set(hits)
    pool = np.zeros_like(counts)
    viewed = np.zeros_like(counts)
    targets = {name: {"labels": 0, "before_top_100": 0, "at_100": 0} for name in ("viewed", "unviewed")}
    for q, item, seen, personal, graph, regional, local in target_diagnostics(db, cutoff):
        present = personal or graph or regional or local
        pool[q] += present
        viewed[q] += seen
        target = targets["viewed" if seen else "unviewed"]
        target["labels"] += 1
        target["before_top_100"] += present
        target["at_100"] += (q, item) in hit_pairs
    if not np.any(counts) or np.any(retrieved > pool) or np.any(pool > counts):
        raise ValueError("Inconsistent eligible labels and retrieval counts")
    for target in targets.values():
        target["micro_recall_at_100"] = target["at_100"] / target["labels"] if target["labels"] else None

    all_queries = np.arange(len(counts)) > 0
    groups = query_slices(db, cutoff, counts, viewed)
    slices = {
        dimension: {
            name: summarize(mask & all_queries, counts, retrieved, pool, scores)
            for name, mask in buckets.items()
        }
        for dimension, buckets in groups.items() if dimension != "target_views_before_cutoff"
    }
    slices["target_views_before_cutoff"] = {
        name: summarize(mask & (counts > 0), counts, retrieved, pool, scores)
        for name, mask in groups["target_views_before_cutoff"].items()
    }
    summary = summarize(all_queries, counts, retrieved, pool, scores)
    print(f"  NDCG: {summary['ndcg_at_10']['lambdarank']:.4f}, "
          f"Recall: {summary['recall_at_100']:.4f}, oracle: {summary['oracle_ndcg_at_10']:.4f}", flush=True)
    return {"cutoff_days": cutoff // DAY, "runtime_seconds": round(perf_counter() - start, 1),
            "cohort": cohort, "metrics": summary, "slices": slices, "target_pairs": targets}


def main():
    parser = argparse.ArgumentParser(description="Evaluate the saved i2i model on user-sampled historical requests.")
    parser.add_argument("--model-dir", type=Path, default=Path("_work"))
    parser.add_argument("--work-dir", type=Path, default=Path("_work/replay"))
    parser.add_argument("--output", type=Path, default=Path("replay_metrics.json"))
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--users", type=int, default=20_000)
    parser.add_argument("--days", nargs="+", type=int, default=(-3, -2, -1))
    args = parser.parse_args()
    if args.users <= 0 or any(day <= max(TRAIN) or day >= 0 for day in args.days):
        parser.error("Use a positive user limit and cutoffs after training with a complete future label window.")
    if args.work_dir.resolve() == args.model_dir.resolve():
        parser.error("The replay work directory must differ from the baseline model directory.")
    baseline = args.model_dir / "recsys.duckdb"
    if not baseline.is_file() or not (args.model_dir / "model.txt").is_file():
        parser.error("Run run.py first to prepare the source database and trained model.")
    model = lgb.Booster(model_file=str(args.model_dir / "model.txt"))
    with connect(args.work_dir, args.threads) as db:
        db.execute(f"ATTACH {sql_path(baseline)} AS baseline (READ_ONLY)")
        for table in ("events", "contacts"):
            db.execute(f"CREATE OR REPLACE TEMP VIEW {table} AS SELECT * FROM baseline.main.{table}")
        materialize(db, "test_cohort", """
            SELECT r.uid, r.anchor_ts, c.reg FROM baseline.main.requests r
            LEFT JOIN baseline.main.catalog c ON c.iid = r.anchor
        """)
        report = {"train_cutoff_days": list(TRAIN), "max_users_per_cutoff": args.users,
                  "test_cohort": cohort_summary(db, "test_cohort", 0), "folds": []}
        report["test_cohort"].update(test_query_coverage(db))
        for day in args.days:
            print(f"Replay at {day}d", flush=True)
            report["folds"].append(assess_cutoff(db, day * DAY, args.users, model, args.threads))
            args.output.parent.mkdir(parents=True, exist_ok=True)
            temp = args.output.with_suffix(args.output.suffix + ".tmp")
            temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            temp.replace(args.output)


if __name__ == "__main__":
    main()
