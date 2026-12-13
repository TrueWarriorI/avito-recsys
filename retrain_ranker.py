import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np

from candidate_experiment import EXPERIMENTS
from candidates import FEATURES, build_snapshot, replay_requests
from online_benchmark import save
from prepare import DAY, connect, sql_path
from run import IDEAL_DCG, TRAIN, TRAIN_REQUESTS, batches, collect_training, dcg, features, fit
from session_graph import build_session_edges, merge_recent_neighbors, select_session_neighbors


@contextmanager
def replay_database(work_dir, source, threads):
    with connect(work_dir, threads, transient=True) as db:
        db.execute(f"ATTACH {sql_path(source / 'recsys.duckdb')} AS baseline (READ_ONLY)")
        for table in ("events", "contacts"):
            db.execute(f"CREATE TEMP VIEW {table} AS SELECT * FROM baseline.main.{table}")
        yield db


def build_replay(db, day, limit, variant, *, by_user):
    cutoff = day * DAY
    replay_requests(db, cutoff, limit, by_user=by_user)
    build_snapshot(db, cutoff, replay=True, legacy_graph=False)
    # Query labels limit which anchors need materializing. Session evidence still comes from the full historical log.
    build_session_edges(db, cutoff, labelled_only=True)
    select_session_neighbors(db, variant)
    if variant.recent:
        merge_recent_neighbors(db)


def bootstrap_delta(uid, delta, seed):
    users, inverse = np.unique(uid, return_inverse=True)
    totals = np.bincount(inverse, weights=delta)
    counts = np.bincount(inverse)
    generator = np.random.default_rng(seed)
    samples = generator.integers(0, len(users), size=(1000, len(users)))
    draws = totals[samples].sum(axis=1) / counts[samples].sum(axis=1)
    return [float(v) for v in np.percentile(draws, (2.5, 97.5))]


def evaluate_models(db, day, models, variant, threads, reference):
    size = db.execute("SELECT count(*) FROM queries").fetchall()[0][0]
    labelled_rows = db.execute("""
        SELECT l.q,q.uid,count(*) FROM labels l JOIN queries q USING(q) GROUP BY l.q,q.uid ORDER BY l.q
    """).fetchall()
    if not labelled_rows:
        raise ValueError(f"No validation labels at {day}d")
    labelled, uids, counts = np.array(labelled_rows).T
    previous = reference["variants"][variant.name]
    if size != previous["requests"] or len(labelled) != previous["requests_with_labels"]:
        raise ValueError("The replay cohort differs from the candidate experiment")
    ideal = IDEAL_DCG[np.minimum(counts, 10)]
    scores = {name: np.zeros(size + 1) for name in models}
    retrieved = np.zeros(size + 1, dtype=np.int32)
    for _, _, rows in batches(db, day * DAY, True, labelled_only=True, query_graph=variant.recent):
        take = rows["candidate_rank"] <= 100
        q, iid, rank, labels = (rows[name][take] for name in ("q", "iid", "candidate_rank", "relevant"))
        if not len(q):
            continue
        np.add.at(retrieved, q[labels], 1)
        x = features(rows, take)
        for name, model in models.items():
            prediction = model.predict(x, num_threads=threads)
            order = np.lexsort((iid, rank, -prediction, q))
            dcg(q[order], labels[order], scores[name])
    per_query = {name: raw[labelled] / ideal for name, raw in scores.items()}
    delta = per_query["retrained"] - per_query["old_ranker_new_pool"]
    result = {
        "cutoff_days": day, "requests": size, "requests_with_labels": len(labelled),
        "eligible_labels": int(counts.sum()), "retrieved_labels": int(retrieved.sum()),
        "recall_at_100": float(np.mean(retrieved[labelled] / counts)),
        "oracle_ndcg_at_10": float(np.mean(IDEAL_DCG[np.minimum(retrieved[labelled], 10)] / ideal)),
        "ndcg_at_10": {"previous_system": reference["variants"]["baseline"]["fixed_lambdarank_ndcg_at_10"],
                       **{name: float(value.mean()) for name, value in per_query.items()}},
        "retrained_delta_same_pool": float(delta.mean()),
        "retrained_delta_same_pool_ci95": bootstrap_delta(uids, delta, abs(day)),
    }
    result["retrained_delta_previous_system"] = result["ndcg_at_10"]["retrained"] - result["ndcg_at_10"]["previous_system"]
    return result


def main():
    parser = argparse.ArgumentParser(description="Retrain LambdaRank using the chosen session candidate generator.")
    parser.add_argument("--source", type=Path, default=Path("_work"))
    parser.add_argument("--work-dir", type=Path, default=Path("_work/iteration4"))
    parser.add_argument("--candidates", type=Path, default=Path("candidate_metrics.json"))
    parser.add_argument("--output", type=Path, default=Path("iteration4_metrics.json"))
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--resume", action="store_true", help="Reuse finished cuts from the same source and settings")
    args = parser.parse_args()
    if args.threads < 1 or args.work_dir.resolve() == args.source.resolve():
        parser.error("Use positive threads and a separate training directory")
    candidate_data = args.candidates.read_bytes()
    candidate_report = json.loads(candidate_data)
    variants = {variant.name: variant for variant in EXPERIMENTS}
    selected = variants[candidate_report["selected"]]
    validation = candidate_report["folds"]
    validation_days = [fold["cutoff_days"] for fold in validation]
    users = candidate_report["settings"]["users_per_fold"]
    old_model_path = args.source / "model.txt"
    source_db = args.source / "recsys.duckdb"
    old_model = lgb.Booster(model_file=str(old_model_path))
    settings = {
        "generator": selected.name, "train_days": list(TRAIN), "training_requests_per_cutoff": TRAIN_REQUESTS,
        "validation_days": validation_days, "validation_users_per_cutoff": users,
        "candidate_report_sha256": hashlib.sha256(candidate_data).hexdigest(),
        "baseline_model_sha256": hashlib.sha256(old_model_path.read_bytes()).hexdigest(),
        "source_size": source_db.stat().st_size, "source_mtime_ns": source_db.stat().st_mtime_ns,
    }
    report = {"settings": settings, "folds": []}
    args.work_dir.mkdir(parents=True, exist_ok=True)
    cache = args.work_dir / "training_settings.json"
    if args.resume and cache.is_file() and json.loads(cache.read_text(encoding="utf-8")) != settings:
        parser.error("Cached training data came from a different source or candidate configuration")
    if args.resume and cache.is_file() and args.output.is_file():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        if previous["settings"] == settings:
            report = previous
    model_path = args.work_dir / "model.txt"
    manifest_path = args.work_dir / "model-manifest.json"
    paths = [args.work_dir / f"train_{abs(day)}.npz" for day in TRAIN]
    use_cache = args.resume and cache.is_file()
    if not use_cache:
        for path in (*paths, model_path, manifest_path):
            path.unlink(missing_ok=True)
        save(cache, settings)
    for day, path in zip(TRAIN, paths):
        if use_cache and path.is_file():
            continue
        print(f"Training replay {day}d", flush=True)
        with replay_database(args.work_dir, args.source, args.threads) as db:
            build_replay(db, day, TRAIN_REQUESTS, selected, by_user=False)
            collect_training(db, day, path, labelled_only=True, query_graph=selected.recent)
    if use_cache and model_path.is_file() and manifest_path.is_file():
        new_model = lgb.Booster(model_file=str(model_path))
    else:
        new_model = fit(paths, args.threads)
        temp = model_path.with_suffix(".tmp")
        new_model.save_model(str(temp))
        temp.replace(model_path)
        save(manifest_path, {"schema_version": 1, "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                             "candidate_generator": selected.name, "features": list(FEATURES), "train_days": list(TRAIN)})
    training = []
    for day, path in zip(TRAIN, paths):
        with np.load(path) as data:
            labels = data["y"]
            training.append({"cutoff_days": day, "groups": len(data["group"]), "candidates": len(labels),
                             "positive_candidates": int(labels.sum())})
    report["training"] = training
    models = {"old_ranker_new_pool": old_model, "retrained": new_model}
    done = {fold["cutoff_days"] for fold in report["folds"]}
    for reference in validation:
        day = reference["cutoff_days"]
        if day in done:
            continue
        print(f"Validation replay {day}d", flush=True)
        start = perf_counter()
        with replay_database(args.work_dir, args.source, args.threads) as db:
            build_replay(db, day, users, selected, by_user=True)
            result = evaluate_models(db, day, models, selected, args.threads, reference)
        result["runtime_seconds"] = round(perf_counter() - start, 1)
        report["folds"].append(result)
        save(args.output, report)
        print(json.dumps(result), flush=True)
    report["mean_ndcg_at_10"] = {key: float(np.mean([f["ndcg_at_10"][key] for f in report["folds"]]))
                                 for key in ("previous_system", "old_ranker_new_pool", "retrained")}
    save(args.output, report)
    print(json.dumps(report["mean_ndcg_at_10"]), flush=True)


if __name__ == "__main__":
    main()
