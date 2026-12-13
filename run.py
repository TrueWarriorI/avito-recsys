import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np

from candidates import FEATURES, build_snapshot, candidate_batch, replay_requests, test_requests
from prepare import DAY, connect, prepare


TRAIN = (-7, -4)
VALIDATION = -2
TRAIN_REQUESTS = 65_000
VALIDATION_REQUESTS = 85_000
BATCH = 8_000
DISCOUNTS = 1 / np.log2(np.arange(2, 12))
IDEAL_DCG = np.r_[0, np.cumsum(DISCOUNTS)]


def batches(db, cutoff, replay, *, prepare_batch=None, **candidate_options):
    size = db.execute("SELECT count(*) FROM queries").fetchall()[0][0]
    for start in range(1, size + 1, BATCH):
        stop = min(size, start + BATCH - 1)
        if prepare_batch is not None:
            prepare_batch(db, start, stop)
        yield start, stop, candidate_batch(db, cutoff, start, stop, replay, **candidate_options)


def features(rows, mask):
    matrix = np.empty((np.count_nonzero(mask), len(FEATURES)), dtype=np.float32)
    for column, name in enumerate(FEATURES):
        matrix[:, column] = np.ma.asarray(rows[name][mask], dtype=np.float32).filled(np.nan)
    return matrix


def collect_training(db, day, path, **candidate_options):
    xs, ys, groups = [], [], []
    for start, stop, rows in batches(db, day * DAY, True, **candidate_options):
        ids = rows["q"]
        present = rows["candidate_rank"] <= 100
        positive = np.unique(ids[present & rows["relevant"]])
        mask = present & np.isin(ids, positive)
        if np.any(mask):
            xs.append(features(rows, mask))
            ys.append(rows["relevant"][mask].astype(np.int8))
            groups.append(np.unique(ids[mask], return_counts=True)[1])
        print(f"  train {day}d: {stop}", flush=True)
    if not xs:
        raise ValueError(f"No candidate positives at cutoff {day}d")
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, x=np.concatenate(xs), y=np.concatenate(ys), group=np.concatenate(groups))
    temp.replace(path)


def fit(paths, threads):
    with_arrays = []
    for path in paths:
        with np.load(path) as data:
            with_arrays.append((data["x"], data["y"], data["group"]))
    x, y, group = (np.concatenate(arrays) for arrays in zip(*with_arrays))
    print(f"Training: {len(group)} queries, {len(y)} candidates, {int(y.sum())} positives", flush=True)
    data = lgb.Dataset(x, label=y, group=group, feature_name=list(FEATURES))
    return lgb.train({
        "objective": "lambdarank", "metric": "ndcg", "eval_at": [10],
        "lambdarank_truncation_level": 13,
        "num_leaves": 23, "min_data_in_leaf": 90, "learning_rate": 0.045,
        "lambda_l2": 3.0, "feature_fraction": 0.9, "verbosity": -1,
        "num_threads": threads, "deterministic": True, "force_col_wise": True, "seed": 42,
    }, data, num_boost_round=160)


def order_by_model(rows, mask, model, threads):
    q, iid = rows["q"][mask], rows["iid"][mask]
    if not len(q):
        return np.empty(0, dtype=np.int64)
    score = model.predict(features(rows, mask), num_threads=threads)
    return np.lexsort((iid, rows["candidate_rank"][mask], -score, q))


def positions(ids):
    first = np.r_[True, ids[1:] != ids[:-1]] if len(ids) else np.empty(0, dtype=bool)
    seq = np.arange(len(ids))
    return seq - np.maximum.accumulate(np.where(first, seq, 0))


def dcg(q, labels, result):
    rank = positions(q)
    hit = labels & (rank < 10)
    np.add.at(result, q[hit], DISCOUNTS[rank[hit]])


def score_replay(db, cutoff, model, threads, **candidate_options):
    size = db.execute("SELECT count(*) FROM queries").fetchall()[0][0]
    counts = np.zeros(size + 1, dtype=np.int32)
    for q, n in db.execute("SELECT q, count(*) FROM labels GROUP BY q").fetchall():
        counts[q] = n
    retrieved = np.zeros_like(counts)
    scores = {key: np.zeros(size + 1) for key in ("popularity", "fusion", "lambdarank")}
    hits = []
    for _, stop, rows in batches(db, cutoff, True, **candidate_options):
        mask = rows["candidate_rank"] <= 100
        labels, q = rows["relevant"][mask], rows["q"][mask]
        np.add.at(retrieved, q[labels], 1)
        hits.extend(zip(q[labels].tolist(), rows["iid"][mask][labels].tolist()))
        dcg(q, labels, scores["fusion"])
        order = order_by_model(rows, mask, model, threads)
        dcg(q[order], labels[order], scores["lambdarank"])
        regional = ~np.ma.getmaskarray(rows["regional_rank"]) & (rows["regional_position"] <= 10)
        relevant_regional = regional & rows["relevant"]
        np.add.at(scores["popularity"], rows["q"][relevant_regional],
                  DISCOUNTS[rows["regional_position"][relevant_regional] - 1])
        print(f"  validation: {stop}", flush=True)
    return counts, retrieved, scores, hits


def evaluate(db, cutoff, model, threads):
    counts, retrieved, scores, _ = score_replay(db, cutoff, model, threads)
    size = len(counts) - 1
    positive = counts > 0
    if not np.any(positive):
        raise ValueError("The validation cutoff has no eligible labels")
    ideal = IDEAL_DCG[np.minimum(counts[positive], 10)]
    report = {
        "cutoff_days": cutoff / DAY, "requests": size, "requests_with_labels": int(positive.sum()),
        "eligible_labels": int(counts.sum()), "retrieved_labels_at_100": int(retrieved.sum()),
        "recall_at_100": float(np.mean(retrieved[positive] / counts[positive])),
        "ndcg_at_10": {name: float(np.mean(value[positive] / ideal)) for name, value in scores.items()},
        "ndcg_at_10_all_requests": {name: float(np.sum(value[positive] / ideal) / size)
                                     for name, value in scores.items()},
    }
    report["selected"] = max(("fusion", "lambdarank"), key=report["ndcg_at_10"].get)
    print(json.dumps(report, indent=2), flush=True)
    return report


def fill_short(db, selected, start, stop):
    short = [str(q) for q in range(start, stop + 1) if len(selected.get(q, ())) < 10]
    if not short:
        return
    options = db.execute(f"""
        SELECT q.q, s.iid, row_number() OVER (
            PARTITION BY q.q ORDER BY
                a.views7 + 2 * a.views1 + 5 * a.favs7 + 7 * a.contacts7 DESC NULLS LAST,
                a.last_ts DESC NULLS LAST, s.iid
        ) AS rank
        FROM queries q JOIN supply s USING (mc, reg)
        ANTI JOIN blocked b ON b.uid = q.uid AND b.iid = s.iid
        LEFT JOIN activity a ON a.iid = s.iid
        WHERE q.q IN ({','.join(short)}) AND s.iid <> q.anchor
        QUALIFY rank <= 10 ORDER BY q.q, rank
    """).fetchall()
    for q, item, _ in options:
        current = selected.setdefault(q, [])
        if item not in current and len(current) < 10:
            current.append(item)


def predict(db, model, selected_model, threads, out_dir, extra, **candidate_options):
    names = ("answer.csv", "answer_extra.csv") if extra else ("answer.csv",)
    temporary = [out_dir / (name + ".tmp") for name in names]
    files = [path.open("w", encoding="utf-8", newline="") for path in temporary]
    short_counts = [0 for _ in files]
    start_time = perf_counter()
    try:
        writers = [csv.writer(file, lineterminator="\n") for file in files]
        for writer in writers:
            writer.writerow(("request_id", "item_ids"))
        for start, stop, rows in batches(db, 0, False, **candidate_options):
            mask = rows["candidate_rank"] <= 100
            ids, items = rows["q"][mask], rows["iid"][mask]
            if selected_model == "lambdarank":
                order = order_by_model(rows, mask, model, threads)
                ids, items = ids[order], items[order]
            top = positions(ids) < 10
            selected = {}
            for q, item in zip(ids[top].tolist(), items[top].tolist()):
                selected.setdefault(q, []).append(item)
            fill_short(db, selected, start, stop)
            metadata = db.execute(f"""
                SELECT q.q, q.request_id, r.request_id IS NOT NULL AS scored
                FROM queries q LEFT JOIN requests r USING (request_id)
                WHERE q.q BETWEEN {start} AND {stop} ORDER BY q.q
            """).fetchall()
            for q, request, scored in metadata:
                items = selected.get(q, ())
                row = request, " ".join(map(str, items))
                if scored:
                    writers[0].writerow(row)
                    short_counts[0] += len(items) < 10
                if extra:
                    writers[1].writerow(row)
                    short_counts[1] += len(items) < 10
            if start == 1 or stop % (5 * BATCH) == 0 or len(metadata) < BATCH:
                print(f"  prediction: {stop} requests, {perf_counter() - start_time:.1f} s", flush=True)
    finally:
        for file in files:
            file.close()
    if temporary[0].stat().st_size > 5_000_000:
        raise ValueError("answer.csv is larger than 5 MB")
    for path, name, short in zip(temporary, names, short_counts):
        path.replace(out_dir / name)
        print(f"{name}: {short} lists shorter than 10", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data", type=Path)
    parser.add_argument("--work-dir", default="_work", type=Path)
    parser.add_argument("--output-dir", default=".", type=Path)
    parser.add_argument("--threads", default=3, type=int)
    parser.add_argument("--resume", action="store_true", help="Reuse completed training folds and test snapshot for these inputs")
    parser.add_argument("--stage", choices=("all", "validate", "predict"), default="all")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics = args.output_dir / "metrics.json"
    model_path = args.work_dir / "model.txt"
    snapshot_marker = args.work_dir / "test_snapshot.txt"
    with connect(args.work_dir, args.threads) as db:
        prepare(db, args.data_dir)
        if args.stage != "predict":
            snapshot_marker.unlink(missing_ok=True)
            paths = [args.work_dir / f"train_{-day}.npz" for day in TRAIN]
            for day, path in zip(TRAIN, paths):
                if args.resume and path.exists():
                    continue
                print(f"Training snapshot {day}d", flush=True)
                replay_requests(db, day * DAY, TRAIN_REQUESTS)
                build_snapshot(db, day * DAY, True)
                collect_training(db, day, path)
            model = fit(paths, args.threads)
            model.save_model(str(model_path))
            print(f"Validation snapshot {VALIDATION}d", flush=True)
            replay_requests(db, VALIDATION * DAY, VALIDATION_REQUESTS)
            build_snapshot(db, VALIDATION * DAY, True)
            report = evaluate(db, VALIDATION * DAY, model, args.threads)
            metrics.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        else:
            model = lgb.Booster(model_file=str(model_path))
            report = json.loads(metrics.read_text(encoding="utf-8"))
        if args.stage != "validate":
            extra = (args.data_dir / "requests_extra.parquet").exists()
            table = "requests_extra" if extra else "requests"
            absent = db.execute(f"SELECT count(*) FROM requests ANTI JOIN {table} t USING (request_id, uid, anchor, anchor_ts)").fetchall()[0][0]
            if absent:
                raise ValueError(f"{absent} scored requests missing from {table}")
            if not (args.resume and snapshot_marker.exists() and snapshot_marker.read_text() == table):
                snapshot_marker.unlink(missing_ok=True)
                print("Test snapshot", flush=True)
                test_requests(db, 0, table)
                build_snapshot(db, 0, False)
                snapshot_marker.write_text(table, encoding="utf-8")
            predict(db, model, report["selected"], args.threads, args.output_dir, extra)


if __name__ == "__main__":
    main()
