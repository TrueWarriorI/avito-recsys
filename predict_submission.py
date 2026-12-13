import argparse
import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import lightgbm as lgb

from candidate_experiment import EXPERIMENTS
from candidates import FEATURES
from prepare import connect, sql_path
from run import predict
from session_graph import build_session_edges, merge_recent_neighbors, select_session_neighbors
from verify import check_outputs


@contextmanager
def test_database(work_dir, threads, source):
    marker = source / "test_snapshot.txt"
    if not marker.is_file() or marker.read_text(encoding="utf-8").strip() != "requests_extra":
        raise ValueError("The source directory needs the full cutoff-0 test snapshot")
    with connect(work_dir, threads, transient=True) as db:
        db.execute("SET memory_limit = '3000MB'")
        db.execute(f"ATTACH {sql_path(source / 'recsys.duckdb')} AS baseline (READ_ONLY)")
        for table in ("queries", "requests", "requests_extra", "catalog", "contacts", "supply", "events",
                      "activity", "segments", "blocked", "regional_pop", "local_pop", "personal"):
            db.execute(f"CREATE TEMP VIEW {table} AS SELECT * FROM baseline.main.{table}")
        yield db


def main():
    parser = argparse.ArgumentParser(description="Build both cutoff-0 CSVs with the iteration-4 LambdaRank bundle.")
    parser.add_argument("--source", type=Path, default=Path("_work"))
    parser.add_argument("--bundle", type=Path, default=Path("_work/iteration4"))
    parser.add_argument("--work-dir", type=Path, default=Path("_work/iteration5"))
    parser.add_argument("--output-dir", type=Path, default=Path("iteration5"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out in (Path.cwd().resolve(), args.source.resolve().parent) or args.threads < 1:
        parser.error("Choose a separate output directory and a positive thread count")
    manifest = json.loads((args.bundle / "model-manifest.json").read_text(encoding="utf-8"))
    model_path = args.bundle / "model.txt"
    variants = {v.name: v for v in EXPERIMENTS}
    variant = variants.get(manifest.get("candidate_generator"))
    if (variant is None or manifest.get("schema_version") != 1 or manifest.get("features") != list(FEATURES)
            or manifest.get("model_sha256") != hashlib.sha256(model_path.read_bytes()).hexdigest()):
        raise ValueError("Invalid or incompatible model bundle")
    model = lgb.Booster(model_file=str(model_path))
    if model.feature_name() != list(FEATURES):
        raise ValueError("Feature order in the model differs from the serving features")

    staged = out / ".pending"
    staged.mkdir(parents=True, exist_ok=True)
    tick = perf_counter()
    with test_database(args.work_dir, args.threads, args.source) as db:
        build_session_edges(db, 0, max_window=variant.window)
        select_session_neighbors(db, variant)
        db.execute("DROP TABLE session_edges")
        print(f"Test graph ready after {perf_counter() - tick:.1f} s", flush=True)

        def prepare_batch(connection, start, stop):
            merge_recent_neighbors(connection, labelled_only=False, bounds=(start, stop))

        predict(db, model, "lambdarank", args.threads, staged, extra=True,
                query_graph=variant.recent, prepare_batch=prepare_batch if variant.recent else None)
    with test_database(args.work_dir, args.threads, args.source) as db:
        report = check_outputs(db, staged, extra_required=True)
    for name in ("answer.csv", "answer_extra.csv"):
        (staged / name).replace(out / name)
    staged.rmdir()
    print(json.dumps({"output_dir": str(out), "generator": variant.name, "checks": report}, indent=2), flush=True)


if __name__ == "__main__":
    main()
