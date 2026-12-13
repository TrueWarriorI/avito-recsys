import argparse
from pathlib import Path

import duckdb


DAY = 86_400_000_000
HOUR = DAY // 24


def sql_path(path):
    return "'" + Path(path).resolve().as_posix().replace("'", "''") + "'"


def connect(work_dir, threads, *, transient=False):
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    db = duckdb.connect(":memory:" if transient else str(work_dir / "recsys.duckdb"))
    db.execute(f"SET threads = {int(threads)}")
    db.execute("SET memory_limit = '1800MB'" if transient else "SET memory_limit = '950MB'")
    db.execute(f"SET temp_directory = {sql_path(work_dir / 'spill')}")
    db.execute("SET preserve_insertion_order = false")
    db.execute("SET enable_progress_bar = false")
    return db


def prepare(db, data_dir):
    data_dir = Path(data_dir)
    files = {name: sql_path(data_dir / f"{name}.parquet") for name in
             ("history", "catalog", "requests", "requests_extra")}
    db.execute(f"""
        CREATE TABLE IF NOT EXISTS events AS
        SELECT user_id AS uid, item_id AS iid, microcat_id AS mc,
               location_id AS loc, region_id AS reg, event_time_offset_us AS ts,
               CASE event_type WHEN 'view' THEN 1 WHEN 'favorite' THEN 2
                    WHEN 'first_text_message' THEN 3 ELSE error('Unknown event type') END::UTINYINT AS kind
        FROM read_parquet({files['history']})
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS contacts AS
        SELECT uid, iid, min(ts) AS first_ts FROM events WHERE kind = 3 GROUP BY uid, iid
    """)
    db.execute(f"""
        CREATE TABLE IF NOT EXISTS catalog AS
        SELECT item_id AS iid, microcat_id AS mc, location_id AS loc, region_id AS reg
        FROM read_parquet({files['catalog']})
    """)
    for name in ("requests", "requests_extra"):
        path = data_dir / f"{name}.parquet"
        if name == "requests_extra" and not path.exists():
            continue
        db.execute(f"""
            CREATE TABLE IF NOT EXISTS {name} AS
            SELECT request_id, user_id AS uid, anchor_item_id AS anchor,
                   anchor_view_offset_us AS anchor_ts
            FROM read_parquet({files[name]})
        """)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--work-dir", default="_work")
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    with connect(args.work_dir, args.threads) as db:
        prepare(db, args.data_dir)
        print("События", db.sql("SELECT kind, count(*), min(ts), max(ts) FROM events GROUP BY kind ORDER BY kind").fetchall())
        print("Каталог", db.execute("SELECT count(*), count(DISTINCT iid), count(*) FILTER (WHERE reg IS NULL) FROM catalog").fetchall()[0])
        print("Запросы", db.execute("SELECT count(*), count(DISTINCT request_id), count(DISTINCT uid), count(DISTINCT anchor) FROM requests").fetchall()[0])


if __name__ == "__main__":
    main()
