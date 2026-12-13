import argparse
import hashlib
import sqlite3
from pathlib import Path
from time import perf_counter

import duckdb

from prepare import sql_path


def copy_table(source, destination, name, columns, query):
    start = perf_counter()
    result = source.execute(query)
    placeholders = ','.join('?' for _ in range(columns))
    count = 0
    while rows := result.fetchmany(20_000):
        destination.executemany(f"INSERT INTO {name} VALUES ({placeholders})", rows)
        count += len(rows)
    print(f"{name}: {count:,} rows, {perf_counter() - start:.1f} s", flush=True)


def export_index(source, destination, users, cutoff, model_version):
    source.execute(f"""
        CREATE TEMP TABLE picked AS
        SELECT q.* FROM queries q SEMI JOIN (
            SELECT DISTINCT uid FROM queries ORDER BY hash(uid), uid LIMIT {users}
        ) u USING (uid)
    """)
    source.execute("CREATE TEMP TABLE picked_segments AS SELECT DISTINCT mc, reg FROM picked")
    destination.executescript("""
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        PRAGMA cache_size = -64000;
        CREATE TABLE metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE trace (request_id TEXT PRIMARY KEY, uid INTEGER, anchor INTEGER, anchor_ts INTEGER);
        CREATE TABLE stock (iid INTEGER PRIMARY KEY, mc INTEGER, reg INTEGER, loc INTEGER,
                            views7 INTEGER, views1 INTEGER, favs7 INTEGER, contacts7 INTEGER,
                            last_ts INTEGER, popularity INTEGER);
        CREATE TABLE regional (mc INTEGER, reg INTEGER, rank INTEGER, iid INTEGER,
                               PRIMARY KEY (mc, reg, rank)) WITHOUT ROWID;
        CREATE TABLE local (mc INTEGER, reg INTEGER, loc INTEGER, rank INTEGER, iid INTEGER,
                            PRIMARY KEY (mc, reg, loc, rank)) WITHOUT ROWID;
        CREATE TABLE personal (uid INTEGER, mc INTEGER, reg INTEGER, rank INTEGER, iid INTEGER,
                               last_ts INTEGER, views INTEGER, views1 INTEGER, favs INTEGER,
                               PRIMARY KEY (uid, mc, reg, rank)) WITHOUT ROWID;
        CREATE TABLE graph (anchor INTEGER, mc INTEGER, reg INTEGER, rank INTEGER, iid INTEGER,
                            support INTEGER, weight REAL, similarity REAL,
                            PRIMARY KEY (anchor, mc, reg, rank)) WITHOUT ROWID;
        CREATE TABLE blocked (uid INTEGER, iid INTEGER, PRIMARY KEY (uid, iid)) WITHOUT ROWID;
    """)
    destination.executemany("INSERT INTO metadata VALUES (?, ?)", (
        ("cutoff_us", str(cutoff)), ("model_sha256", model_version), ("sample_users", str(users)),
    ))
    copy_table(source, destination, "trace", 4, "SELECT request_id,uid,anchor,anchor_ts FROM picked")
    copy_table(source, destination, "regional", 4, """
        SELECT p.mc,p.reg,regional_rank,iid FROM regional_pop p SEMI JOIN picked_segments USING (mc,reg)
        ORDER BY p.mc,p.reg,regional_rank
    """)
    copy_table(source, destination, "local", 5, """
        SELECT p.mc,p.reg,p.loc,local_rank,iid FROM local_pop p
        SEMI JOIN (SELECT DISTINCT mc,reg,loc FROM picked) k USING (mc,reg,loc)
        ORDER BY p.mc,p.reg,p.loc,local_rank
    """)
    copy_table(source, destination, "personal", 9, """
        SELECT p.uid,p.mc,p.reg,personal_rank,iid,personal_ts,user_views,user_views1,user_favs
        FROM personal p SEMI JOIN (SELECT DISTINCT uid,mc,reg FROM picked) k USING (uid,mc,reg)
        ORDER BY p.uid,p.mc,p.reg,personal_rank
    """)
    copy_table(source, destination, "graph", 8, """
        SELECT n.anchor,n.mc,n.reg,graph_rank,iid,support,edge_weight,similarity
        FROM neighbors n SEMI JOIN (SELECT DISTINCT anchor,mc,reg FROM picked) k USING (anchor,mc,reg)
        ORDER BY n.anchor,n.mc,n.reg,graph_rank
    """)
    copy_table(source, destination, "blocked", 2, """
        SELECT uid,iid FROM blocked SEMI JOIN (SELECT DISTINCT uid FROM picked) USING (uid) ORDER BY uid,iid
    """)
    # Keep the large catalog join and sort within the export memory budget.
    step = 2 ** 29
    for lower in range(-(2 ** 31), 2 ** 31, step):
        upper = lower + step
        copy_table(source, destination, "stock", 10, f"""
            WITH items AS (
                SELECT * FROM supply SEMI JOIN picked_segments USING (mc,reg)
                WHERE iid >= {lower} AND iid < {upper}
            ), activity_slice AS (
                SELECT * FROM activity WHERE iid >= {lower} AND iid < {upper}
            )
            SELECT s.iid,s.mc,s.reg,s.loc,coalesce(a.views7,0),coalesce(a.views1,0),coalesce(a.favs7,0),
                   coalesce(a.contacts7,0),a.last_ts,a.views7+2*a.views1+5*a.favs7+7*a.contacts7
            FROM items s LEFT JOIN activity_slice a USING (iid) ORDER BY s.iid
        """)
    destination.execute("CREATE INDEX stock_segment ON stock (mc, reg, popularity DESC, last_ts DESC, iid)")
    destination.commit()


def main():
    parser = argparse.ArgumentParser(description="Export serving tables for a reproducible sample of test users.")
    parser.add_argument("--source", type=Path, default=Path("_work"))
    parser.add_argument("--output", type=Path, default=Path("_work/serving/snapshot.sqlite3"))
    parser.add_argument("--users", type=int, default=3000)
    args = parser.parse_args()
    if args.users < 1:
        parser.error("--users must be positive")
    if not (args.source / "test_snapshot.txt").is_file():
        parser.error("Create the cutoff-0 test snapshot with run.py before export.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".building.sqlite3")
    temp.unlink(missing_ok=True)
    model_version = hashlib.sha256((args.source / "model.txt").read_bytes()).hexdigest()
    try:
        with duckdb.connect(str(args.source / "recsys.duckdb"), read_only=True) as db:
            db.execute("SET threads = 3")
            db.execute("SET memory_limit = '950MB'")
            db.execute("SET preserve_insertion_order = false")
            db.execute(f"SET temp_directory = {sql_path(args.output.parent / 'spill')}")
            destination = sqlite3.connect(temp)
            try:
                export_index(db, destination, args.users, 0, model_version)
            finally:
                destination.close()
        temp.replace(args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{args.output}: {args.output.stat().st_size:,} bytes", flush=True)


if __name__ == "__main__":
    main()
