import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from prepare import connect, sql_path


IDS = re.compile(r"-?[0-9]+(?: -?[0-9]+)*")


def check_file(db, file, source):
    sizes = Counter()
    seen = set()
    with file.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != ["request_id", "item_ids"]:
            raise ValueError(f"Invalid header in {file}")
        for row in rows:
            if len(row) != 2 or not row[0] or row[0] in seen:
                raise ValueError(f"Invalid or duplicate row in {file}: {row}")
            if row[1] and not IDS.fullmatch(row[1]):
                raise ValueError(f"Invalid item_ids in {file}: {row}")
            items = [int(value) for value in row[1].split()]
            if len(items) > 10 or len(items) != len(set(items)):
                raise ValueError(f"Invalid number of distinct items in {file}: {row}")
            seen.add(row[0])
            sizes[len(items)] += 1

    db.execute(f"""
        CREATE OR REPLACE TEMP VIEW submitted AS
        SELECT request_id,
               CASE WHEN item_ids IS NULL THEN []::INTEGER[]
                    ELSE list_transform(string_split(item_ids, ' '), lambda x: x::INTEGER)
               END AS items
        FROM read_csv({sql_path(file)}, columns = {{'request_id': 'VARCHAR', 'item_ids': 'VARCHAR'}}, header = true)
    """)
    missing, unknown = db.execute(f"""
        SELECT (SELECT count(*) FROM {source} ANTI JOIN submitted USING (request_id)),
               (SELECT count(*) FROM submitted ANTI JOIN {source} USING (request_id))
    """).fetchall()[0]
    if missing or unknown:
        raise ValueError(f"{file}: {missing} missing requests and {unknown} unknown ones")
    bad = db.execute("""
        WITH recs AS (
            SELECT r.request_id, q.uid, q.anchor, q.mc, q.reg, unnest(r.items) AS iid
            FROM submitted r JOIN queries q USING (request_id)
        )
        SELECT count(*), count(*) FILTER (WHERE c.iid IS NULL OR c.mc IS DISTINCT FROM r.mc
                OR c.reg IS DISTINCT FROM r.reg OR r.reg IS NULL OR r.iid = r.anchor
                OR x.first_ts <= 0)
        FROM recs r LEFT JOIN catalog c ON c.iid = r.iid
        LEFT JOIN contacts x ON (r.uid, r.iid) = (x.uid, x.iid)
    """).fetchall()[0]
    if bad[1] or bad[0] != sum(size * count for size, count in sizes.items()):
        raise ValueError(f"{file}: ineligible recommendations or missing query metadata: {bad}")
    short = db.execute("""
        WITH shorter AS (
            SELECT q.q, q.uid, q.anchor, q.mc, q.reg, len(r.items) AS shown
            FROM submitted r JOIN queries q USING (request_id) WHERE len(r.items) < 10
        ), eligible AS (
            SELECT q.q, count(*) AS available
            FROM shorter q JOIN catalog c USING (mc, reg)
            ANTI JOIN contacts x ON x.uid = q.uid AND x.iid = c.iid AND x.first_ts <= 0
            WHERE c.iid <> q.anchor GROUP BY q.q
        )
        SELECT count(*) FILTER (WHERE q.shown < least(10, coalesce(e.available, 0))),
               count(*) FILTER (WHERE q.shown = 0 AND q.reg IS NULL),
               count(*) FILTER (WHERE q.shown = 0 AND q.reg IS NOT NULL)
        FROM shorter q LEFT JOIN eligible e USING (q)
    """).fetchall()[0]
    if short[0]:
        raise ValueError(f"{file}: {short[0]} short lists could have been filled")
    return {"bytes": file.stat().st_size, "requests": len(seen), "items": bad[0],
            "list_lengths": dict(sorted(sizes.items())), "empty_without_region": short[1],
            "empty_with_region": short[2]}


def check_outputs(db, output_dir, *, extra_required):
    report = {}
    for name, source in (("answer.csv", "requests"), ("answer_extra.csv", "requests_extra")):
        file = output_dir / name
        if name == "answer_extra.csv" and not file.exists() and not extra_required:
            continue
        report[name] = check_file(db, file, source)
    if report["answer.csv"]["bytes"] > 5_000_000:
        raise ValueError("answer.csv is larger than 5 MB")
    if "answer_extra.csv" in report:
        db.execute(f"""
            CREATE OR REPLACE TEMP VIEW scored AS
            SELECT request_id, item_ids FROM read_csv({sql_path(output_dir / 'answer.csv')},
                columns = {{'request_id': 'VARCHAR', 'item_ids': 'VARCHAR'}}, header = true)
        """)
        different = db.execute("""
            SELECT count(*) FROM scored r JOIN submitted s USING (request_id)
            WHERE coalesce(r.item_ids, '') <> array_to_string(s.items, ' ')
                  OR ((r.item_ids IS NULL) <> (len(s.items) = 0))
        """).fetchall()[0][0]
        if different:
            raise ValueError(f"{different} requests differ between the two files")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", default="_work", type=Path)
    parser.add_argument("--output-dir", default=".", type=Path)
    parser.add_argument("--threads", default=3, type=int)
    args = parser.parse_args()
    marker = args.work_dir / "test_snapshot.txt"
    if not marker.exists():
        raise ValueError("Run test prediction before checking its files")
    with connect(args.work_dir, args.threads) as db:
        report = check_outputs(db, args.output_dir, extra_required=marker.read_text() == "requests_extra")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
