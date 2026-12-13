from time import perf_counter

from prepare import DAY, HOUR


def materialize(db, name, query, *, log=True):
    start = perf_counter()
    db.execute(f"CREATE OR REPLACE TABLE {name} AS {query}")
    if log:
        print(f"  {name}: {perf_counter() - start:.1f} s", flush=True)


def replay_requests(db, cutoff, limit, *, by_user=False):
    limit = int(limit)
    if by_user:
        sample = f"""
            SELECT v.* FROM views v SEMI JOIN (
                SELECT DISTINCT uid FROM views ORDER BY hash(uid), uid LIMIT {limit}
            ) u USING (uid)
        """
    else:
        sample = f"SELECT * FROM views ORDER BY hash(uid, anchor), uid, anchor LIMIT {limit}"
    materialize(db, "queries", f"""
        WITH views AS (
            SELECT uid, iid AS anchor, ts AS anchor_ts, mc, loc, reg
            FROM events
            WHERE kind = 1 AND ts > {cutoff - 6 * HOUR} AND ts <= {cutoff}
            QUALIFY row_number() OVER (
                PARTITION BY uid, iid ORDER BY ts DESC, mc, loc, reg
            ) = 1
        ), sample AS ({sample})
        SELECT row_number() OVER (ORDER BY uid, anchor)::INTEGER AS q,
               NULL::VARCHAR AS request_id, * FROM sample ORDER BY q
    """)


def test_requests(db, cutoff, table):
    materialize(db, "test_inputs", f"""
        SELECT row_number() OVER (ORDER BY request_id)::INTEGER AS q,
               requests.*, c.iid IS NOT NULL AS in_catalog, c.mc, c.loc, c.reg
        FROM {table} AS requests LEFT JOIN catalog c ON c.iid = requests.anchor
    """)
    materialize(db, "queries", f"""
        WITH historical AS (
            SELECT r.q, e.mc, e.loc, e.reg FROM test_inputs r
            JOIN events e ON (r.uid, r.anchor, r.anchor_ts) = (e.uid, e.iid, e.ts)
            WHERE NOT r.in_catalog AND e.kind = 1
              AND e.ts >= {cutoff - 6 * HOUR} AND e.ts <= {cutoff}
            QUALIFY row_number() OVER (PARTITION BY r.q ORDER BY e.mc, e.loc, e.reg) = 1
        )
        SELECT r.q, r.request_id, r.uid, r.anchor, r.anchor_ts,
               coalesce(r.mc, h.mc) AS mc, coalesce(r.loc, h.loc) AS loc,
               coalesce(r.reg, h.reg) AS reg
        FROM test_inputs r LEFT JOIN historical h USING (q) ORDER BY r.q
    """)


def build_snapshot(db, cutoff, replay, *, legacy_graph=True):
    materialize(db, "segments", "SELECT DISTINCT mc, reg FROM queries WHERE reg IS NOT NULL")
    materialize(db, "activity", f"""
        SELECT e.iid, arg_max(struct_pack(mc := e.mc, loc := e.loc, reg := e.reg),
                              struct_pack(ts := ts, mc := e.mc, loc := e.loc, reg := e.reg)) AS metadata,
               count(*) FILTER (WHERE kind = 1 AND ts > {cutoff - 7 * DAY})::INTEGER AS views7,
               count(*) FILTER (WHERE kind = 1 AND ts > {cutoff - DAY})::INTEGER AS views1,
               count(*) FILTER (WHERE kind = 2 AND ts > {cutoff - 7 * DAY})::INTEGER AS favs7,
               count(*) FILTER (WHERE kind = 3 AND ts > {cutoff - 7 * DAY})::INTEGER AS contacts7,
               max(ts) AS last_ts
        FROM events e SEMI JOIN segments s USING (mc, reg)
        WHERE ts > {cutoff - 14 * DAY} AND ts <= {cutoff}
        GROUP BY e.iid
    """)
    supply = "SELECT iid, metadata.mc AS mc, metadata.loc AS loc, metadata.reg AS reg FROM activity" if replay else "SELECT iid, mc, loc, reg FROM catalog SEMI JOIN segments USING (mc, reg)"
    materialize(db, "supply", supply)
    materialize(db, "blocked", f"""
        SELECT c.uid, c.iid FROM contacts c
        SEMI JOIN (SELECT DISTINCT uid FROM queries) q USING (uid)
        WHERE first_ts <= {cutoff}
    """)
    materialize(db, "regional_pop", """
        SELECT s.iid, s.mc, s.reg, row_number() OVER (
            PARTITION BY s.mc, s.reg
            ORDER BY a.views7 + 2 * a.views1 + 5 * a.favs7 + 7 * a.contacts7 DESC NULLS LAST,
                     a.last_ts DESC NULLS LAST, s.iid
        )::INTEGER AS regional_rank
        FROM supply s LEFT JOIN activity a USING (iid)
        QUALIFY regional_rank <= 128
    """)
    materialize(db, "local_pop", """
        SELECT s.iid, s.mc, s.reg, s.loc, row_number() OVER (
            PARTITION BY s.mc, s.reg, s.loc
            ORDER BY a.views7 + 2 * a.views1 + 5 * a.favs7 + 7 * a.contacts7 DESC NULLS LAST,
                     a.last_ts DESC NULLS LAST, s.iid
        )::INTEGER AS local_rank
        FROM supply s LEFT JOIN activity a USING (iid)
        SEMI JOIN (SELECT DISTINCT mc, reg, loc FROM queries) q USING (mc, reg, loc)
        QUALIFY local_rank <= 40
    """)
    materialize(db, "personal", f"""
        WITH counts AS (
            SELECT e.uid, e.iid, s.mc, s.reg, max(e.ts) AS personal_ts,
                   count(*) FILTER (WHERE e.kind = 1)::INTEGER AS user_views,
                   count(*) FILTER (WHERE e.kind = 1 AND e.ts > {cutoff - DAY})::INTEGER AS user_views1,
                   count(*) FILTER (WHERE e.kind = 2)::INTEGER AS user_favs
            FROM events e JOIN supply s USING (iid, mc, reg)
            SEMI JOIN (SELECT DISTINCT uid, mc, reg FROM queries) q USING (uid, mc, reg)
            ANTI JOIN blocked b ON b.uid = e.uid AND b.iid = e.iid
            WHERE e.ts <= {cutoff} AND e.kind IN (1, 2)
            GROUP BY e.uid, e.iid, s.mc, s.reg
        )
        SELECT *, row_number() OVER (
            PARTITION BY uid, mc, reg
            ORDER BY personal_ts + {6 * HOUR} * (user_favs > 0)::INTEGER DESC, iid
        )::INTEGER AS personal_rank FROM counts QUALIFY personal_rank <= 100
    """)
    if legacy_graph:
        build_graph(db, cutoff)
    if replay:
        materialize(db, "labels", f"""
            SELECT q.q, c.iid FROM contacts c JOIN supply s USING (iid)
            JOIN queries q ON q.uid = c.uid AND q.mc = s.mc AND q.reg = s.reg
            WHERE c.first_ts > {cutoff} AND c.first_ts <= {cutoff + DAY} AND c.iid <> q.anchor
        """)


def build_graph(db, cutoff):
    materialize(db, "anchors", "SELECT DISTINCT anchor AS iid FROM queries WHERE reg IS NOT NULL")
    materialize(db, "graph_events", f"""
        SELECT uid, iid, mc, reg, ts, kind
        FROM events SEMI JOIN segments USING (mc, reg)
        WHERE ts > {cutoff - 7 * DAY} AND ts <= {cutoff}
    """)
    materialize(db, "graph_edges", f"""
        WITH ordered AS (
            SELECT uid, iid, ts, kind,
                   lag(struct_pack(iid := iid, ts := ts, kind := kind), 1) OVER w AS p1,
                   lag(struct_pack(iid := iid, ts := ts, kind := kind), 2) OVER w AS p2,
                   lag(struct_pack(iid := iid, ts := ts, kind := kind), 3) OVER w AS p3
            FROM graph_events
            WINDOW w AS (PARTITION BY uid, mc, reg ORDER BY ts, iid, kind)
        ), shifted AS (
            SELECT uid, iid, ts, kind, unnest([p1, p2, p3]) AS prev FROM ordered
        ), per_user AS (
            SELECT least(o.iid, prev.iid) AS item_a, greatest(o.iid, prev.iid) AS item_b, uid,
                   max((1.0 + 0.3 * (o.kind::INTEGER + prev.kind::INTEGER - 2)) /
                       (1.0 + (o.ts - prev.ts) / {HOUR}.0) *
                       pow(0.8, ({cutoff} - o.ts) / {DAY}.0))::FLOAT AS weight
            FROM shifted o
            WHERE o.iid <> prev.iid AND o.ts - prev.ts <= {6 * HOUR}
              AND (o.iid IN (SELECT iid FROM anchors) OR prev.iid IN (SELECT iid FROM anchors))
            GROUP BY ALL
        )
        SELECT item_a, item_b, count(*)::INTEGER AS support, sum(weight)::FLOAT AS edge_weight
        FROM per_user GROUP BY item_a, item_b
    """)
    materialize(db, "neighbors", """
        WITH directed AS (
            SELECT item_a AS anchor, item_b AS iid, support, edge_weight FROM graph_edges
            UNION ALL
            SELECT item_b AS anchor, item_a AS iid, support, edge_weight FROM graph_edges
        ), weighted AS (
            SELECT d.anchor, s.iid, s.mc, s.reg, d.support, d.edge_weight,
                   (d.edge_weight / pow(1 + coalesce(a.views7, 0), 0.30))::FLOAT AS similarity
            FROM directed d JOIN supply s USING (iid)
            SEMI JOIN anchors k ON k.iid = d.anchor
            LEFT JOIN activity a ON a.iid = d.iid
        )
        SELECT *, row_number() OVER (
            PARTITION BY anchor, mc, reg ORDER BY similarity DESC, support DESC, iid
        )::INTEGER AS graph_rank FROM weighted QUALIFY graph_rank <= 100
    """)
    db.execute("DROP TABLE graph_events")
    db.execute("DROP TABLE graph_edges")


FEATURES = (
    "regional_rank", "local_rank", "personal_rank", "graph_rank", "support", "edge_weight",
    "similarity", "fusion", "same_location", "views7", "views1", "favs7", "contacts7",
    "item_age_hours", "user_views", "user_views1", "user_favs", "personal_age_hours",
    "personal_after_anchor", "anchor_age_hours",
)


def candidate_batch(db, cutoff, start, stop, replay, *, labelled_only=False, query_graph=False):
    target = "l.iid IS NOT NULL" if replay else "false"
    label_join = "LEFT JOIN labels l ON l.q = r.q AND l.iid = r.iid" if replay else ""
    label_filter = "AND q IN (SELECT q FROM labels)" if labelled_only else ""
    graph_table = "query_neighbors" if query_graph else "neighbors"
    graph_key = "n.q = b.q" if query_graph else "(n.anchor, n.mc, n.reg) = (b.anchor, b.mc, b.reg)"
    return db.sql(f"""
        WITH batch AS (SELECT * FROM queries WHERE q BETWEEN {start} AND {stop} {label_filter}),
        generated AS (
            SELECT b.q, p.iid, p.regional_rank, NULL::INTEGER AS local_rank,
                   NULL::INTEGER AS personal_rank, NULL::INTEGER AS graph_rank
            FROM batch b JOIN regional_pop p USING (mc, reg)
            UNION ALL
            SELECT b.q, p.iid, NULL, p.local_rank, NULL, NULL FROM batch b JOIN local_pop p USING (mc, reg, loc)
            UNION ALL
            SELECT b.q, p.iid, NULL, NULL, p.personal_rank, NULL FROM batch b JOIN personal p USING (uid, mc, reg)
            UNION ALL
            SELECT b.q, n.iid, NULL, NULL, NULL, n.graph_rank FROM batch b JOIN {graph_table} n ON {graph_key}
        ), combined AS (
            SELECT g.q, g.iid, min(regional_rank) AS regional_rank, min(local_rank) AS local_rank,
                   min(personal_rank) AS personal_rank, min(graph_rank) AS graph_rank
            FROM generated g JOIN batch b USING (q)
            ANTI JOIN blocked x ON x.uid = b.uid AND x.iid = g.iid
            WHERE g.iid <> b.anchor GROUP BY g.q, g.iid
        ), fused AS (
            SELECT *, (coalesce(0.65 / (12 + regional_rank), 0) + coalesce(0.95 / (12 + local_rank), 0)
                    + coalesce(3.5 / (8 + personal_rank), 0) + coalesce(1.5 / (12 + graph_rank), 0))::FLOAT AS fusion,
                   count(regional_rank) OVER (PARTITION BY q ORDER BY regional_rank NULLS LAST, iid) AS regional_position
            FROM combined
        ), ranked AS (
            SELECT *, row_number() OVER (PARTITION BY q ORDER BY fusion DESC, iid)::INTEGER AS candidate_rank
            FROM fused QUALIFY candidate_rank <= 100 OR (regional_rank IS NOT NULL AND regional_position <= 10)
        )
        SELECT r.q, r.iid, candidate_rank, regional_position::INTEGER AS regional_position,
               {target} AS relevant,
               r.regional_rank, r.local_rank, r.personal_rank, r.graph_rank,
               n.support, n.edge_weight, n.similarity, r.fusion,
               (s.loc = b.loc)::INTEGER AS same_location,
               coalesce(a.views7, 0) AS views7, coalesce(a.views1, 0) AS views1,
               coalesce(a.favs7, 0) AS favs7, coalesce(a.contacts7, 0) AS contacts7,
               (({cutoff} - a.last_ts) / {HOUR}.0)::FLOAT AS item_age_hours,
               p.user_views, p.user_views1, p.user_favs,
               (({cutoff} - p.personal_ts) / {HOUR}.0)::FLOAT AS personal_age_hours,
               (p.personal_ts > b.anchor_ts)::INTEGER AS personal_after_anchor,
               (({cutoff} - b.anchor_ts) / {HOUR}.0)::FLOAT AS anchor_age_hours
        FROM ranked r JOIN batch b USING (q) JOIN supply s USING (iid)
        LEFT JOIN activity a USING (iid)
        LEFT JOIN {graph_table} n ON {graph_key} AND n.iid = r.iid
        LEFT JOIN personal p ON p.uid = b.uid AND p.iid = r.iid AND p.mc = b.mc AND p.reg = b.reg
        {label_join}
        ORDER BY r.q, candidate_rank
    """).fetchnumpy()
