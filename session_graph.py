from dataclasses import dataclass

from candidates import materialize
from prepare import DAY, HOUR


SESSION_GAP = HOUR // 2
RECENT_WEIGHTS = (0.75, 0.60, 0.45)
DIRECTED_WEIGHT = 2.0


@dataclass(frozen=True)
class GraphVariant:
    name: str
    window: int
    directed: bool = False
    recent: bool = False


VARIANTS = (
    GraphVariant("session5", 5),
    GraphVariant("session10", 10),
    GraphVariant("session5_directed", 5, directed=True),
    GraphVariant("session10_directed", 10, directed=True),
)


def prepare_recent_seeds(db):
    # Four entries leave up to three seeds after the anchor is excluded.
    materialize(db, "recent_seeds", """
        SELECT uid, mc, reg, iid, row_number() OVER (
            PARTITION BY uid, mc, reg ORDER BY personal_ts DESC, user_favs DESC, iid
        )::INTEGER AS seed_rank
        FROM personal p SEMI JOIN (SELECT DISTINCT uid, mc, reg FROM queries) q USING (uid, mc, reg)
        QUALIFY seed_rank <= 4
    """)


def build_session_edges(db, cutoff, *, labelled_only=False, max_window=10):
    if max_window not in (5, 10):
        raise ValueError("The supported session windows are 5 and 10")
    prepare_recent_seeds(db)
    labelled = "SEMI JOIN (SELECT DISTINCT q FROM labels) USING(q)" if labelled_only else ""
    materialize(db, "session_seeds", f"""
        WITH active_queries AS (SELECT * FROM queries {labelled})
        SELECT DISTINCT anchor AS iid FROM active_queries WHERE reg IS NOT NULL
        UNION SELECT s.iid FROM recent_seeds s SEMI JOIN active_queries USING(uid,mc,reg)
    """)
    materialize(db, "session_events", f"""
        SELECT uid,iid,mc,reg,ts,kind FROM events SEMI JOIN segments USING (mc,reg)
        WHERE ts > {cutoff - 7 * DAY} AND ts <= {cutoff}
    """)
    materialize(db, "session_items", f"""
        WITH gaps AS (
            SELECT *, ts - lag(ts) OVER (
                PARTITION BY uid,mc,reg ORDER BY ts,iid,kind
            ) AS gap
            FROM session_events
        ), sessions AS (
            SELECT *, sum((gap IS NULL OR gap > {SESSION_GAP})::INTEGER) OVER (
                PARTITION BY uid,mc,reg ORDER BY ts,iid,kind ROWS UNBOUNDED PRECEDING
            )::INTEGER AS session
            FROM gaps
        )
        SELECT uid,mc,reg,session,iid,min(ts) AS ts,max(kind) AS kind,
               min(ts) FILTER (WHERE kind=1) AS view_ts,
               min(ts) FILTER (WHERE kind=3) AS contact_ts
        FROM sessions GROUP BY uid,mc,reg,session,iid
    """)
    db.execute("DROP TABLE session_events")
    lag_fields = ",\n".join(
        f"lag(struct_pack(iid:=iid, ts:=ts, kind:=kind, v:=view_ts, c:=contact_ts), {offset}) OVER w AS p{offset}"
        for offset in range(1, max_window + 1)
    )
    prevs = ",".join(f"p{offset}" for offset in range(1, max_window + 1))
    per_user_columns, edge_columns = [], []
    for window in range(5, max_window + 1, 5):
        part = f" FILTER (WHERE distance<={window})" if window < max_window else ""
        per_user_columns.extend((f"max(weight){part} AS w{window}",
                                 f"max(if(new_is_a,new_to_old,old_to_new)){part} AS ab{window}",
                                 f"max(if(new_is_a,old_to_new,new_to_old)){part} AS ba{window}"))
        edge_columns.extend((f"count(w{window})::INTEGER AS support{window}", f"sum(w{window})::FLOAT AS w{window}",
                             f"sum(ab{window})::FLOAT AS ab{window}", f"sum(ba{window})::FLOAT AS ba{window}"))
    materialize(db, "session_edges", f"""
        WITH ordered AS (
            SELECT uid,iid,ts,kind,view_ts,contact_ts,{lag_fields}
            FROM session_items
            WINDOW w AS (PARTITION BY uid,mc,reg,session ORDER BY ts,iid)
        ), shifted AS (
            SELECT uid,iid,ts,kind,view_ts,contact_ts,
                   unnest([{prevs}]) AS prev, unnest(range(1,{max_window + 1})) AS distance
            FROM ordered
        ), terms AS (
            SELECT uid, least(iid,prev.iid) AS a, greatest(iid,prev.iid) AS b, distance,
                   (1.0 + 0.3 * (kind::INTEGER + prev.kind::INTEGER - 2)) /
                     (1.0 + (ts - prev.ts) / {HOUR}.0) * pow(0.8, ({cutoff} - ts) / {DAY}.0) AS weight,
                   CASE WHEN prev.v < contact_ts AND contact_ts - prev.v <= {6 * HOUR}
                        THEN pow(0.8, ({cutoff} - contact_ts) / {DAY}.0) / (1.0 + (contact_ts - prev.v) / {HOUR}.0)
                   END AS old_to_new,
                   CASE WHEN view_ts < prev.c AND prev.c - view_ts <= {6 * HOUR}
                        THEN pow(0.8, ({cutoff} - prev.c) / {DAY}.0) / (1.0 + (prev.c - view_ts) / {HOUR}.0)
                   END AS new_to_old,
                   iid = least(iid,prev.iid) AS new_is_a
            FROM shifted
            WHERE ts - prev.ts <= {6 * HOUR}
              AND (iid IN (SELECT iid FROM session_seeds) OR prev.iid IN (SELECT iid FROM session_seeds))
        ), per_user AS (
            SELECT a,b,uid,{', '.join(per_user_columns)}
            FROM terms GROUP BY a,b,uid
        )
        SELECT a,b,{', '.join(edge_columns)}
        FROM per_user GROUP BY a,b
    """)
    db.execute("DROP TABLE session_items")


def select_session_neighbors(db, variant):
    n = variant.window
    direct_a = f" + {DIRECTED_WEIGHT} * coalesce(ab{n},0)" if variant.directed else ""
    direct_b = f" + {DIRECTED_WEIGHT} * coalesce(ba{n},0)" if variant.directed else ""
    materialize(db, "neighbors", f"""
        WITH pairs AS (
            SELECT a AS anchor,b AS iid,support{n} AS support,(w{n}{direct_a})::FLOAT AS edge_weight
            FROM session_edges WHERE w{n} IS NOT NULL
            UNION ALL
            SELECT b AS anchor,a AS iid,support{n} AS support,(w{n}{direct_b})::FLOAT AS edge_weight
            FROM session_edges WHERE w{n} IS NOT NULL
        ), scored AS (
            SELECT p.anchor,p.iid,s.mc,s.reg,p.support,p.edge_weight,
                   (p.edge_weight / pow(1 + coalesce(a.views7,0),0.30))::FLOAT AS similarity
            FROM pairs p JOIN supply s USING(iid)
            SEMI JOIN session_seeds k ON p.anchor=k.iid LEFT JOIN activity a ON a.iid=p.iid
        )
        SELECT *, row_number() OVER (
            PARTITION BY anchor,mc,reg ORDER BY similarity DESC,support DESC,iid
        )::INTEGER AS graph_rank FROM scored QUALIFY graph_rank<=100
    """)


def merge_recent_neighbors(db, *, labelled_only=True, bounds=None):
    w1, w2, w3 = RECENT_WEIGHTS
    labelled = "SEMI JOIN (SELECT DISTINCT q FROM labels) USING(q)" if labelled_only else ""
    span = f"WHERE q BETWEEN {int(bounds[0])} AND {int(bounds[1])}" if bounds is not None else ""
    materialize(db, "query_neighbors", f"""
        WITH active_queries AS (SELECT * FROM queries {labelled} {span}),
        extras AS (
            SELECT q.q,q.mc,q.reg,s.iid AS seed,row_number() OVER (PARTITION BY q.q ORDER BY s.seed_rank) AS pos
            FROM active_queries q JOIN recent_seeds s USING(uid,mc,reg) WHERE s.iid<>q.anchor QUALIFY pos<=3
        ), seeds AS (
            SELECT q,mc,reg,anchor AS seed,1.0::DOUBLE AS weight FROM active_queries
            UNION ALL SELECT q,mc,reg,seed,CASE pos WHEN 1 THEN {w1} WHEN 2 THEN {w2} ELSE {w3} END FROM extras
        ), merged AS (
            SELECT s.q,n.iid,max(support)::INTEGER AS support,
                   max(edge_weight*s.weight)::FLOAT AS edge_weight,
                   max(similarity*s.weight)::FLOAT AS similarity,
                   sum(s.weight/(10+n.graph_rank)) AS priority
            FROM seeds s JOIN neighbors n ON (s.seed,s.mc,s.reg)=(n.anchor,n.mc,n.reg)
            JOIN active_queries q USING(q) WHERE n.iid<>q.anchor GROUP BY s.q,n.iid
        )
        SELECT q,iid,support,edge_weight,similarity,row_number() OVER (
            PARTITION BY q ORDER BY round(priority,12) DESC,iid
        )::INTEGER AS graph_rank FROM merged QUALIFY graph_rank<=100
    """, log=bounds is None)
