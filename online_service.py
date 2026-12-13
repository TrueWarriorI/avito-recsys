import argparse
import hashlib
import json
import socket
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, local
from time import perf_counter

import lightgbm as lgb
import numpy as np

from candidates import FEATURES
from prepare import HOUR
from session_graph import RECENT_WEIGHTS


SNAPSHOT = Path("_work/serving/snapshot.sqlite3")
MODEL = Path("_work/model.txt")
POLICIES = ("popularity", "lambdarank")
NAN = float("nan")


@dataclass(frozen=True)
class Request:
    request_id: str
    uid: int
    anchor: int
    anchor_ts: int

    @classmethod
    def parse(cls, body):
        request = cls(**body)
        if not isinstance(request.request_id, str) or not request.request_id:
            raise ValueError("request_id must be a nonempty string")
        for field in (request.uid, request.anchor, request.anchor_ts):
            if type(field) is not int:
                raise ValueError("uid, anchor and anchor_ts must be integers")
        return request


class Snapshot:
    def __init__(self, path):
        self.uri = Path(path).resolve().as_uri() + "?mode=ro"
        self.thread = local()
        self.cached_rows = lru_cache(maxsize=32_768)(self._cached_rows)

    def connection(self):
        if not hasattr(self.thread, "db"):
            db = sqlite3.connect(self.uri, uri=True)
            db.execute("PRAGMA query_only = ON")
            db.execute("PRAGMA cache_size = -8000")
            self.thread.db = db
        return self.thread.db

    def _cached_rows(self, sql, *keys):
        return tuple(self.connection().execute(sql, keys))

    def anchor_segment(self, anchor):
        rows = self.cached_rows("SELECT mc,reg,loc FROM stock WHERE iid=?", anchor)
        return rows[0] if rows else None

    def stock(self, ids):
        placeholders = ','.join('?' for _ in ids)
        return {
            row[0]: row[1:] for row in self.connection().execute(f"""
                SELECT iid,loc,views7,views1,favs7,contacts7,last_ts
                FROM stock WHERE iid IN ({placeholders})
            """, ids)
        }

    def fallback(self, mc, reg):
        return self.connection().execute("""
            SELECT iid FROM stock WHERE mc=? AND reg=?
            ORDER BY popularity DESC,last_ts DESC,iid
        """, (mc, reg))


class LiveState:
    def __init__(self):
        self.lock = Lock()
        self.inactive = frozenset()
        self.contacts = {}
        self.revision = 0

    def read(self, uid):
        with self.lock:
            return self.inactive, self.contacts.get(uid, frozenset()), self.revision

    def set_active(self, item, active):
        with self.lock:
            if (item in self.inactive) == active:
                self.inactive = self.inactive - {item} if active else self.inactive | {item}
                self.revision += 1
            return self.revision

    def add_contact(self, uid, item):
        with self.lock:
            current = self.contacts.get(uid, frozenset())
            if item not in current:
                self.contacts[uid] = current | {item}
                self.revision += 1
            return self.revision


def fusion_score(regional, local_rank, personal, graph):
    return np.float32((0.65 / (12 + regional) if regional else 0)
                      + (0.95 / (12 + local_rank) if local_rank else 0)
                      + (3.5 / (8 + personal) if personal else 0)
                      + (1.5 / (12 + graph) if graph else 0))


class Serving:
    def __init__(self, snapshot, model, policy, model_manifest=None):
        if policy not in POLICIES:
            raise ValueError("Unknown serving policy")
        self.index = Snapshot(snapshot)
        cfg = dict(self.index.connection().execute("SELECT name,value FROM metadata"))
        self.cutoff = int(cfg["cutoff_us"])
        self.policy = policy
        self.recent_graph = cfg.get("recent_graph", "0") == "1"
        self.model = model
        self.model_version = cfg["model_sha256"] if policy == "lambdarank" else "regional-popularity-v1"
        if model_manifest is not None:
            manifest = json.loads(Path(model_manifest).read_text(encoding="utf-8"))
            if (policy != "lambdarank" or manifest["schema_version"] != 1 or manifest["features"] != list(FEATURES)
                    or manifest["candidate_generator"] != cfg.get("graph_variant", "baseline")):
                raise ValueError("The model manifest is incompatible with the serving index")
            self.model_version = manifest["model_sha256"]
        if policy == "lambdarank" and hashlib.sha256(Path(model).read_bytes()).hexdigest() != self.model_version:
            raise ValueError("The model version differs from the exported serving index")
        self.state = LiveState()

    def _graph(self, anchor, mc, reg, personal):
        sql = "SELECT iid,rank,support,weight,similarity FROM graph WHERE anchor=? AND mc=? AND reg=? ORDER BY rank"
        index = self.index.cached_rows
        if not self.recent_graph:
            return {item: tuple(data) for item, *data in index(sql, anchor, mc, reg)}
        recent = sorted((item for item in personal if item != anchor),
                        key=lambda item: (-personal[item][1], -personal[item][4], item))[:3]
        merged = {}
        seeds = [(anchor, 1.0), *zip(recent, RECENT_WEIGHTS)]
        for seed, factor in seeds:
            for item, rank, support, weight, similarity in index(sql, seed, mc, reg):
                if item == anchor:
                    continue
                base, count, best_weight, best_similarity = merged.get(item, (0.0, 0, 0.0, 0.0))
                merged[item] = (base + factor / (10 + rank), max(count, support),
                                max(best_weight, factor * weight), max(best_similarity, factor * similarity))
        ranked = sorted(merged, key=lambda item: (-round(merged[item][0], 12), item))[:100]
        return {item: (rank, *merged[item][1:]) for rank, item in enumerate(ranked, 1)}

    def _rank(self, request, mc, reg, loc, regional, excluded):
        rows = self.index.cached_rows
        local_ranks = dict(rows("SELECT iid,rank FROM local WHERE mc=? AND reg=? AND loc=?", mc, reg, loc))
        personal = {item: tuple(data) for item, *data in rows("""
            SELECT iid,rank,last_ts,views,views1,favs FROM personal WHERE uid=? AND mc=? AND reg=?
        """, request.uid, mc, reg)}
        graph = self._graph(request.anchor, mc, reg, personal)
        candidates = set(regional) | local_ranks.keys() | personal.keys() | graph.keys()
        candidates.difference_update(excluded)
        scored = []
        for item in candidates:
            reg_rank, loc_rank = regional.get(item), local_ranks.get(item)
            user = personal.get(item, (None, NAN, NAN, NAN, NAN))
            edge = graph.get(item, (None, NAN, NAN, NAN))
            fused = fusion_score(reg_rank, loc_rank, user[0], edge[0])
            scored.append((fused, item, reg_rank, loc_rank, user, edge))
        scored.sort(key=lambda row: (-row[0], row[1]))
        scored = scored[:100]
        items = [row[1] for row in scored]
        if not items:
            return [], 0

        stock = self.index.stock(items)
        matrix = np.empty((len(items), len(FEATURES)), dtype=np.float32)
        for pos, (fused, item, reg_rank, loc_rank, user, edge) in enumerate(scored):
            item_loc, views7, views1, favs7, contacts7, last_ts = stock[item]
            user_rank, user_ts, user_views, user_views1, user_favs = user
            graph_rank, support, weight, similarity = edge
            features = {
                "regional_rank": reg_rank, "local_rank": loc_rank, "personal_rank": user_rank,
                "graph_rank": graph_rank, "support": support, "edge_weight": weight,
                "similarity": similarity, "fusion": fused,
                "same_location": int(item_loc == loc) if item_loc is not None and loc is not None else NAN,
                "views7": views7, "views1": views1, "favs7": favs7, "contacts7": contacts7,
                "item_age_hours": (self.cutoff - last_ts) / HOUR if last_ts is not None else NAN,
                "user_views": user_views, "user_views1": user_views1, "user_favs": user_favs,
                "personal_age_hours": (self.cutoff - user_ts) / HOUR,
                "personal_after_anchor": int(user_ts > request.anchor_ts) if user_rank else NAN,
                "anchor_age_hours": (self.cutoff - request.anchor_ts) / HOUR,
            }
            matrix[pos] = [features[name] for name in FEATURES]
        thread = self.index.thread
        if not hasattr(thread, "model"):
            thread.model = lgb.Booster(model_file=str(self.model))
        predictions = thread.model.predict(matrix, num_threads=1)
        order = np.argsort(-predictions, kind="stable")[:10]
        return [items[pos] for pos in order], len(items)

    def recommend(self, request):
        start = perf_counter()
        if request.anchor_ts > self.cutoff:
            raise ValueError("anchor_ts is later than the simulated cutoff")
        inactive, contacts, revision = self.state.read(request.uid)
        segment = self.index.anchor_segment(request.anchor)
        fallback, items, count = None, [], 0
        if segment is not None:
            mc, reg, loc = segment
            history = self.index.cached_rows("SELECT iid FROM blocked WHERE uid=?", request.uid)
            excluded = inactive | contacts | {request.anchor} | {item for item, in history}
            regional = dict(self.index.cached_rows(
                "SELECT iid,rank FROM regional WHERE mc=? AND reg=? ORDER BY rank", mc, reg))
            if self.policy == "popularity":
                pool = [item for item in regional if item not in excluded]
                items, count = pool[:10], len(pool)
            else:
                items, count = self._rank(request, mc, reg, loc, regional, excluded)
            if len(items) < 10:
                fallback = "short_candidates"
                selected = excluded | set(items)
                cursor = self.index.fallback(mc, reg)
                try:
                    for item, in cursor:
                        if item not in selected:
                            items.append(item)
                            if len(items) == 10:
                                break
                finally:
                    cursor.close()
        else:
            fallback = "missing_anchor_metadata"
        return {"request_id": request.request_id, "policy": self.policy, "model_version": self.model_version,
                "snapshot_cutoff_us": self.cutoff, "state_revision": revision, "item_ids": items,
                "candidate_count": count, "fallback_reason": fallback,
                "server_ms": (perf_counter() - start) * 1000}

    def update_status(self, item, active):
        if type(item) is not int or type(active) is not bool:
            raise ValueError("iid and active must be an integer and a boolean")
        if self.index.anchor_segment(item) is None:
            raise ValueError("iid is absent from the serving snapshot")
        return self.state.set_active(item, active)

    def record_contact(self, uid, item):
        if type(uid) is not int or type(item) is not int:
            raise ValueError("uid and iid must be integers")
        return self.state.add_contact(uid, item)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.request.settimeout(15)
        super().setup()

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 4096:
                self.close_connection = True
                raise ValueError("Invalid request body size")
            body = json.loads(self.rfile.read(size))
            service = self.server.service
            match self.path:
                case "/recommend":
                    result = service.recommend(Request.parse(body))
                case "/catalog-status":
                    result = {"state_revision": service.update_status(body["iid"], body["active"])}
                case "/first-contact":
                    result = {"state_revision": service.record_contact(body["uid"], body["iid"])}
                case _:
                    self.reply(404, {"error": "Unknown endpoint"})
                    return
        except (ValueError, KeyError, TypeError, OverflowError) as exc:
            self.reply(400, {"error": str(exc)})
            return
        self.reply(200, result)

    def reply(self, status, value):
        data = json.dumps(value, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        # Load runs measure the serving path with transport access logging disabled.
        pass


def main():
    parser = argparse.ArgumentParser(description="Serve the local inference simulation on loopback.")
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--model-manifest", type=Path)
    parser.add_argument("--policy", choices=POLICIES, default="lambdarank")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.service = Serving(args.snapshot, args.model, args.policy, args.model_manifest)
        print(json.dumps({"port": server.server_port, "policy": args.policy}), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
