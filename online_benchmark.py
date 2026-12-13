import argparse
import csv
import json
import os
import platform
import sqlite3
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from http.client import HTTPConnection, HTTPException
from itertools import islice
from pathlib import Path
from threading import local
from time import perf_counter, sleep

import numpy as np

from online_service import MODEL, POLICIES, SNAPSHOT, Request


@contextmanager
def server(args, policy):
    command = [
        sys.executable, str(Path(__file__).with_name("online_service.py")), "--port", "0",
        "--policy", policy, "--snapshot", str(args.snapshot), "--model", str(args.model),
    ]
    if manifest := getattr(args, "model_manifest", None):
        command.extend(("--model-manifest", str(manifest)))
    process = subprocess.Popen(command, stdout=subprocess.PIPE, text=True, encoding="utf-8")
    try:
        line = process.stdout.readline()
        if not line:
            raise RuntimeError(f"The {policy} serving process stopped before startup")
        yield json.loads(line)["port"]
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        process.stdout.close()


class Clients:
    def __init__(self, port, timeout):
        self.port = port
        self.timeout = timeout
        self.thread = local()

    def post(self, path, body):
        if not hasattr(self.thread, "connection"):
            self.thread.connection = HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        connection = self.thread.connection
        try:
            connection.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            response = connection.getresponse()
            return response.status, json.loads(response.read())
        except (OSError, HTTPException, ValueError):
            connection.close()
            raise

    def success(self, path, body):
        status, response = self.post(path, body)
        if status != 200:
            raise RuntimeError(f"{path} returned {status}: {response}")
        return response

    def timed_recommend(self, request, due):
        started = perf_counter()
        due = started if due is None else due
        if started - due >= self.timeout:
            return {"error": "queue_timeout"}
        try:
            code, result = self.post("/recommend", asdict(request))
        except TimeoutError:
            return {"error": "socket_timeout"}
        except (OSError, HTTPException, ValueError):
            return {"error": "transport_error"}
        elapsed = (perf_counter() - due) * 1000
        if code != 200:
            return {"error": f"http_{code}"}
        items = result["item_ids"]
        if len(items) > 10 or len(items) != len(set(items)) or request.anchor in items:
            return {"error": "invalid_response"}
        return {"elapsed_ms": elapsed, "server_ms": result["server_ms"],
                "short": len(items) < 10, "fallback": result["fallback_reason"]}


def percentiles(values):
    if not values:
        return None
    return {f"p{q}": round(float(result), 3) for q, result in zip((50, 95, 99), np.percentile(values, (50, 95, 99)))}


def load_run(clients, trace, pool, rate, warmed):
    if warmed:
        warm_results = list(pool.map(clients.timed_recommend, trace, (None for _ in trace)))
        if failed := [entry["error"] for entry in warm_results if "error" in entry]:
            raise RuntimeError(f"Warm-up errors: {Counter(failed)}")
    scheduled_start = perf_counter() + 0.02
    pending = []
    for i, request in enumerate(trace):
        due = scheduled_start + i / rate
        if delay := max(0, due - perf_counter()):
            sleep(delay)
        pending.append(pool.submit(clients.timed_recommend, request, due))
    results = [job.result() for job in pending]
    wall = perf_counter() - scheduled_start
    successes = [r for r in results if "error" not in r]
    errors = Counter(r["error"] for r in results if "error" in r)
    return {
        "cache": "warm" if warmed else "cold_start", "target_rps": rate, "requests": len(trace),
        "successes": len(successes), "errors": dict(errors), "successful_rps": round(len(successes) / wall, 2),
        "end_to_end_ms": percentiles([r["elapsed_ms"] for r in successes]),
        "server_ms": percentiles([r["server_ms"] for r in successes]),
        "first_50_end_to_end_ms": percentiles([r["elapsed_ms"] for r in results[:50] if "error" not in r]),
        "short": sum(r["short"] for r in successes),
        "fallbacks": dict(Counter(r["fallback"] for r in successes if r["fallback"])),
    }


def update_checks(client, trace, index):
    recommend = lambda request: client.success("/recommend", asdict(request))
    previous = []
    pair = None
    for request in trace:
        response = recommend(request)
        items = set(response["item_ids"])
        for earlier, old, old_items in previous:
            shared = old_items & items
            if earlier.uid != request.uid and len(shared) >= 2:
                pair = earlier, request, old, response, sorted(shared)[:2]
                break
        if pair is not None:
            break
        previous.append((request, response, items))
    if pair is None:
        raise RuntimeError("The replay sample needs two users with overlapping items for the update scenario")
    first, second, baseline, _, (contact, disabled) = pair
    contact_event = {"uid": first.uid, "iid": contact}
    revision = client.success("/first-contact", contact_event)["state_revision"]
    assert revision == client.success("/first-contact", contact_event)["state_revision"]
    contact_response = recommend(first)
    assert contact not in contact_response["item_ids"]
    assert contact_response["state_revision"] == revision
    assert contact in recommend(second)["item_ids"]

    removed = {"iid": disabled, "active": False}
    revision = client.success("/catalog-status", removed)["state_revision"]
    assert revision == client.success("/catalog-status", removed)["state_revision"]
    for request in (first, second):
        result = recommend(request)
        assert disabled not in result["item_ids"] and result["state_revision"] == revision
    client.success("/catalog-status", {**removed, "active": True})
    assert recommend(first)["item_ids"] == contact_response["item_ids"]
    assert disabled in recommend(second)["item_ids"]
    assert contact in baseline["item_ids"]

    mc, reg, loc = index.execute("SELECT mc,reg,loc FROM stock WHERE iid=?", (first.anchor,)).fetchone()
    pool = {item for item, in index.execute("""
        SELECT iid FROM regional WHERE mc=? AND reg=?
        UNION SELECT iid FROM local WHERE mc=? AND reg=? AND loc=?
        UNION SELECT iid FROM personal WHERE uid=? AND mc=? AND reg=?
        UNION SELECT iid FROM graph WHERE anchor=? AND mc=? AND reg=?
    """, (mc, reg, mc, reg, loc, first.uid, mc, reg, first.anchor, mc, reg)) if item != first.anchor}
    recent_enabled = index.execute("SELECT value FROM metadata WHERE name='recent_graph'").fetchone()
    if recent_enabled == ("1",):
        pool.update(item for item, in index.execute("""
            WITH seeds AS (
                SELECT iid FROM personal WHERE uid=? AND mc=? AND reg=? AND iid<>?
                ORDER BY last_ts DESC,favs DESC,iid LIMIT 3
            )
            SELECT g.iid FROM graph g JOIN seeds s ON g.anchor=s.iid
            WHERE g.mc=? AND g.reg=? AND g.iid<>?
        """, (first.uid, mc, reg, first.anchor, mc, reg, first.anchor)))
    for item in sorted(pool):
        client.success("/catalog-status", {"iid": item, "active": False})
    fallback = recommend(first)
    history = {item for item, in index.execute("SELECT iid FROM blocked WHERE uid=?", (first.uid,))}
    excluded = pool | history | {contact, first.anchor}
    fallback_rows = index.execute("""
        SELECT iid FROM stock WHERE mc=? AND reg=? ORDER BY popularity DESC,last_ts DESC,iid
    """, (mc, reg))
    expected = list(islice((item for item, in fallback_rows if item not in excluded), 10))
    fallback_rows.close()
    assert len(expected) == 10 and fallback["item_ids"] == expected
    assert fallback["fallback_reason"] == "short_candidates"
    return {"user_specific_contact": "passed", "global_catalog_removal": "passed",
            "catalog_reactivation": "passed", "idempotent_updates": "passed", "fallback_refill": "passed",
            "disabled_candidates_in_refill_scenario": len(pool)}


def check_parity(client, trace, answer):
    expected = {}
    ids = {r.request_id for r in trace}
    with answer.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if row["request_id"] in ids:
                expected[row["request_id"]] = list(map(int, row["item_ids"].split()))
    if expected.keys() != ids:
        raise ValueError(f"Missing requests in {answer}")
    mismatches = [r.request_id for r in trace if client.success("/recommend", asdict(r))["item_ids"] != expected[r.request_id]]
    if mismatches:
        raise AssertionError(f"Serving disagrees with {answer} for {len(mismatches)} requests, first: {mismatches[:3]}")
    return {"checked": len(trace), "exact_matches": len(trace), "reference": answer.name}


def save(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description="Benchmark two serving policies with identical open-loop HTTP traffic.")
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--answer", type=Path, default=Path("answer_extra.csv"))
    parser.add_argument("--output", type=Path, default=Path("online_metrics.json"))
    parser.add_argument("--rates", type=int, nargs="+", default=(50, 150))
    parser.add_argument("--requests", type=int, default=1200)
    parser.add_argument("--clients", type=int, default=8)
    args = parser.parse_args()
    if min(*args.rates, args.requests, args.clients) <= 0:
        parser.error("Rates, requests and clients must be positive.")
    index = sqlite3.connect(args.snapshot.resolve().as_uri() + "?mode=ro", uri=True)
    all_requests = [Request(*row) for row in index.execute("SELECT * FROM trace ORDER BY anchor_ts,request_id")]
    if args.requests > len(all_requests):
        parser.error("The serving snapshot has fewer requests than requested for the test.")
    trace = [all_requests[i] for i in np.linspace(0, len(all_requests) - 1, args.requests, dtype=int)]
    report = {"host": {"os": platform.system(), "cpu": platform.processor(), "logical_cpus": os.cpu_count()},
              "trace_snapshot": dict(index.execute("SELECT name,value FROM metadata")),
              "snapshot_bytes": args.snapshot.stat().st_size,
              "trace_requests": len(all_requests), "sample_requests_per_run": len(trace),
              "clients": args.clients, "socket_timeout_seconds": 2, "runs": [], "checks": {}}
    try:
        for rate in args.rates:
            for warm in (False, True):
                for policy in POLICIES:
                    with server(args, policy) as port, ThreadPoolExecutor(args.clients) as pool:
                        measurements = load_run(Clients(port, 2), trace, pool, rate, warm)
                    result = {"policy": policy, **measurements}
                    report["runs"].append(result)
                    save(args.output, report)
                    print(json.dumps(result), flush=True)
        probes = [all_requests[i] for i in np.linspace(0, len(all_requests)-1, min(320, len(all_requests)), dtype=int)]
        for policy in POLICIES:
            with server(args, policy) as port:
                client = Clients(port, 5)
                if policy == "lambdarank":
                    report["checks"]["offline_serving_parity"] = check_parity(client, probes, args.answer)
                report["checks"][policy] = update_checks(client, probes, index)
            save(args.output, report)
        print(json.dumps(report["checks"], indent=2), flush=True)
    finally:
        index.close()


if __name__ == "__main__":
    main()
