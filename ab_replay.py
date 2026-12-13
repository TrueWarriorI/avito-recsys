import argparse
import json
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np

from candidate_experiment import EXPERIMENTS
from candidates import build_snapshot, replay_requests
from prepare import DAY
from retrain_ranker import replay_database
from run import IDEAL_DCG, score_replay
from session_graph import build_session_edges, merge_recent_neighbors, select_session_neighbors


CACHE = Path("_work/streamlit/ab_replay.npz")
CUTOFF_DAY = -1
COHORT_USERS = 20_000


def user_scores(counts, retrieved, dict_scores, user_index, total_users):
    present = counts[1:] > 0
    labels = counts[1:][present]
    actual = dict_scores["lambdarank"][1:][present]
    users = user_index[present]
    return np.stack([
        np.bincount(users, weights=actual / IDEAL_DCG[np.minimum(labels, 10)], minlength=total_users),
        np.bincount(users, weights=retrieved[1:][present] / labels, minlength=total_users),
        np.bincount(users, weights=actual > 0, minlength=total_users),
    ])


def cohort(source, output, threads, user_limit):
    tick = perf_counter()
    selected_file = source / "iteration4" / "model-manifest.json"
    selected = json.loads(selected_file.read_text(encoding="utf-8"))["candidate_generator"]
    variant = next(v for v in EXPERIMENTS if v.name == selected)
    previous = lgb.Booster(model_file=str(source / "model.txt"))
    retrained = lgb.Booster(model_file=str(selected_file.with_name("model.txt")))
    cutoff = CUTOFF_DAY * DAY
    with replay_database(output.parent, source, threads) as db:
        replay_requests(db, cutoff, user_limit, by_user=True)
        build_snapshot(db, cutoff, replay=True)
        query_users = np.asarray(db.execute("SELECT uid FROM queries ORDER BY q").fetchall(), dtype=np.int64).ravel()
        users, user_index = np.unique(query_users, return_inverse=True)
        counts, found, scores, _ = score_replay(db, cutoff, previous, threads, labelled_only=True)
        if not len(users) or not np.any(counts):
            raise ValueError("The historical cohort has no eligible targets")
        groups_a = user_scores(counts, found, scores, user_index, len(users))
        build_session_edges(db, cutoff, labelled_only=True, max_window=variant.window)
        select_session_neighbors(db, variant)
        if variant.recent:
            merge_recent_neighbors(db)
        counts_b, found, scores, _ = score_replay(
            db, cutoff, retrained, threads, labelled_only=True, query_graph=variant.recent,
        )
        if not np.array_equal(counts, counts_b):
            raise ValueError("Both policies must use the same historical labels")
        groups_b = user_scores(counts, found, scores, user_index, len(users))

    queries = np.bincount(user_index)
    labelled_queries = np.bincount(user_index, weights=counts[1:] > 0).astype(np.int64)
    temp = output.with_suffix(".tmp.npz")
    np.savez_compressed(temp, uid=users, queries=queries, labelled=labelled_queries,
                        totals=np.stack((groups_a, groups_b)), cutoff_day=CUTOFF_DAY)
    temp.replace(output)
    print(f"Saved {len(users)} users and {queries.sum()} requests after {perf_counter() - tick:.1f} s", flush=True)


def simulate(queries, labelled, totals, share_b, seed):
    size = len(queries)
    if not 0 < share_b < 100 or size < 2:
        raise ValueError("Both variants need buyers")
    rng = np.random.default_rng(seed)
    limit_b = min(size - 1, max(1, round(size * share_b / 100)))
    mask_b = np.zeros(size, dtype=bool)
    mask_b[rng.permutation(size)[:limit_b]] = True
    groups, variances = [], []
    for mask, values in ((~mask_b, totals[0]), (mask_b, totals[1])):
        denom = int(labelled[mask].sum())
        buyers = int(mask.sum())
        groups.append({"buyers": buyers, "queries": int(queries[mask].sum()), "labelled": denom,
                       "metrics": values[:, mask].sum(axis=1) / denom if denom else None})
        if denom and buyers > 1:
            residual = values[0, mask] - groups[-1]["metrics"][0] * labelled[mask]
            variances.append(float(np.dot(residual, residual)) * buyers / (buyers - 1) / denom ** 2)
    ci = None
    if len(variances) == 2:
        diff = groups[1]["metrics"][0] - groups[0]["metrics"][0]
        margin = 1.96 * np.sqrt(sum(variances))
        ci = (diff - margin, diff + margin)
    return groups, ci


def main():
    parser = argparse.ArgumentParser(description="Prepare a user-level historical replay for a local A/B simulation.")
    parser.add_argument("--source", type=Path, default=Path("_work"))
    parser.add_argument("--output", type=Path, default=CACHE)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--users", type=int, default=COHORT_USERS)
    args = parser.parse_args()
    if args.users < 2 or args.threads < 1:
        parser.error("Use at least two users and one thread")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cohort(args.source, args.output, args.threads, args.users)


if __name__ == "__main__":
    main()
