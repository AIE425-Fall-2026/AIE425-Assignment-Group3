# Author: Mazen Karim Alaaeldin Abdelrahmen | ID: 222200065 | AIE425 Assignment 1 (Track C)
"""Naive pure-Python reference for similarities and predictions; must match to 1e-9."""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.cf_engine import CFEngine, load_split
from utils.config import METHODS, MIN_CO, SEED, VERIFY_DIR, save_json

TOL = 1e-9


def naive_similarity(a, b, method):
    """a, b: {item: rating} dictionaries. Returns (similarity or nan, n_common)."""
    common = [i for i in a if i in b]
    n = len(common)
    if n < MIN_CO:
        return float("nan"), n
    if method == "raw_cosine":
        mean_a = mean_b = 0.0
    elif method == "mean_cosine":
        mean_a, mean_b = sum(a.values()) / len(a), sum(b.values()) / len(b)
    else:
        mean_a, mean_b = sum(a[i] for i in common) / n, sum(b[i] for i in common) / n
    num = du = dv = 0.0
    for i in common:
        x, y = a[i] - mean_a, b[i] - mean_b
        num += x * y
        du += x * x
        dv += y * y
    if du <= 1e-12 or dv <= 1e-12:
        return float("nan"), n
    return num / (math.sqrt(du) * math.sqrt(dv)), n


def naive_predict(ratings, user, item, method, k, beta):
    candidates = []
    for v, row in ratings.items():
        if v == user or item not in row:
            continue
        sim, n = naive_similarity(ratings[user], row, method)
        if math.isnan(sim):
            continue
        if beta is not None:
            sim = sim * min(n, beta) / beta
        if round(sim, 10) > 0:
            candidates.append((-round(sim, 10), -n, v, sim))
    top = sorted(candidates)[:k]
    if not top:
        return float("nan")
    weight = sum(abs(c[3]) for c in top)
    if method == "raw_cosine":
        pred = sum(c[3] * ratings[c[2]][item] for c in top) / weight
    else:
        mean = {v: sum(ratings[v].values()) / len(ratings[v]) for v in [user] + [c[2] for c in top]}
        if method == "pearson":             # Lecture 6: neighbour centred on its co-rated mean
            for c in top:
                common = [i for i in ratings[c[2]] if i in ratings[user]]
                mean[c[2]] = sum(ratings[c[2]][i] for i in common) / len(common)
        pred = mean[user] + sum(c[3] * (ratings[c[2]][item] - mean[c[2]]) for c in top) / weight
    return min(5.0, max(1.0, pred))


def same(x, y):
    return (math.isnan(x) and math.isnan(y)) or abs(x - y) <= TOL


def main():
    train = load_split("train")
    targets = load_split("target_users")["user_id"].to_numpy()
    pairs = load_split("target_test_pairs")
    ratings = {}
    for u, i, r in zip(train["user_id"], train["item_id"], train["rating"]):
        ratings.setdefault(int(u) - 1, {})[int(i) - 1] = float(r)
    engine = CFEngine(train)
    rng = np.random.default_rng(SEED)
    users = targets[:5] - 1
    checked = {"similarities": 0, "nan_cases": 0, "predictions": 0}
    max_diff = 0.0
    for method in METHODS:
        sim, n = engine.similarities(users, method)
        for row, u in enumerate(users):
            # random partners plus small-overlap partners (the hard cases)
            small = np.flatnonzero((n[row] >= 1) & (n[row] <= 3))
            others = np.concatenate([rng.choice(engine.n_users, 60, replace=False),
                                     rng.choice(small, min(40, len(small)), replace=False)])
            for v in others:
                if v == u:
                    continue
                ref, ref_n = naive_similarity(ratings[u], ratings[v], method)
                assert ref_n == n[row, v], (method, u, v, "n")
                assert same(ref, sim[row, v]), (method, u, v, ref, sim[row, v])
                checked["similarities"] += 1
                if math.isnan(ref):
                    checked["nan_cases"] += 1
                else:
                    max_diff = max(max_diff, abs(ref - sim[row, v]))
        for _, pair in pairs.iloc[[0, 57, 123, 211, 299]].iterrows():
            u, i = int(pair["user_id"]) - 1, int(pair["item_id"]) - 1
            s, nn = engine.similarities([u], method)
            for beta in (None, 20):
                fast = engine.predict_one(u, i, s[0], nn[0], method, 10, beta)[0]
                slow = naive_predict(ratings, u, i, method, 10, beta)
                assert same(slow, fast), (method, u, i, beta, slow, fast)
                checked["predictions"] += 1
    result = {**checked, "max_abs_similarity_difference": max_diff, "tolerance": TOL, "passed": True}
    save_json(result, VERIFY_DIR / "similarity_check.json")
    print("PASSED", result)


if __name__ == "__main__":
    main()
