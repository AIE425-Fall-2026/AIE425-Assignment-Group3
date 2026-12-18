# Author: Mazen Karim Alaaeldin Abdelrahmen | ID: 222200065 | AIE425 Assignment 1 (Track C)
"""User-based collaborative filtering, implemented from scratch in plain Python.

Every formula (similarities, discounting, neighbour selection, prediction) is written with
ordinary loops and the `math` module. A user's ratings are stored as a dictionary
{item: rating}, so a missing rating is simply absent: it is never treated as 0.
Undefined values (fewer than MIN_CO co-rated items, zero variance) are NaN, never 0.
numpy is used only to STORE finished similarity rows for the analysis scripts.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.config import DATA_DIR, MIN_CO, ZERO_TOL, load_json

NAN = float("nan")
SIM_DECIMALS = 10          # similarities are compared after rounding to 10 decimals


def load_split(name):
    return pd.read_csv(DATA_DIR / f"{name}.csv")


# ---------------------------------------------------------------- similarity formulas
def common_items(ratings_u, ratings_v):
    """Items rated by both users (loop over the smaller dictionary)."""
    if len(ratings_u) > len(ratings_v):
        ratings_u, ratings_v = ratings_v, ratings_u
    return [item for item in ratings_u if item in ratings_v]


def cosine_of(x, y):
    """sum(x*y) / (sqrt(sum(x^2)) * sqrt(sum(y^2))); NaN if a vector has zero length."""
    dot = sum_x2 = sum_y2 = 0.0
    for a, b in zip(x, y):
        dot += a * b
        sum_x2 += a * a
        sum_y2 += b * b
    if sum_x2 <= ZERO_TOL or sum_y2 <= ZERO_TOL:
        return NAN
    return max(-1.0, min(1.0, dot / (math.sqrt(sum_x2) * math.sqrt(sum_y2))))


def raw_cosine(ratings_u, ratings_v):
    """Cosine of the raw ratings over the co-rated items. Returns (similarity, n_common)."""
    items = common_items(ratings_u, ratings_v)
    if len(items) < MIN_CO:
        return NAN, len(items)
    x = [ratings_u[i] for i in items]
    y = [ratings_v[i] for i in items]
    return cosine_of(x, y), len(items)


def mean_centered_cosine(ratings_u, ratings_v, mean_u, mean_v):
    """Cosine of (r - user mean), the mean taken over the user's COMPLETE training history."""
    items = common_items(ratings_u, ratings_v)
    if len(items) < MIN_CO:
        return NAN, len(items)
    x = [ratings_u[i] - mean_u for i in items]
    y = [ratings_v[i] - mean_v for i in items]
    return cosine_of(x, y), len(items)


def pearson(ratings_u, ratings_v):
    """Pearson correlation: centered by each user's mean over the CO-RATED items only."""
    items = common_items(ratings_u, ratings_v)
    n = len(items)
    if n < MIN_CO:
        return NAN, n
    mean_u = sum(ratings_u[i] for i in items) / n
    mean_v = sum(ratings_v[i] for i in items) / n
    x = [ratings_u[i] - mean_u for i in items]
    y = [ratings_v[i] - mean_v for i in items]
    return cosine_of(x, y), n


def similarity(ratings_u, ratings_v, mean_u, mean_v, method):
    if method == "raw_cosine":
        return raw_cosine(ratings_u, ratings_v)
    if method == "mean_cosine":
        return mean_centered_cosine(ratings_u, ratings_v, mean_u, mean_v)
    if method == "pearson":
        return pearson(ratings_u, ratings_v)
    raise ValueError(f"unknown method {method}")


def discount(sim, n_common, beta):
    """Significance weighting DS = sim * min(n, beta) / beta. NaN stays NaN; sign is kept."""
    if beta is None:
        return sim
    return sim * min(n_common, beta) / beta


# ---------------------------------------------------------------- neighbours and prediction
def rank_key(candidate):
    """Sort key: larger similarity, then larger overlap, then lower user id."""
    user, sim, n_common = candidate[0], candidate[1], candidate[2]
    return (-round(sim, SIM_DECIMALS), -n_common, user)


def select_top_k(candidates, k):
    """candidates: (user, similarity, n_common, ...). Keep defined, positive ones; top k."""
    eligible = [c for c in candidates if not math.isnan(c[1]) and round(c[1], SIM_DECIMALS) > 0]
    eligible.sort(key=rank_key)
    return eligible[:k]


def co_rated_mean(ratings_v, ratings_u):
    """Mean of v's ratings over the items v has in common with u (Pearson's centre for v)."""
    items = common_items(ratings_u, ratings_v)
    return sum(ratings_v[i] for i in items) / len(items) if items else NAN


def predict_rating(neighbours, method, mean_u):
    """neighbours: (user v, weight s, n_common, rating r_vi, centre_v). Rating in [1, 5] or NaN.

    raw cosine:        r_hat = sum(s * r_vi) / sum(s)
    mean-centered/Pearson: r_hat = mean_u + sum(s * (r_vi - centre_v)) / sum(|s|)
    centre_v (Lecture 6): mean-centered cosine uses v's full mean; Pearson uses v's mean over
    the items co-rated with u. mean_u is the target user's full training mean in both.
    """
    if not neighbours:
        return NAN                      # no neighbour: no prediction (counts against coverage)
    numerator = denominator = 0.0
    for v, s, _, r_vi, centre_v in neighbours:
        if method == "raw_cosine":
            numerator += s * r_vi
            denominator += s
        else:
            numerator += s * (r_vi - centre_v)
            denominator += abs(s)
    prediction = numerator / denominator if method == "raw_cosine" else mean_u + numerator / denominator
    return max(1.0, min(5.0, prediction))


# ---------------------------------------------------------------- data structures
class View:
    """A fixed list of candidate users (all users, or the members of one cluster)."""

    def __init__(self, engine, users):
        self.users = np.array(sorted(int(u) for u in users), dtype=np.int64)
        self.column = np.full(engine.n_users, -1, dtype=np.int64)
        for position, u in enumerate(self.users):
            self.column[u] = position
        self.user_list = self.users.tolist()


class CFEngine:
    """Ratings as dictionaries: users[u] = {item: rating}, items[i] = {user: rating} (0-based)."""

    def __init__(self, train):
        profile = load_json(DATA_DIR / "dataset_profile.json")
        self.n_users = profile["max_user_id"]
        self.n_items = profile["max_item_id"]
        self.user_ratings = [dict() for _ in range(self.n_users)]
        self.item_ratings = [dict() for _ in range(self.n_items)]
        for user_id, item_id, rating in zip(train["user_id"], train["item_id"], train["rating"]):
            u, i, r = int(user_id) - 1, int(item_id) - 1, float(rating)
            self.user_ratings[u][i] = r
            self.item_ratings[i][u] = r
        mean_list = []
        for ratings in self.user_ratings:
            mean_list.append(sum(ratings.values()) / len(ratings) if ratings else NAN)
        self.mean_list = mean_list                  # plain Python list used by the formulas
        self.means = np.array(mean_list)            # same values, for the analysis scripts
        self.all_users = View(self, range(self.n_users))

    def view(self, users):
        return View(self, users)

    def item_raters(self, item):
        """(users, ratings) of everyone who rated `item` in training."""
        raters = self.item_ratings[item]
        return np.array(list(raters.keys()), dtype=np.int64), np.array(list(raters.values()))

    def similarity_row(self, u, method, view=None):
        """Similarity and overlap between user u and every candidate of the view (self = NaN)."""
        view = view or self.all_users
        ratings_u, mean_u = self.user_ratings[u], self.mean_list[u]
        sims, overlaps = [], []
        for v in view.user_list:
            if v == u:
                sims.append(NAN)
                overlaps.append(len(ratings_u))
                continue
            s, n = similarity(ratings_u, self.user_ratings[v], mean_u, self.mean_list[v], method)
            sims.append(s)
            overlaps.append(n)
        return sims, overlaps

    def similarities(self, users, method, view=None):
        """Rows of similarity_row for several users, stored as arrays (users x candidates)."""
        rows = [self.similarity_row(int(u), method, view) for u in users]
        sim = np.array([r[0] for r in rows], dtype=float)
        n = np.array([r[1] for r in rows], dtype=np.int32)
        return sim, n

    def top_neighbors(self, sim_row, n_row, k, beta=None, view=None):
        """User-level top-k positive neighbours, independent of any item."""
        view = view or self.all_users
        candidates = []
        for position, v in enumerate(view.user_list):
            s = float(sim_row[position])
            if math.isnan(s):
                continue
            n_common = int(n_row[position])
            candidates.append((v, discount(s, n_common, beta), n_common))
        top = select_top_k(candidates, k)
        return (np.array([c[0] for c in top], dtype=np.int64),
                np.array([c[1] for c in top], dtype=float),
                np.array([c[2] for c in top], dtype=np.int64))

    def predict_one(self, user, item, sim_row, n_row, method, k, beta=None, view=None):
        """Return (prediction or NaN, neighbour ids, weights used, overlaps)."""
        view = view or self.all_users
        candidates = []
        for v, r_vi in self.item_ratings[item].items():      # only users who rated the item
            position = view.column[v]
            if position < 0:
                continue                                      # not an allowed candidate
            s = float(sim_row[position])
            if math.isnan(s):
                continue                                      # undefined: excluded explicitly
            n_common = int(n_row[position])
            candidates.append((v, discount(s, n_common, beta), n_common, r_vi))
        neighbours = []
        for v, s, n_common, r_vi in select_top_k(candidates, k):
            if method == "pearson":
                centre_v = co_rated_mean(self.user_ratings[v], self.user_ratings[user])
            else:
                centre_v = self.mean_list[v]
            neighbours.append((v, s, n_common, r_vi, centre_v))
        prediction = predict_rating(neighbours, method, self.mean_list[user])
        return (prediction,
                np.array([c[0] for c in neighbours], dtype=np.int64),
                np.array([c[1] for c in neighbours], dtype=float),
                np.array([c[2] for c in neighbours], dtype=np.int64))


class SimCache:
    """Similarities of a fixed batch of users, computed once and reused across beta and k."""

    def __init__(self, engine, user_ids, method):
        self.engine, self.method = engine, method
        users = sorted({int(u) - 1 for u in user_ids})
        self.row = {u: position for position, u in enumerate(users)}
        self.sim, self.n = engine.similarities(users, method)

    def get(self, user_index):
        position = self.row[int(user_index)]
        return self.sim[position], self.n[position]

    def predict(self, pairs, k, beta=None):
        preds, used = [], []
        for user_id, item_id in zip(pairs["user_id"], pairs["item_id"]):
            u, i = int(user_id) - 1, int(item_id) - 1
            sim_row, n_row = self.get(u)
            pred, ids, _, _ = self.engine.predict_one(u, i, sim_row, n_row, self.method, k, beta)
            preds.append(pred)
            used.append(len(ids))
        out = pairs[["user_id", "item_id", "rating"]].copy()
        out["pred"] = preds
        out["n_used"] = used
        return out
