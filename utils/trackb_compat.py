# Author: Ali Abdelhameed Abdo | ID: 223105892 | AIE425 Assignment 1 (integration layer added by Track A)
"""Adapter that lets Track B's scripts run on Track C's final `cf_engine.py` (which is left unchanged).

Track B was written against an earlier, matrix-based engine. This module provides what its two scripts use:
    CFEngine   : Track C's engine plus sparse matrices R, R2, M (users x items) and the rating counts `count`
    discount   : the significance weighting of Track C's `discount`, for numpy arrays
    rank_candidates : positions of the m best positive discounted similarities, ranked exactly like
                      Track C's `select_top_k` (similarity, then overlap, then user id)
"""
import math
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils import cf_engine as base
from utils.cf_engine import SIM_DECIMALS


class CFEngine(base.CFEngine):
    def __init__(self, train):
        super().__init__(train)
        rows, cols, vals = [], [], []
        for u, ratings in enumerate(self.user_ratings):
            for item, rating in ratings.items():
                rows.append(u)
                cols.append(item)
                vals.append(rating)
        shape = (self.n_users, self.n_items)
        self.R = sp.csr_matrix((vals, (rows, cols)), shape=shape, dtype=float)
        self.R.sort_indices()
        self.R2 = self.R.multiply(self.R).tocsr()
        self.M = (self.R > 0).astype(float).tocsr()
        self.count = np.array([len(r) for r in self.user_ratings], dtype=np.int64)


def discount(sim, n_common, beta):
    """DS = sim * min(n, beta) / beta for arrays (NaN stays NaN); beta None = no discount."""
    sim = np.asarray(sim, dtype=float)
    if beta is None:
        return sim
    return sim * np.minimum(np.asarray(n_common, dtype=float), beta) / beta


def rank_candidates(disc, n_row, users, m):
    """Positions (into disc) of the m best positive, defined discounted similarities."""
    cands = [(int(users[p]), float(disc[p]), int(n_row[p]), p) for p in range(len(disc))
             if not math.isnan(disc[p])]
    top = base.select_top_k(cands, m)
    return np.array([c[3] for c in top], dtype=np.int64)
