# Author: Mazen Karim Alaaeldin Abdelrahmen | ID: 222200065 | AIE425 Assignment 1 (Track C)
"""VERIFICATION ONLY: cross-check own K-means inertia and silhouette against scikit-learn.

Nothing produced here is used as a reported result.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.config import KMEANS_DIR, SEED, VERIFY_DIR, save_csv

INERTIA_TOL = 0.01      # different random restarts may reach slightly different local optima
SILHOUETTE_TOL = 1e-9   # same labels, so the two implementations must agree


def main():
    features = pd.read_csv(KMEANS_DIR / "user_features.csv")
    Z = features[[c for c in features.columns if c.startswith("z_")]].to_numpy()
    labels = pd.read_csv(KMEANS_DIR / "cluster_assignments.csv")
    quality = pd.read_csv(KMEANS_DIR / "cluster_quality.csv")
    rows = []
    for _, q in quality.iterrows():
        K = int(q["K"])
        own = labels[f"K{K}"].to_numpy()
        reference = KMeans(n_clusters=K, init="random", n_init=10, random_state=SEED).fit(Z)
        centers = np.array([Z[own == c].mean(axis=0) for c in range(K)])
        recomputed = float(((Z - centers[own]) ** 2).sum())
        sk_sil = float(silhouette_score(Z, own))
        rows.append({"K": K, "own_wcss": q["wcss"], "own_wcss_recomputed": recomputed,
                     "sklearn_inertia": reference.inertia_,
                     "inertia_relative_difference": (q["wcss"] - reference.inertia_) / reference.inertia_,
                     "own_silhouette": q["silhouette"], "sklearn_silhouette_own_labels": sk_sil,
                     "silhouette_abs_difference": abs(q["silhouette"] - sk_sil)})
    table = pd.DataFrame(rows)
    save_csv(table, VERIFY_DIR / "kmeans_vs_sklearn.csv")
    print(table.to_string(index=False))
    assert (table["inertia_relative_difference"].abs() <= INERTIA_TOL).all(), "inertia mismatch"
    assert (table["silhouette_abs_difference"] <= SILHOUETTE_TOL).all(), "silhouette mismatch"
    assert np.allclose(table["own_wcss"], table["own_wcss_recomputed"]), "WCSS inconsistent"
    print("PASSED")


if __name__ == "__main__":
    main()
