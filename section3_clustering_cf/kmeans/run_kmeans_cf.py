# Author: Mazen Karim Alaaeldin Abdelrahmen | ID: 222200065 | AIE425 Assignment 1 (Track C)
"""Section 3 Part 1: clustering quality versus recommendation quality (Q3.1 - Q3.4)."""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kmeans import elbow_by_chord, kmeans, silhouette, user_features, zscore
from utils.cf_engine import CFEngine, load_split
from utils.config import (BEST_CONFIG, CLUSTER_KS, KMEANS_DIR, SEED, load_json, save_csv,
                          save_json)
from utils.metrics import compare, evaluate

METHOD = "mean_cosine"
FEATURES = ["mean_rating", "log1p_n_ratings", "std_rating"]
SILHOUETTE_RATIO = 0.95
LABEL_Z = 0.25                 # |centroid z| above this earns a descriptive label
TIMING_REPEATS = 5
SAMPLE_USERS = 500             # users sampled for within-cluster vs random-pair similarity


def describe(z):
    rating = "generous" if z[0] > LABEL_Z else "strict" if z[0] < -LABEL_Z else "moderate"
    activity = "active" if z[1] > LABEL_Z else "light" if z[1] < -LABEL_Z else "average activity"
    spread = "varied" if z[2] > LABEL_Z else "consistent" if z[2] < -LABEL_Z else "typical spread"
    return f"{rating}, {activity}, {spread}"


def run_cf(engine, pairs, views, member_view, k, beta):
    """Predict `pairs`; each user's candidates are the users in member_view[user]."""
    preds, used, sim_time, pred_time = [], [], 0.0, 0.0
    for user_id, group in pairs.groupby("user_id", sort=False):
        view = views[member_view[user_id - 1]]
        t0 = time.perf_counter()
        sim, n = engine.similarities([user_id - 1], METHOD, view)
        t1 = time.perf_counter()
        for item_id in group["item_id"]:
            pred, ids, _, _ = engine.predict_one(user_id - 1, item_id - 1, sim[0], n[0],
                                                 METHOD, k, beta, view)
            preds.append(pred)
            used.append(len(ids))
        sim_time += t1 - t0
        pred_time += time.perf_counter() - t1
    out = pairs[["user_id", "item_id", "rating"]].copy()
    out["pred"] = preds
    out["n_used"] = used
    return out, sim_time, pred_time


def timed_cf(engine, pairs, views, member_view, k, beta):
    runs = [run_cf(engine, pairs, views, member_view, k, beta) for _ in range(TIMING_REPEATS)]
    sim_time = float(np.median([r[1] for r in runs]))
    pred_time = float(np.median([r[2] for r in runs]))
    return runs[0][0], sim_time, pred_time


def pair_statistics(engine, sample, labels_by_k):
    """Mean similarity of same-cluster pairs against all (random) pairs for sampled users."""
    rows = []
    for method in ("mean_cosine", "pearson"):
        sim, n = engine.similarities(sample, method)
        for min_n in (2, 20):
            defined = ~np.isnan(sim) & (n >= min_n)
            groups = [("all pairs", np.nan, defined)]
            groups += [("same cluster", k, defined & (labels[sample][:, None] == labels[None, :]))
                       for k, labels in labels_by_k.items()]
            for name, k, mask in groups:
                values = sim[mask]
                rows.append({"method": method, "min_n_co": min_n, "population": name, "K": k,
                             "n_pairs": int(mask.sum()), "mean_similarity": float(values.mean()),
                             "share_negative": float((np.round(values, 10) < 0).mean())})
    return pd.DataFrame(rows)


def negative_share(engine, targets, labels_by_k):
    sim, n = engine.similarities(np.array(targets) - 1, "pearson")
    rows = []
    for k, labels in labels_by_k.items():
        same = labels[np.array(targets) - 1][:, None] == labels[None, :]
        row = {"K": k}
        for min_n in (2, 10, 30):
            mask = same & ~np.isnan(sim) & (n >= min_n)
            row[f"n_pairs_nco{min_n}"] = int(mask.sum())
            row[f"share_negative_nco{min_n}"] = float((np.round(sim[mask], 10) < 0).mean())
            row[f"mean_pearson_nco{min_n}"] = float(sim[mask].mean())
        per_user = [(np.round(sim[i][m], 10) < 0).mean() for i, m in enumerate(same & ~np.isnan(sim)) if m.any()]
        row["min_user_share_negative"] = float(min(per_user))
        row["max_user_share_negative"] = float(max(per_user))
        rows.append(row)
    return pd.DataFrame(rows)


def taste_examples(engine, targets, labels, Z, X, counts):
    """Q3.3: look-alike cluster-mates with opposite tastes, and the reverse."""
    sim, n = engine.similarities(np.array(targets) - 1, "pearson")
    same_best, cross_best = None, None
    for row, user_id in enumerate(targets):
        u = user_id - 1
        distance = np.sqrt(((Z - Z[u]) ** 2).sum(axis=1))
        ok = ~np.isnan(sim[row]) & (n[row] >= 20)
        same = np.flatnonzero(ok & (labels == labels[u]) & (distance < 0.3))
        if len(same):
            v = same[np.argmin(sim[row][same])]
            if same_best is None or sim[row][v] < same_best[2]:
                same_best = (u, v, sim[row][v], n[row][v], distance[v])
        cross = np.flatnonzero(ok & (labels != labels[u]) & (distance > 1.0))
        if len(cross):
            v = cross[np.argmax(sim[row][cross])]
            if cross_best is None or sim[row][v] > cross_best[2]:
                cross_best = (u, v, sim[row][v], n[row][v], distance[v])
    rows = []
    for name, (u, v, s, n_co, d) in [("same cluster, similar features", same_best),
                                     ("different cluster, distant features", cross_best)]:
        rows.append({"case": name, "user_u": u + 1, "user_v": v + 1, "pearson": s,
                     "n_co": int(n_co), "feature_distance_z": d,
                     "cluster_u": int(labels[u]), "cluster_v": int(labels[v]),
                     "mean_u": X[u, 0], "mean_v": X[v, 0],
                     "n_ratings_u": int(counts[u]), "n_ratings_v": int(counts[v]),
                     "std_u": X[u, 2], "std_v": X[v, 2]})
    return pd.DataFrame(rows)


def line_plot(x, y_series, title, ylabel, path, mark=None):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for label, y, style, color in y_series:
        ax.plot(x, y, style, color=color, label=label)
    if mark is not None:
        ax.axvline(mark, color="grey", linestyle="--", linewidth=1, label=f"selected K={mark}")
    ax.set_title(title)
    ax.set_xlabel("Number of clusters K")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    KMEANS_DIR.mkdir(parents=True, exist_ok=True)
    train = load_split("train")
    targets = load_split("target_users")["user_id"].tolist()
    pairs = load_split("target_test_pairs")
    extended = load_split("extended_test_pairs")
    config = load_json(BEST_CONFIG)[METHOD]
    beta, k_nn = config["beta"], config["k"]

    user_ids, X_rows, count_list = user_features(train)        # own implementation
    Z_rows, mu, sigma = zscore(X_rows)                           # own implementation
    engine = CFEngine(train)
    m = engine.n_users
    assert user_ids == list(range(1, m + 1)), "every user must have training data"
    # Arrays only for tabulating results below.
    user_ids, X, Z, counts = np.array(user_ids), np.array(X_rows), np.array(Z_rows), np.array(count_list)
    features = pd.DataFrame(X, columns=FEATURES)
    features.insert(0, "user_id", user_ids)
    for j, name in enumerate(FEATURES):
        features[f"z_{name}"] = Z[:, j]
    save_csv(features, KMEANS_DIR / "user_features.csv")
    save_json({"features": FEATURES, "mean": mu, "std": sigma,
               "n_users": len(user_ids)}, KMEANS_DIR / "scaler.json")

    # 1. Clustering for every K
    labels_by_k, quality, assignments = {}, [], {"user_id": user_ids}
    offline = {}
    for K in CLUSTER_KS:
        t0 = time.perf_counter()
        label_list, centers, wcss, iterations = kmeans(Z_rows, K, n_init=10, seed=SEED)
        t_kmeans = time.perf_counter() - t0
        sil = silhouette(Z_rows, label_list)
        labels = np.array(label_list)
        sizes = np.bincount(labels, minlength=K)
        labels_by_k[K] = labels
        assignments[f"K{K}"] = labels
        offline[K] = t_kmeans
        quality.append({"K": K, "wcss": wcss, "silhouette": sil, "min_size": int(sizes.min()),
                        "max_size": int(sizes.max()), "sizes": " ".join(map(str, sizes)),
                        "iterations_best_run": iterations, "kmeans_seconds": t_kmeans})
        print(f"K={K}: WCSS={wcss:.1f} silhouette={sil:.4f} sizes {sizes.min()}-{sizes.max()}")
    quality = pd.DataFrame(quality)

    # 2. Choose K
    ks = quality["K"].to_numpy()
    K_elbow, chord = elbow_by_chord(ks.tolist(), quality["wcss"].tolist())
    K_sil = int(ks[quality["silhouette"].argmax()])
    sil_elbow = float(quality.loc[quality["K"] == K_elbow, "silhouette"].iloc[0])
    threshold = SILHOUETTE_RATIO * float(quality["silhouette"].max())
    chosen = K_elbow if sil_elbow >= threshold else K_sil
    quality["chord_distance_normalised"] = chord
    save_csv(quality, KMEANS_DIR / "cluster_quality.csv")
    save_csv(pd.DataFrame(assignments), KMEANS_DIR / "cluster_assignments.csv")
    selection = {"K_elbow": K_elbow, "K_silhouette": K_sil, "silhouette_at_K_elbow": sil_elbow,
                 "silhouette_max": float(quality["silhouette"].max()),
                 "silhouette_threshold": threshold, "chosen_K": int(chosen),
                 "beta": beta, "k_neighbors": k_nn, "similarity": METHOD,
                 "label_z": LABEL_Z, "timing_repeats": TIMING_REPEATS,
                 "sample_users": SAMPLE_USERS}
    save_json(selection, KMEANS_DIR / "k_selection.json")
    print(selection)

    # 3. Characterise clusters (every K; original units)
    chars = []
    for K, labels in labels_by_k.items():
        for c in range(K):
            member = labels == c
            z = Z[member].mean(axis=0)
            chars.append({"K": K, "cluster": c, "size": int(member.sum()),
                          "targets_in_cluster": int(sum(labels[u - 1] == c for u in targets)),
                          "mean_rating": float(X[member, 0].mean()),
                          "mean_n_ratings": float(counts[member].mean()),
                          "median_n_ratings": float(np.median(counts[member])),
                          "mean_std_rating": float(X[member, 2].mean()),
                          "z_mean_rating": z[0], "z_activity": z[1], "z_std": z[2],
                          "label": describe(z)})
    chars = pd.DataFrame(chars)
    save_csv(chars, KMEANS_DIR / "cluster_characteristics.csv")

    # 4. CF within clusters versus global CF
    everyone = {0: engine.all_users}
    global_assign = np.zeros(m, dtype=int)
    run_cf(engine, pairs, everyone, global_assign, k_nn, beta)          # warm-up, not recorded
    global_pred, g_sim, g_pred = timed_cf(engine, pairs, everyone, global_assign, k_nn, beta)
    global_ext = run_cf(engine, extended, everyone, global_assign, k_nn, beta)[0]
    save_csv(global_pred, KMEANS_DIR / "predictions_global.csv")
    cluster_preds, cluster_ext, results = {}, {}, []
    times = {"global": (g_sim, g_pred, 0.0, float(m - 1))}
    for K, labels in labels_by_k.items():
        t0 = time.perf_counter()
        views = {c: engine.view(np.flatnonzero(labels == c)) for c in range(K)}
        t_views = time.perf_counter() - t0
        pred, s_time, p_time = timed_cf(engine, pairs, views, labels, k_nn, beta)
        cluster_preds[K] = pred
        cluster_ext[K] = run_cf(engine, extended, views, labels, k_nn, beta)[0]
        save_csv(pred, KMEANS_DIR / f"predictions_K{K}.csv")
        comparisons = float(np.mean([(labels == labels[u - 1]).sum() - 1 for u in targets]))
        times[f"K={K}"] = (s_time, p_time, offline[K] + t_views, comparisons)

    everything = {"global": (global_pred, global_ext)}
    everything.update({f"K={K}": (cluster_preds[K], cluster_ext[K]) for K in labels_by_k})
    common_all = compare({name: v[0] for name, v in everything.items()}).set_index("method")
    for name, (pred, ext) in everything.items():
        own, ext_res = evaluate(pred), evaluate(ext)
        pairwise = compare({"global": global_pred, "x": pred}) if name != "global" else None
        s_time, p_time, off, comparisons = times[name]
        row = {"config": name, "mae": own["mae"], "rmse": own["rmse"], "coverage": own["coverage"],
               "n_predicted": own["n_predicted"], "n_requested": own["n_requested"],
               "common_all_mae": common_all.loc[name, "common_mae"],
               "common_all_rmse": common_all.loc[name, "common_rmse"],
               "n_common_all": int(common_all.loc[name, "n_common"]),
               "global_mae_on_pairwise_common": np.nan, "mae_on_pairwise_common": np.nan,
               "mean_n_used": float(pred.loc[pred["pred"].notna(), "n_used"].mean()),
               "extended_mae": ext_res["mae"], "extended_rmse": ext_res["rmse"],
               "extended_coverage": ext_res["coverage"],
               "similarity_computations_per_target": comparisons,
               "similarity_seconds": s_time, "prediction_seconds": p_time,
               "online_seconds": s_time + p_time, "offline_seconds": off}
        if pairwise is not None:
            row["global_mae_on_pairwise_common"] = pairwise.loc[0, "common_mae"]
            row["mae_on_pairwise_common"] = pairwise.loc[1, "common_mae"]
        results.append(row)
    results = pd.DataFrame(results)
    results["comparison_reduction_factor"] = (m - 1) / results["similarity_computations_per_target"]
    results["similarity_speedup"] = g_sim / results["similarity_seconds"]
    results["online_speedup"] = (g_sim + g_pred) / results["online_seconds"]
    save_csv(results, KMEANS_DIR / "cluster_cf_results.csv")

    # 5. Evidence for Q3.2 - Q3.4
    negatives = negative_share(engine, targets, labels_by_k)
    save_csv(negatives, KMEANS_DIR / "q32_negative_pearson_cluster_mates.csv")
    sample = np.sort(np.random.default_rng(SEED).choice(m, SAMPLE_USERS, replace=False))
    stats = pair_statistics(engine, sample, labels_by_k)
    save_csv(stats, KMEANS_DIR / "q34_within_cluster_vs_random_pairs.csv")
    examples = taste_examples(engine, targets, labels_by_k[chosen], Z, X, counts)
    save_csv(examples, KMEANS_DIR / "q33_taste_examples.csv")

    # 6. Plots
    line_plot(ks, [("WCSS", quality["wcss"], "o-", "#0072B2")],
              "Elbow curve: within-cluster sum of squares vs K", "WCSS (z-score units)",
              KMEANS_DIR / "elbow_wcss.png", mark=int(chosen))
    line_plot(ks, [("Silhouette", quality["silhouette"], "o-", "#D55E00")],
              "Mean silhouette score vs K", "Silhouette score",
              KMEANS_DIR / "silhouette.png", mark=int(chosen))
    clustered = results[results["config"] != "global"]
    glob = results.iloc[0]
    line_plot(ks, [("Within-cluster CF", clustered["mae"], "o-", "#0072B2"),
                   ("Global CF", [glob["mae"]] * len(ks), "--", "#D55E00")],
              "Test MAE: cluster-restricted vs global CF", "MAE (30 targets, 300 pairs)",
              KMEANS_DIR / "mae_vs_K.png", mark=int(chosen))
    line_plot(ks, [("Within-cluster CF", 100 * clustered["coverage"], "o-", "#0072B2"),
                   ("Global CF", [100 * glob["coverage"]] * len(ks), "--", "#D55E00")],
              "Coverage: cluster-restricted vs global CF", "Coverage (%)",
              KMEANS_DIR / "coverage_vs_K.png", mark=int(chosen))

    print(results.round(4).T.to_string())
    print(chars[chars["K"] == chosen].round(3).to_string(index=False))
    print(negatives.round(3).T.to_string())
    print(stats.round(3).to_string(index=False))
    print(examples.round(3).T.to_string())


if __name__ == "__main__":
    main()
