# Author: Amr Ussama Nour-eldin Mohamed | ID: 223105975 | AIE425 Assignment 1 (Track B)
"""Section 3 Part 2: the missing neighbor problem (Q3.5 - Q3.8).

Reuses Track C's split, similarity engine, K-means assignments and selected configuration.
Global neighbors: mean-centered cosine, beta and k from results/best_config_user_based.json,
top-10 positive discounted similarities (user level, independent of any item).
Clusters: results/kmeans/cluster_assignments.csv (features and K-means from Track C).
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils.cf_engine import load_split
from utils.trackb_compat import CFEngine, discount, rank_candidates   # adapter: Track C's engine, unchanged
from utils.config import BEST_CONFIG, CLUSTER_KS, KMEANS_DIR, RESULTS, load_json, save_csv, save_json
from utils.metrics import compare, evaluate

OUT = RESULTS / "neighbor_preservation"
METHOD = "mean_cosine"
TOP = 10
RELAX_GRID = [(1, 5), (1, 10), (2, 5), (2, 10)]   # (nearest clusters searched, neighbors added)
RELAX_KS = 3                                       # relaxation tested for chosen K, 20 and 50


def load_inputs():
    train = load_split("train")
    targets_df = load_split("target_users")
    targets = targets_df["user_id"].to_numpy()
    test = load_split("test")
    all_test = test[test["user_id"].isin(targets)].sort_values(["user_id", "item_id"]).reset_index(drop=True)
    official = load_split("target_test_pairs")
    assign = pd.read_csv(KMEANS_DIR / "cluster_assignments.csv")
    feats = pd.read_csv(KMEANS_DIR / "user_features.csv")
    Z = feats[[c for c in feats.columns if c.startswith("z_")]].to_numpy()
    chosen_K = int(load_json(KMEANS_DIR / "k_selection.json")["chosen_K"])
    config = load_json(BEST_CONFIG)[METHOD]
    return train, targets_df, all_test, official, assign, Z, chosen_K, config


# ---------------------------------------------------------------- candidate strategies
def strategy_global(engine):
    def run(u):
        t0 = time.perf_counter()
        sim, n = engine.similarities([u], METHOD)
        return sim[0], n[0], engine.n_users - 1, 0, time.perf_counter() - t0
    return run


def strategy_cluster(engine, labels, Z, beta, relax=None):
    """Strict clustering (relax=None) or boundary relaxation relax=(clusters_searched, m)."""
    views, search_views = {}, {}
    centroids = np.array([Z[labels == c].mean(axis=0) for c in range(labels.max() + 1)])
    dist = np.sqrt(((centroids[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2))

    def own_view(c):
        if c not in views:
            views[c] = engine.view(np.flatnonzero(labels == c))
        return views[c]

    def search_view(c, how_many):
        if (c, how_many) not in search_views:
            order = [o for o in np.argsort(dist[c], kind="stable") if o != c][:how_many]
            search_views[(c, how_many)] = engine.view(np.flatnonzero(np.isin(labels, order)))
        return search_views[(c, how_many)]

    def run(u):
        c = labels[u]
        view = own_view(c)
        t0 = time.perf_counter()
        sim_c, n_c = engine.similarities([u], METHOD, view)
        sim_full = np.full(engine.n_users, np.nan)
        n_full = np.zeros(engine.n_users, dtype=np.int32)
        sim_full[view.users], n_full[view.users] = sim_c[0], n_c[0]
        searched = 0
        if relax is not None:
            how_many, m = relax
            sv = search_view(c, how_many)
            sim_s, n_s = engine.similarities([u], METHOD, sv)
            ranked = rank_candidates(discount(sim_s[0], n_s[0], beta), n_s[0], sv.users, m)
            outside = sv.users[ranked]
            sim_full[outside], n_full[outside] = sim_s[0][ranked], n_s[0][ranked]
            searched = len(sv.users)
        return sim_full, n_full, len(view.users) - 1 + searched, searched, time.perf_counter() - t0
    return run


def run_pass(engine, eval_df, strategy, k, beta):
    preds, used, sims, searches, t_sim, t_pred = [], [], [], [], 0.0, 0.0
    for user_id, group in eval_df.groupby("user_id", sort=False):
        u = user_id - 1
        sim_full, n_full, n_sim, n_search, t = strategy(u)
        t_sim += t
        sims.append(n_sim)
        searches.append(n_search)
        t0 = time.perf_counter()
        for item_id in group["item_id"]:
            pred, ids, _, _ = engine.predict_one(u, item_id - 1, sim_full, n_full, METHOD, k, beta)
            preds.append(pred)
            used.append(len(ids))
        t_pred += time.perf_counter() - t0
    out = eval_df[["user_id", "item_id", "rating"]].copy()
    out["pred"], out["n_used"] = preds, used
    return out, {"similarity_computations": float(np.mean(sims)),
                 "cross_cluster_search_computations": float(np.mean(searches)),
                 "similarity_seconds": t_sim, "prediction_seconds": t_pred}


def timed(engine, eval_df, strategy, k, beta, repeats):
    runs = [run_pass(engine, eval_df, strategy, k, beta) for _ in range(repeats)]
    cost = dict(runs[0][1])
    cost["similarity_seconds"] = float(np.median([r[1]["similarity_seconds"] for r in runs]))
    cost["prediction_seconds"] = float(np.median([r[1]["prediction_seconds"] for r in runs]))
    return runs[0][0], cost


# ---------------------------------------------------------------- analysis helpers
def global_neighbors(engine, targets, beta):
    sim, n = engine.similarities(targets - 1, METHOD)
    rows, disc_rows = [], []
    for i, user_id in enumerate(targets):
        ids, s, n_co = engine.top_neighbors(sim[i], n[i], TOP, beta)
        for rank, (v, sv, nv) in enumerate(zip(ids, s, n_co), start=1):
            rows.append({"user_id": user_id, "rank": rank, "neighbor": int(v) + 1,
                         "discounted_similarity": float(sv), "n_co": int(nv)})
        disc_rows.append(discount(sim[i], n[i], beta))
    return pd.DataFrame(rows), np.array(disc_rows), sim


def preservation(neighbors, targets_df, labels):
    rows = []
    for _, t in targets_df.iterrows():
        u = int(t["user_id"])
        nb = neighbors[neighbors["user_id"] == u]
        same = labels[nb["neighbor"].to_numpy() - 1] == labels[u - 1]
        size = int((labels == labels[u - 1]).sum()) - 1
        rows.append({"user_id": u, "activity": t["activity"], "cluster": int(labels[u - 1]),
                     "cluster_size_excl_target": size, "n_neighbors": len(nb),
                     "preserved": int(same.sum()), "NP@10": same.sum() / TOP,
                     "preserved_neighbors": " ".join(map(str, nb["neighbor"][same])),
                     "excluded_neighbors": " ".join(map(str, nb["neighbor"][~same])),
                     "mean_sim_preserved": float(nb["discounted_similarity"][same].mean()) if same.any() else np.nan,
                     "mean_sim_excluded": float(nb["discounted_similarity"][~same].mean()) if (~same).any() else np.nan})
    return pd.DataFrame(rows)


def user_errors(pred, other=None):
    """Per-user MAE on predicted rows; with `other`, on rows both predicted (paired delta)."""
    p = pred.assign(err=(pred["pred"] - pred["rating"]).abs())
    if other is None:
        return p.groupby("user_id")["err"].agg(mae="mean", n_predicted=lambda s: s.notna().sum())
    both = pred["pred"].notna().to_numpy() & other["pred"].notna().to_numpy()
    a = pred.loc[both].assign(err=lambda d: (d["pred"] - d["rating"]).abs()).groupby("user_id")["err"].mean()
    b = other.loc[both].assign(err=lambda d: (d["pred"] - d["rating"]).abs()).groupby("user_id")["err"].mean()
    return pd.DataFrame({"mae_a": a, "mae_b": b})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3, help="timing repetitions (median)")
    repeats = ap.parse_args().repeats
    OUT.mkdir(parents=True, exist_ok=True)

    train, targets_df, all_test, official, assign, Z, chosen_K, config = load_inputs()
    targets = targets_df["user_id"].to_numpy()
    beta, k_nn = config["beta"], config["k"]
    engine = CFEngine(train)
    m = engine.n_users
    key = all_test["user_id"].astype(str) + "_" + all_test["item_id"].astype(str)
    official_key = set(official["user_id"].astype(str) + "_" + official["item_id"].astype(str))
    in_official = key.isin(official_key).to_numpy()

    # ---- Tasks 1-4: global top-10 neighbors and NP@10 for every K
    neighbors, disc, _ = global_neighbors(engine, targets, beta)
    cluster_of = {K: assign[f"K{K}"].to_numpy() for K in CLUSTER_KS}
    neighbors["cluster_at_chosen_K"] = cluster_of[chosen_K][neighbors["neighbor"].to_numpy() - 1]
    neighbors["target_cluster"] = cluster_of[chosen_K][neighbors["user_id"].to_numpy() - 1]
    neighbors["same_cluster"] = neighbors["cluster_at_chosen_K"] == neighbors["target_cluster"]
    neighbors["target_n_ratings"] = engine.count[neighbors["user_id"].to_numpy() - 1].astype(int)
    neighbors["neighbor_n_ratings"] = engine.count[neighbors["neighbor"].to_numpy() - 1].astype(int)
    save_csv(neighbors, OUT / "top10_global_neighbors.csv")

    np_tables = {K: preservation(neighbors, targets_df, cluster_of[K]).assign(K=K) for K in CLUSTER_KS}
    np_all = pd.concat(np_tables.values(), ignore_index=True)
    save_csv(np_all, OUT / "np10_per_user_all_K.csv")
    np_chosen = np_tables[chosen_K]
    save_csv(np_chosen, OUT / f"np10_per_user_K{chosen_K}.csv")
    activity = neighbors.groupby("user_id").agg(target_n_ratings=("target_n_ratings", "first"),
                                                mean_neighbor_n_ratings=("neighbor_n_ratings", "mean"),
                                                median_neighbor_n_ratings=("neighbor_n_ratings", "median"),
                                                mean_n_co=("n_co", "mean")).reset_index()
    activity = np_chosen[["user_id", "activity", "NP@10"]].merge(activity, on="user_id")
    activity_summary = activity.groupby("activity").agg(
        users=("user_id", "size"), mean_target_n_ratings=("target_n_ratings", "mean"),
        mean_neighbor_n_ratings=("mean_neighbor_n_ratings", "mean"), mean_n_co=("mean_n_co", "mean"),
        mean_NP=("NP@10", "mean")).reindex(["low", "medium", "high"]).reset_index()
    save_csv(activity_summary, OUT / f"activity_summary_K{chosen_K}.csv")

    by_k = []
    for K, t in np_tables.items():
        by_k.append({"K": K, "mean_NP@10": t["NP@10"].mean(), "median_NP@10": t["NP@10"].median(),
                     "min_NP@10": t["NP@10"].min(), "max_NP@10": t["NP@10"].max(),
                     "share_users_NP_below_0.5": float((t["NP@10"] < 0.5).mean()),
                     "mean_share_neighbors_excluded": 1 - t["NP@10"].mean(),
                     "mean_candidates_removed_percent": float(100 * (1 - (t["cluster_size_excl_target"] / (m - 1)).mean())),
                     "expected_NP_if_neighbors_random": float((t["cluster_size_excl_target"] / (m - 1)).mean()),
                     "min_neighbors_available": int(t["n_neighbors"].min()),
                     "mean_sim_preserved": t["mean_sim_preserved"].mean(),
                     "mean_sim_excluded": t["mean_sim_excluded"].mean()})
    by_k = pd.DataFrame(by_k)

    # ---- Prediction passes: global, strict (all K), relaxed (selected Ks)
    eval_df = all_test
    print("global ...", flush=True)
    global_pred, global_cost = timed(engine, eval_df, strategy_global(engine), k_nn, beta, repeats)
    strict_pred, strict_cost = {}, {}
    for K in CLUSTER_KS:
        print(f"strict K={K} ...", flush=True)
        strict_pred[K], strict_cost[K] = timed(
            engine, eval_df, strategy_cluster(engine, cluster_of[K], Z, beta), k_nn, beta, repeats)
    relax_Ks = sorted({chosen_K, 20, 50})[:RELAX_KS]
    relax_pred, relax_cost = {}, {}
    for K in relax_Ks:
        for how_many, mm in RELAX_GRID:
            print(f"relaxed K={K} clusters={how_many} m={mm} ...", flush=True)
            relax_pred[(K, how_many, mm)], relax_cost[(K, how_many, mm)] = timed(
                engine, eval_df, strategy_cluster(engine, cluster_of[K], Z, beta, (how_many, mm)),
                k_nn, beta, repeats)

    # ---- Verification against Track C's own cluster-CF predictions (300 official pairs)
    check = {}
    for name, mine, theirs in [("global", global_pred, "predictions_global.csv"),
                               (f"K={chosen_K}", strict_pred[chosen_K], f"predictions_K{chosen_K}.csv")]:
        ref = pd.read_csv(KMEANS_DIR / theirs)
        merged = ref.merge(mine, on=["user_id", "item_id"], suffixes=("_ref", "_mine"))
        both = merged["pred_ref"].notna() & merged["pred_mine"].notna()
        check[name] = {"pairs": int(len(merged)),
                       "same_prediction_availability": bool((merged["pred_ref"].notna() == merged["pred_mine"].notna()).all()),
                       "max_abs_difference": float((merged.loc[both, "pred_ref"] - merged.loc[both, "pred_mine"]).abs().max())}
    save_json(check, OUT / "verification_against_trackC.json")

    # ---- Strategy comparison tables (all target test ratings, and the 300 official pairs)
    comp_rows = []
    def add_rows(K, named, costs):
        for subset, mask in [("all target test ratings", np.ones(len(eval_df), bool)),
                             ("300 official pairs", in_official)]:
            frames = {name: p.loc[mask].reset_index(drop=True) for name, p in named.items()}
            table = compare(frames).set_index("method")
            for name in named:
                c = costs[name]
                comp_rows.append({"K": K, "subset": subset, "method": name,
                                  "mae": table.loc[name, "mae"], "rmse": table.loc[name, "rmse"],
                                  "coverage": table.loc[name, "coverage"],
                                  "n_predicted": table.loc[name, "n_predicted"],
                                  "n_requested": table.loc[name, "n_requested"],
                                  "common_mae": table.loc[name, "common_mae"],
                                  "common_rmse": table.loc[name, "common_rmse"],
                                  "n_common": table.loc[name, "n_common"],
                                  "similarity_computations_per_target": c["similarity_computations"],
                                  "cross_cluster_search_per_target": c["cross_cluster_search_computations"],
                                  "reduction_factor_vs_global": (m - 1) / c["similarity_computations"],
                                  "similarity_seconds": c["similarity_seconds"],
                                  "prediction_seconds": c["prediction_seconds"],
                                  "online_seconds": c["similarity_seconds"] + c["prediction_seconds"]})
    for K in CLUSTER_KS:
        named, costs = {"global": global_pred, "strict": strict_pred[K]}, {"global": global_cost, "strict": strict_cost[K]}
        for (kk, how_many, mm), p in relax_pred.items():
            if kk == K:
                name = f"relaxed (nearest {how_many} cluster(s), +{mm})"
                named[name], costs[name] = p, relax_cost[(kk, how_many, mm)]
        add_rows(K, named, costs)
    comparison = pd.DataFrame(comp_rows)
    comparison["online_speedup_vs_global"] = comparison.groupby(["K", "subset"])["online_seconds"].transform(
        lambda s: s.iloc[0] / s)
    save_csv(comparison, OUT / "strategy_comparison.csv")

    # ---- Tasks 5-7: five lowest-NP users at the chosen K
    lowest = np_chosen.sort_values(["NP@10", "user_id"]).head(5)
    save_csv(lowest, OUT / "lowest5_users.csv")
    gp = global_pred.loc[in_official].reset_index(drop=True)
    sp = strict_pred[chosen_K].loc[in_official].reset_index(drop=True)
    detail = gp[["user_id", "item_id", "rating"]].assign(pred_global=gp["pred"], pred_cluster=sp["pred"],
                                                         n_used_global=gp["n_used"], n_used_cluster=sp["n_used"])
    detail["abs_error_global"] = (detail["pred_global"] - detail["rating"]).abs()
    detail["abs_error_cluster"] = (detail["pred_cluster"] - detail["rating"]).abs()
    detail = detail[detail["user_id"].isin(lowest["user_id"])].merge(lowest[["user_id", "NP@10"]], on="user_id")
    save_csv(detail, OUT / "lowest5_pair_predictions.csv")
    summary = detail.groupby("user_id").agg(
        NP=("NP@10", "first"), pairs=("item_id", "size"),
        global_predicted=("pred_global", lambda s: int(s.notna().sum())),
        cluster_predicted=("pred_cluster", lambda s: int(s.notna().sum())),
        global_mae=("abs_error_global", "mean"), cluster_mae=("abs_error_cluster", "mean")).reset_index()
    save_csv(summary, OUT / "lowest5_summary.csv")

    # Task 7 (and Q3.7): per-user error change versus NP, pooled over all K
    assoc = []
    for K in CLUSTER_KS:
        d = user_errors(strict_pred[K], global_pred)
        d = d.rename(columns={"mae_a": "mae_cluster", "mae_b": "mae_global"}).reset_index()
        d["delta_mae"] = d["mae_cluster"] - d["mae_global"]
        d = d.merge(np_tables[K][["user_id", "NP@10", "activity"]], on="user_id").assign(K=K)
        assoc.append(d)
    assoc = pd.concat(assoc, ignore_index=True)
    save_csv(assoc, OUT / "np_vs_error_all_K.csv")
    corr = {}
    for label, d in [("pooled over K", assoc)] + [(f"K={K}", assoc[assoc["K"] == K]) for K in CLUSTER_KS]:
        rho_d, p_d = spearmanr(d["NP@10"], d["delta_mae"])
        rho_m, p_m = spearmanr(d["NP@10"], d["mae_cluster"])
        corr[label] = {"n": int(len(d)), "spearman_NP_vs_delta_mae": float(rho_d), "p_delta": float(p_d),
                       "spearman_NP_vs_cluster_mae": float(rho_m), "p_cluster_mae": float(p_m)}
    low_half = assoc[assoc["NP@10"] <= assoc["NP@10"].median()]
    high_half = assoc[assoc["NP@10"] > assoc["NP@10"].median()]
    corr["median_split_pooled"] = {"median_NP": float(assoc["NP@10"].median()),
                                   "mean_delta_low_NP_half": float(low_half["delta_mae"].mean()),
                                   "mean_delta_high_NP_half": float(high_half["delta_mae"].mean())}
    save_json(corr, OUT / "np_error_correlation.json")

    # ---- Q3.5: cross-cluster pairs can be more similar than same-cluster pairs
    labels = cluster_of[chosen_K]
    q35 = []
    for i, u in enumerate(targets - 1):
        row = disc[i]
        same = (labels == labels[u]) & ~np.isnan(row)
        same[u] = False
        other = (labels != labels[u]) & ~np.isnan(row)
        s_same, s_other = row[same], row[other]
        q35.append({"user_id": u + 1, "cluster": int(labels[u]),
                    "best_outside_similarity": float(s_other.max()), "best_outside_user": int(np.flatnonzero(other)[s_other.argmax()]) + 1,
                    "median_same_cluster_similarity": float(np.median(s_same)),
                    "p90_same_cluster_similarity": float(np.quantile(s_same, 0.9)),
                    "best_same_cluster_similarity": float(s_same.max()),
                    "outside_beats_median_same": bool(s_other.max() > np.median(s_same)),
                    "outside_beats_best_same": bool(s_other.max() > s_same.max()),
                    "outside_pairs_above_median_same": int((s_other > np.median(s_same)).sum())})
    q35 = pd.DataFrame(q35)
    save_csv(q35, OUT / "q35_cross_cluster_similarity.csv")

    # ---- Q3.6: removal versus preservation versus accuracy, across K
    tradeoff = by_k[["K", "mean_candidates_removed_percent", "mean_NP@10"]].copy()
    own = comparison[(comparison["subset"] == "all target test ratings") & (comparison["method"] == "strict")]
    glob = comparison[(comparison["subset"] == "all target test ratings") & (comparison["method"] == "global")]
    tradeoff = tradeoff.merge(own[["K", "mae", "coverage", "common_mae"]].rename(
        columns={"mae": "strict_mae", "coverage": "strict_coverage", "common_mae": "strict_common_mae"}), on="K")
    tradeoff = tradeoff.merge(glob[["K", "common_mae"]].rename(columns={"common_mae": "global_common_mae"}), on="K")
    tradeoff["common_mae_increase"] = tradeoff["strict_common_mae"] - tradeoff["global_common_mae"]
    save_csv(tradeoff, OUT / "q36_removal_vs_preservation.csv")

    # ---- Q3.7: does restoring the excluded neighbors always help?
    chosen_assoc = assoc[assoc["K"] == chosen_K]
    rel_chosen = comparison[(comparison["K"] == chosen_K) & (comparison["subset"] == "all target test ratings")]
    q37 = {"K": chosen_K, "users_compared": int(len(chosen_assoc)),
           "users_where_global_better_than_strict": int((chosen_assoc["delta_mae"] > 0).sum()),
           "users_where_strict_better_than_global": int((chosen_assoc["delta_mae"] < 0).sum()),
           "largest_improvement_from_restoring": float(chosen_assoc["delta_mae"].max()),
           "largest_loss_from_restoring": float(chosen_assoc["delta_mae"].min()),
           "pooled_over_K_users_where_strict_better": int((assoc["delta_mae"] < 0).sum()),
           "pooled_over_K_total": int(len(assoc))}
    save_json(q37, OUT / "q37_restoring_neighbors.json")

    save_json({"chosen_K": chosen_K, "beta": beta, "k": k_nn, "similarity": METHOD,
               "relaxation_tested_for_K": relax_Ks, "relaxation_grid": RELAX_GRID,
               "timing_repeats": repeats, "targets": int(len(targets)),
               "eval_pairs_all_target_test": int(len(eval_df)), "official_pairs": int(in_official.sum())},
              OUT / "run_settings.json")

    # ---- Plots
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(by_k["K"], by_k["mean_NP@10"], "o-", color="#0072B2", label="Mean NP@10 (30 targets)")
    ax.plot(by_k["K"], 1 - by_k["mean_candidates_removed_percent"] / 100, "s--", color="#999999",
            label="Share of candidates kept in cluster")
    ax.axvline(chosen_K, color="grey", linestyle=":", linewidth=1, label=f"selected K={chosen_K}")
    ax.set_title("Neighbor preservation NP@10 vs number of clusters K")
    ax.set_xlabel("Number of clusters K")
    ax.set_ylabel("Fraction")
    ax.set_xticks(by_k["K"])
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "np10_vs_K.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.scatter(assoc["NP@10"] + np.random.default_rng(425).uniform(-0.015, 0.015, len(assoc)),
               assoc["delta_mae"], s=14, alpha=0.5, color="#D55E00")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Neighbor preservation vs change in MAE (cluster CF minus global CF)")
    ax.set_xlabel("NP@10 of the target user (jittered; all K pooled)")
    ax.set_ylabel("MAE(cluster) - MAE(global), per user")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "np10_vs_error.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(relax_Ks), figsize=(4.6 * len(relax_Ks), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    sub = comparison[comparison["subset"] == "all target test ratings"]
    for ax, K in zip(axes, relax_Ks):
        d = sub[sub["K"] == K]
        for _, r in d.iterrows():
            style = {"global": ("#000000", "*"), "strict": ("#0072B2", "o")}.get(r["method"], ("#D55E00", "s"))
            ax.scatter(r["similarity_computations_per_target"], r["common_mae"], color=style[0], marker=style[1], s=50)
            ax.annotate(r["method"].replace("relaxed ", "").replace("(nearest ", "(").replace(" cluster(s)", "c"),
                        (r["similarity_computations_per_target"], r["common_mae"]), fontsize=6,
                        xytext=(3, 3), textcoords="offset points")
        ax.set_title(f"K={K}")
        ax.set_xlabel("Similarity computations per target")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("MAE on common predicted ratings")
    fig.suptitle("Strict vs boundary-relaxed clustering vs global CF: accuracy against cost")
    fig.tight_layout()
    fig.savefig(OUT / "relaxation_tradeoff.png", dpi=200)
    plt.close(fig)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(by_k.round(3).to_string(index=False))
    print(activity_summary.round(2).to_string(index=False))
    print(np_chosen[["user_id", "activity", "cluster", "cluster_size_excl_target", "preserved", "NP@10"]]
          .sort_values("NP@10").to_string(index=False))
    print(summary.round(3).to_string(index=False))
    print(json_like(corr))
    print(q37)
    print(q35[["outside_beats_median_same", "outside_beats_best_same"]].sum().to_dict())
    print(tradeoff.round(4).to_string(index=False))
    print(check)
    show = comparison[(comparison["subset"] == "all target test ratings") & comparison["K"].isin(relax_Ks)]
    print(show[["K", "method", "mae", "rmse", "coverage", "common_mae", "n_common", "similarity_computations_per_target",
                "cross_cluster_search_per_target", "online_seconds", "online_speedup_vs_global"]].round(4).to_string(index=False))


def json_like(d):
    return {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()} for k, v in d.items()}


if __name__ == "__main__":
    main()
