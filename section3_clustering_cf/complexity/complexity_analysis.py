# Author: Ali Abdelhameed Abdo | ID: 223105892 | AIE425 Assignment 1 (Track A)
"""Section 3 Part 3: computational complexity challenge (tasks 1-10, Q3.9-Q3.12).

Compares global user-based CF, strict clustering-based CF and boundary-relaxed
clustering-based CF with ONE shared stack: Track C's split, `cf_engine` (mean-centered cosine,
beta and k from results/best_config_user_based.json), K-means assignments and features.

Stages (run in this order; each saves its result for the next):
    python complexity_analysis.py --stage select    # choose the relaxation setting on validation data
    python complexity_analysis.py --stage offline   # measure features + K-means + candidate-list cost
    python complexity_analysis.py --stage main      # counts, memory, online timings, break-even, plots
    python complexity_analysis.py --stage alt       # Q3.11: same K, different K-means runs

Running times depend on the machine; theoretical counts do not. Seed 425.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "section3_clustering_cf" / "kmeans"))
from kmeans import kmeans, user_features, zscore
from utils.cf_engine import CFEngine, discount, load_split, select_top_k
from utils.config import (BEST_CONFIG, CLUSTER_KS, KMEANS_DIR, RESULTS, SEED, load_json, save_csv,
                          save_json)
from utils.metrics import compare, evaluate

OUT = RESULTS / "complexity"
METHOD = "mean_cosine"
RELAX_GRID = [(1, 5), (1, 10), (2, 5), (2, 10)]   # (nearest clusters searched, outside neighbors added)
DEFAULT_RELAX = (1, 10)
REPEATS = 5
BYTES = 8                                         # 64-bit floats
TOLERANCE = 0.002                                 # validation MAE tie band for the relaxation choice


# ---------------------------------------------------------------- candidate pools
class Pool:
    """Who is compared with the target user: everyone, the own cluster, or own cluster + outside."""

    def __init__(self, engine, labels=None, Z=None, beta=None, relax=None):
        self.engine, self.labels, self.beta, self.relax = engine, labels, beta, relax
        t0 = time.perf_counter()
        self.own, self.search = {}, {}
        if labels is not None:
            K = int(labels.max()) + 1
            for c in range(K):
                self.own[c] = engine.view(np.flatnonzero(labels == c))
            if relax is not None:
                centroids = np.array([Z[labels == c].mean(axis=0) for c in range(K)])
                dist = np.sqrt(((centroids[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2))
                for c in range(K):
                    near = [o for o in np.argsort(dist[c], kind="stable") if o != c][:relax[0]]
                    self.search[c] = (near, engine.view(np.flatnonzero(np.isin(labels, near))))
        self.offline_seconds = time.perf_counter() - t0      # building the candidate lists (offline)

    def __call__(self, u):
        """Return (view, sim row, overlap row, comparisons made, cross-cluster comparisons)."""
        e = self.engine
        if self.labels is None:
            sim, n = e.similarities([u], METHOD)
            return e.all_users, sim[0], n[0], e.n_users - 1, 0
        c = self.labels[u]
        own = self.own[c]
        sim, n = e.similarities([u], METHOD, own)
        if self.relax is None:
            return own, sim[0], n[0], len(own.users) - 1, 0
        _, sview = self.search[c]
        s_sim, s_n = e.similarities([u], METHOD, sview)
        cands = [(v, discount(float(s), int(k), self.beta), int(k))
                 for v, s, k in zip(sview.user_list, s_sim[0], s_n[0]) if not math.isnan(s)]
        chosen = [x[0] for x in select_top_k(cands, self.relax[1])]
        union = e.view(list(own.user_list) + chosen)
        u_sim = np.full(len(union.users), np.nan)
        u_n = np.zeros(len(union.users), dtype=np.int32)
        u_sim[union.column[own.users]], u_n[union.column[own.users]] = sim[0], n[0]
        for v in chosen:
            p = sview.column[v]
            u_sim[union.column[v]], u_n[union.column[v]] = s_sim[0][p], s_n[0][p]
        return union, u_sim, u_n, len(own.users) - 1 + len(sview.users), len(sview.users)


def run_pass(engine, pairs, pool, k, beta):
    preds, used, comps, searched = [], [], [], []
    t_sim = t_pred = 0.0
    for user_id, group in pairs.groupby("user_id", sort=False):
        u = user_id - 1
        t0 = time.perf_counter()
        view, sim, n, n_comp, n_search = pool(u)
        t1 = time.perf_counter()
        for item_id in group["item_id"]:
            pred, ids, _, _ = engine.predict_one(u, item_id - 1, sim, n, METHOD, k, beta, view)
            preds.append(pred)
            used.append(len(ids))
        t_sim += t1 - t0
        t_pred += time.perf_counter() - t1
        comps.append(n_comp)
        searched.append(n_search)
    out = pairs[["user_id", "item_id", "rating"]].copy()
    out["pred"], out["n_used"] = preds, used
    return out, t_sim, t_pred, float(np.mean(comps)), float(np.mean(searched))


def timed(engine, pairs, pool, k, beta, repeats=REPEATS):
    run_pass(engine, pairs, pool, k, beta)                     # warm-up, not recorded
    runs = [run_pass(engine, pairs, pool, k, beta) for _ in range(repeats)]
    return (runs[0][0], float(np.median([r[1] for r in runs])), float(np.median([r[2] for r in runs])),
            runs[0][3], runs[0][4])


def load_inputs():
    config = load_json(BEST_CONFIG)[METHOD]
    assign = pd.read_csv(KMEANS_DIR / "cluster_assignments.csv")
    feats = pd.read_csv(KMEANS_DIR / "user_features.csv")
    Z_cols = [c for c in feats.columns if c.startswith("z_")]
    chosen_K = int(load_json(KMEANS_DIR / "k_selection.json")["chosen_K"])
    labels = {K: assign[f"K{K}"].to_numpy() for K in CLUSTER_KS}
    return config["beta"], config["k"], labels, feats[Z_cols].to_numpy(), chosen_K


def relax_name(relax):
    return f"relaxed (nearest {relax[0]} cluster(s), +{relax[1]})"


# ---------------------------------------------------------------- stage: select
def stage_select():
    """Choose the boundary-relaxation setting on VALIDATION data (train_sub -> val ratings)."""
    OUT.mkdir(parents=True, exist_ok=True)
    beta, k_nn, labels, Z, chosen_K = load_inputs()
    engine = CFEngine(load_split("train_sub"))
    val = load_split("val_eval_pairs")
    lab = labels[chosen_K]
    results, frames = [], {}
    settings = [("strict", None)] + [(relax_name(r), r) for r in RELAX_GRID]
    for name, relax in settings:
        pool = Pool(engine, lab, Z, beta, relax)
        pred, _, _, comps, searched = run_pass(engine, val, pool, k_nn, beta)
        frames[name] = (pred, comps, searched)
        print(name, flush=True)
    table = compare({n: f[0] for n, f in frames.items()}).set_index("method")
    for name, (pred, comps, searched) in frames.items():
        results.append({"setting": name, "K": chosen_K, "val_mae": table.loc[name, "mae"],
                        "val_rmse": table.loc[name, "rmse"], "val_coverage": table.loc[name, "coverage"],
                        "val_common_mae": table.loc[name, "common_mae"], "n_common": int(table.loc[name, "n_common"]),
                        "comparisons_per_user": comps, "cross_cluster_search_per_user": searched})
    res = pd.DataFrame(results)
    save_csv(res, OUT / "relaxed_selection_validation.csv")
    rel = res[res["setting"] != "strict"]
    best = rel["val_common_mae"].min()
    near = rel[rel["val_common_mae"] <= best + TOLERANCE].sort_values("comparisons_per_user")
    pick = RELAX_GRID[[relax_name(r) for r in RELAX_GRID].index(near.iloc[0]["setting"])]
    save_json({"relaxed_clusters": pick[0], "relaxed_added": pick[1], "K": chosen_K,
               "rule": f"lowest validation common-pair MAE; ties within {TOLERANCE} go to the fewest comparisons"},
              OUT / "relaxed_selected.json")
    print(res.round(4).to_string(index=False), "\nselected:", pick)


# ---------------------------------------------------------------- stage: main
def theory_table(m, labels, Z, targets, relax):
    rows = []
    for K, lab in labels.items():
        sizes = np.bincount(lab, minlength=K)
        c_global = m * (m - 1) / 2
        c_cluster = float(sum(s * (s - 1) / 2 for s in sizes))
        balanced = K * (m / K) * (m / K - 1) / 2
        # per-target (online) counts
        strict_t = float(np.mean([sizes[lab[u]] - 1 for u in targets]))
        centroids = np.array([Z[lab == c].mean(axis=0) for c in range(K)])
        dist = np.sqrt(((centroids[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2))
        near = {c: [o for o in np.argsort(dist[c], kind="stable") if o != c][:relax[0]] for c in range(K)}
        searched_t = float(np.mean([sum(sizes[o] for o in near[lab[u]]) for u in targets]))
        pairs = {tuple(sorted((c, o))) for c in range(K) for o in near[c]}
        cross = float(sum(sizes[a] * sizes[b] for a, b in pairs))
        rows.append({"K": K, "m": m, "C_global": c_global, "C_cluster": c_cluster,
                     "reduction_percent": 100 * (1 - c_cluster / c_global),
                     "reduction_factor": c_global / c_cluster,
                     "min_cluster": int(sizes.min()), "max_cluster": int(sizes.max()),
                     "C_if_balanced": balanced, "imbalance_inflation": c_cluster / balanced,
                     "sum_squared_sizes": float((sizes.astype(float) ** 2).sum()),
                     "strict_comparisons_per_target": strict_t,
                     "strict_reduction_per_target_percent": 100 * (1 - strict_t / (m - 1)),
                     "relaxed_searched_per_target": searched_t,
                     "relaxed_comparisons_per_target": strict_t + searched_t,
                     "relaxed_reduction_per_target_percent": 100 * (1 - (strict_t + searched_t) / (m - 1)),
                     "C_relaxed_all_pairs": c_cluster + cross,
                     "relaxed_all_pairs_reduction_percent": 100 * (1 - (c_cluster + cross) / c_global),
                     "sizes": " ".join(map(str, sizes))})
    return pd.DataFrame(rows)


def memory_table(theory):
    rows = [{"K": "global", "dense_bytes": theory["m"].iloc[0] ** 2 * BYTES,
             "symmetric_bytes": theory["C_global"].iloc[0] * BYTES}]
    for _, t in theory.iterrows():
        rows.append({"K": int(t["K"]), "dense_bytes": t["sum_squared_sizes"] * BYTES,
                     "symmetric_bytes": t["C_cluster"] * BYTES})
    mem = pd.DataFrame(rows)
    mem["dense_MiB"] = mem["dense_bytes"] / 2 ** 20
    mem["symmetric_MiB"] = mem["symmetric_bytes"] / 2 ** 20
    mem["dense_reduction_percent"] = 100 * (1 - mem["dense_bytes"] / mem["dense_bytes"].iloc[0])
    return mem


def stage_main():
    OUT.mkdir(parents=True, exist_ok=True)
    beta, k_nn, labels, Z, chosen_K = load_inputs()
    selected = OUT / "relaxed_selected.json"
    relax = DEFAULT_RELAX
    if selected.exists():
        s = load_json(selected)
        relax = (s["relaxed_clusters"], s["relaxed_added"])
    else:
        print("WARNING: run --stage select first; using the default relaxation", relax)
    train = load_split("train")
    targets_df = load_split("target_users")
    targets = targets_df["user_id"].to_numpy() - 1
    pairs = load_split("target_test_pairs")
    engine = CFEngine(train)
    m = engine.n_users

    # ---- Tasks 1-4, 7, 8: theoretical counts and memory
    theory = theory_table(m, labels, Z, targets, relax)
    save_csv(theory, OUT / "theoretical_comparisons.csv")
    memory = memory_table(theory)
    save_csv(memory, OUT / "memory_estimates.csv")

    # ---- Tasks 5, 6, 9: measured online cost and accuracy (same 300 test pairs for everyone)
    frames, rows = {}, []
    g_pool = Pool(engine)
    g = timed(engine, pairs, g_pool, k_nn, beta)
    frames["global"] = g
    for K in CLUSTER_KS:
        frames[f"strict K={K}"] = timed(engine, pairs, Pool(engine, labels[K]), k_nn, beta)
        frames[f"relaxed K={K}"] = timed(engine, pairs, Pool(engine, labels[K], Z, beta, relax), k_nn, beta)
        print("done K =", K, flush=True)
    table = compare({n: f[0] for n, f in frames.items()}).set_index("method")
    base_sim, base_pred = g[1], g[2]
    th = theory.set_index("K")
    for name, (pred, t_sim, t_pred, comps, searched) in frames.items():
        K = None if name == "global" else int(name.split("=")[1])
        kind = "global" if K is None else name.split()[0]
        rows.append({"config": name, "kind": kind, "K": K, "mae": table.loc[name, "mae"],
                     "rmse": table.loc[name, "rmse"], "coverage": table.loc[name, "coverage"],
                     "n_predicted": int(table.loc[name, "n_predicted"]), "n_requested": int(table.loc[name, "n_requested"]),
                     "common_mae_all_methods": table.loc[name, "common_mae"],
                     "n_common_all_methods": int(table.loc[name, "n_common"]),
                     "comparisons_per_target": comps, "cross_cluster_search_per_target": searched,
                     "theoretical_reduction_percent": 100 * (1 - comps / (m - 1)),
                     "theoretical_factor": (m - 1) / comps,
                     "similarity_seconds": t_sim, "prediction_seconds": t_pred, "online_seconds": t_sim + t_pred,
                     "measured_similarity_reduction_percent": 100 * (1 - t_sim / base_sim),
                     "measured_online_reduction_percent": 100 * (1 - (t_sim + t_pred) / (base_sim + base_pred)),
                     "similarity_speedup": base_sim / t_sim, "online_speedup": (base_sim + base_pred) / (t_sim + t_pred),
                     "microseconds_per_comparison": 1e6 * t_sim / (len(targets) * comps),
                     "memory_dense_MiB_matrix": float(memory.loc[memory["K"].astype(str) == ("global" if K is None else str(K)), "dense_MiB"].iloc[0])})
    timing = pd.DataFrame(rows)

    # ---- Task 10: offline costs measured by --stage offline
    off_path = OUT / "offline_costs.csv"
    if not off_path.exists():
        raise SystemExit("run --stage offline first")
    off = pd.read_csv(off_path)
    # all-pairs similarity matrix cost (what a fully precomputed global model would need offline)
    t_pair = timing.loc[timing["kind"] == "global", "microseconds_per_comparison"].iloc[0] * 1e-6
    timing["offline_seconds"] = [0.0 if pd.isna(k) else float(off.loc[off["K"] == int(k),
                                 ("strict_offline_seconds" if kind == "strict" else "relaxed_offline_seconds")].iloc[0])
                                 for k, kind in zip(timing["K"], timing["kind"])]
    n_t = len(targets)
    saving = (base_sim + base_pred - (timing["similarity_seconds"] + timing["prediction_seconds"])) / n_t
    timing["online_saving_seconds_per_target_user"] = saving
    timing["break_even_target_users"] = np.where(saving > 0, timing["offline_seconds"] / saving.where(saving > 0), np.nan)
    save_csv(timing, OUT / "timing_and_accuracy.csv")
    allpairs = pd.DataFrame({"config": ["global"] + [f"strict K={K}" for K in CLUSTER_KS],
                             "pairs": [theory["C_global"].iloc[0]] + theory["C_cluster"].tolist(),
                             "estimated_all_pairs_similarity_seconds":
                             [theory["C_global"].iloc[0] * t_pair] + [c * t_pair for c in theory["C_cluster"]]})
    save_csv(allpairs, OUT / "all_pairs_offline_estimate.csv")
    save_json({"method": METHOD, "beta": beta, "k": k_nn, "chosen_K": chosen_K, "relaxation": list(relax),
               "repeats": REPEATS, "targets": int(n_t), "pairs": int(len(pairs)), "seed": SEED,
               "seconds_per_comparison_global": t_pair},
              OUT / "run_settings.json")
    make_plots(theory, timing, memory, chosen_K, relax)
    pd.set_option("display.width", 250)
    print(theory[["K", "C_cluster", "reduction_percent", "reduction_factor", "imbalance_inflation",
                  "strict_comparisons_per_target", "relaxed_comparisons_per_target"]].round(2).to_string(index=False))
    print(timing[["config", "mae", "coverage", "comparisons_per_target", "similarity_seconds", "prediction_seconds",
                  "theoretical_reduction_percent", "measured_online_reduction_percent", "online_speedup",
                  "microseconds_per_comparison", "offline_seconds", "break_even_target_users"]].round(3).to_string(index=False))
    print(memory.round(1).to_string(index=False))


def stage_offline():
    """Task 10: offline preprocessing cost (features, z-score, K-means, candidate lists), measured here."""
    OUT.mkdir(parents=True, exist_ok=True)
    beta, k_nn, labels, Z, chosen_K = load_inputs()
    relax = DEFAULT_RELAX
    if (OUT / "relaxed_selected.json").exists():
        sel = load_json(OUT / "relaxed_selected.json")
        relax = (sel["relaxed_clusters"], sel["relaxed_added"])
    train = load_split("train")
    engine = CFEngine(train)
    t0 = time.perf_counter()
    uid, X_rows, _ = user_features(train)
    Z_rows, _, _ = zscore(X_rows)
    t_features = time.perf_counter() - t0
    offline = {}
    for K in CLUSTER_KS:
        t0 = time.perf_counter()
        lab, _, wcss, _ = kmeans(Z_rows, K, n_init=10, seed=SEED)
        t_km = time.perf_counter() - t0
        assert (np.array(lab) == labels[K]).all(), f"K={K}: labels differ from Track C's saved clustering"
        offline[K] = {"features_zscore_seconds": t_features, "kmeans_seconds": t_km,
                      "strict_view_build_seconds": Pool(engine, labels[K]).offline_seconds,
                      "relaxed_view_build_seconds": Pool(engine, labels[K], Z, beta, relax).offline_seconds}
        print("offline K =", K, round(t_km, 1), flush=True)
    off = pd.DataFrame(offline).T.rename_axis("K").reset_index()
    off["K"] = off["K"].astype(int)
    off["strict_offline_seconds"] = off["features_zscore_seconds"] + off["kmeans_seconds"] + off["strict_view_build_seconds"]
    off["relaxed_offline_seconds"] = off["features_zscore_seconds"] + off["kmeans_seconds"] + off["relaxed_view_build_seconds"]
    save_csv(off, OUT / "offline_costs.csv")
    print(off.round(2).to_string(index=False))


def make_plots(theory, timing, memory, chosen_K, relax):
    ks = theory["K"].tolist()
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(ks, theory["reduction_percent"], "o-", color="#0072B2", label="All-pairs reduction, strict (C_cluster)")
    ax.plot(ks, theory["strict_reduction_per_target_percent"], "s--", color="#009E73", label="Per-target reduction, strict (30 targets)")
    ax.plot(ks, theory["relaxed_reduction_per_target_percent"], "^:", color="#D55E00",
            label=f"Per-target reduction, {relax_name(relax)}")
    ax.set_title("Theoretical reduction in similarity comparisons vs number of clusters")
    ax.set_xlabel("Number of clusters K")
    ax.set_ylabel("Reduction in comparisons (%)")
    ax.set_xticks(ks)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "theoretical_reduction_vs_K.png", dpi=200)
    plt.close(fig)

    s = timing[timing["kind"] == "strict"]
    r = timing[timing["kind"] == "relaxed"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(ks, s["theoretical_factor"], "o-", color="#0072B2", label="Strict: comparison-count reduction factor")
    ax.plot(ks, s["online_speedup"], "s--", color="#0072B2", label="Strict: measured online speed-up")
    ax.plot(ks, r["theoretical_factor"], "^-", color="#D55E00", label="Relaxed: comparison-count reduction factor")
    ax.plot(ks, r["online_speedup"], "v--", color="#D55E00", label="Relaxed: measured online speed-up")
    ax.set_title("Theoretical comparison reduction versus measured speed-up (per target user)")
    ax.set_xlabel("Number of clusters K")
    ax.set_ylabel("Factor relative to global CF (x)")
    ax.set_xticks(ks)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "theory_vs_measured_speedup.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sizes = [int(x) for x in theory.loc[theory["K"] == chosen_K, "sizes"].iloc[0].split()]
    axes[0].bar(range(len(sizes)), sizes, color="#0072B2")
    axes[0].axhline(sum(sizes) / len(sizes), color="#D55E00", linestyle="--", label="Balanced size m/K")
    axes[0].set_title(f"Cluster sizes at the selected K = {chosen_K}")
    axes[0].set_xlabel("Cluster")
    axes[0].set_ylabel("Number of users")
    axes[0].legend()
    axes[1].plot(ks, theory["imbalance_inflation"], "o-", color="#D55E00")
    axes[1].set_title("Extra comparisons caused by imbalance")
    axes[1].set_xlabel("Number of clusters K")
    axes[1].set_ylabel("C_cluster / C_cluster if all clusters were equal")
    axes[1].set_xticks(ks)
    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "cluster_imbalance.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    glob = timing[timing["kind"] == "global"].iloc[0]
    ax.scatter(glob["online_seconds"], glob["mae"], s=90, marker="*", color="black", label="Global", zorder=3)
    for kind, color, marker, frame in [("Strict", "#0072B2", "o", s), ("Relaxed", "#D55E00", "^", r)]:
        ax.scatter(frame["online_seconds"], frame["mae"], color=color, marker=marker, label=kind)
        for _, row in frame.iterrows():
            ax.annotate(f"K={int(row['K'])}", (row["online_seconds"], row["mae"]), fontsize=7,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_title("Accuracy versus online cost (30 target users, 300 test pairs)")
    ax.set_xlabel("Online time: similarity + prediction (seconds)")
    ax.set_ylabel("MAE on predicted pairs")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_vs_online_cost.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    mm = memory[memory["K"].astype(str) != "global"]
    ax.bar([str(k) for k in mm["K"]], mm["dense_MiB"], color="#0072B2", label="Cluster-restricted (dense blocks)")
    ax.axhline(memory["dense_MiB"].iloc[0], color="#D55E00", linestyle="--",
               label=f"Dense global matrix ({memory['dense_MiB'].iloc[0]:.0f} MiB)")
    ax.set_yscale("log")
    ax.set_title("Estimated similarity-matrix memory (64-bit floats)")
    ax.set_xlabel("Number of clusters K")
    ax.set_ylabel("Memory (MiB, log scale)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "memory_estimates.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- stage: alt (Q3.11)
def stage_alt():
    OUT.mkdir(parents=True, exist_ok=True)
    feats = pd.read_csv(KMEANS_DIR / "user_features.csv")
    Z_rows = feats[[c for c in feats.columns if c.startswith("z_")]].to_numpy().tolist()
    m, K = len(Z_rows), 10
    rows = []
    for seed in range(1, 9):
        lab, _, wcss, it = kmeans(Z_rows, K, n_init=1, seed=seed)
        sizes = np.bincount(lab, minlength=K)
        c = float(sum(s * (s - 1) / 2 for s in sizes))
        rows.append({"K": K, "init_seed": seed, "wcss": wcss, "min_size": int(sizes.min()), "max_size": int(sizes.max()),
                     "C_cluster": c, "reduction_percent": 100 * (1 - c / (m * (m - 1) / 2)), "sizes": " ".join(map(str, sizes))})
    sizes = np.array([m // K] * K)
    rows.append({"K": K, "init_seed": "ideal balanced", "wcss": np.nan, "min_size": int(sizes.min()), "max_size": int(sizes.max()),
                 "C_cluster": K * (m / K) * (m / K - 1) / 2,
                 "reduction_percent": 100 * (1 - K * (m / K) * (m / K - 1) / 2 / (m * (m - 1) / 2)), "sizes": "equal"})
    res = pd.DataFrame(rows)
    save_csv(res, OUT / "alt_clusterings_same_K.csv")
    print(res.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["select", "offline", "main", "alt"], required=True)
    stage = ap.parse_args().stage
    {"select": stage_select, "offline": stage_offline, "main": stage_main, "alt": stage_alt}[stage]()
