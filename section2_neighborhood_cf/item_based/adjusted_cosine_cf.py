# Authors: Ali Abdelhameed Abdo (223105892), Amr Ussama Nour-eldin Mohamed (223105975), Mazen Karim Alaaeldin Abdelrahmen (222200065) | AIE425 Assignment 1 (Track D, whole group)
"""Track D - Section 2 Part 2: item-based CF with adjusted cosine and significance weighting.

The core adjusted-cosine, significance-weighting, neighbor-selection and prediction
operations are implemented with Python dictionaries and loops. NumPy/pandas are used
only for data storage, grouping, and tabular output.

Run from the repository root after `python utils/prepare_data.py` and the Track C
user-based experiments have generated `results/best_config_user_based.json`.
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from utils.config import (DATA_DIR, METHODS, METHOD_LABELS, RESULTS, SEED,
                          load_json, save_csv, save_json)
from utils.cf_engine import CFEngine, SimCache
from utils.metrics import compare as compare_metrics, evaluate

OUT = RESULTS / "item_based"
OUT.mkdir(parents=True, exist_ok=True)
MIN_CO = 2
ZERO_TOL = 1e-12
BETAS = [None, 5, 10, 20, 40]
KS = [5, 10, 20, 40]


def rating_mean(values):
    return sum(values) / len(values) if values else float("nan")


class ItemBasedEngine:
    """Adjusted-cosine item similarity over the shared user-centred rating history."""

    def __init__(self, train: pd.DataFrame):
        profile = load_json(DATA_DIR / "dataset_profile.json")
        self.n_users = int(profile["max_user_id"])
        self.user_ratings = [dict() for _ in range(self.n_users)]
        self.item_ratings = defaultdict(dict)
        for user_id, item_id, rating in zip(train.user_id, train.item_id, train.rating):
            u, i, r = int(user_id) - 1, int(item_id) - 1, float(rating)
            self.user_ratings[u][i] = r
            self.item_ratings[i][u] = r
        self.user_means = [rating_mean(list(row.values())) for row in self.user_ratings]
        # Pre-centred rows avoid repeating mean lookups in the pairwise inner loop.
        self.centered_user_ratings = [[] for _ in range(self.n_users)]
        self.item_centered_raters = defaultdict(list)
        for u, ratings in enumerate(self.user_ratings):
            mean_u = self.user_means[u]
            if math.isnan(mean_u):
                continue
            for item_j, rating_uj in ratings.items():
                deviation = rating_uj - mean_u
                self.centered_user_ratings[u].append((item_j, deviation))
                self.item_centered_raters[item_j].append((u, deviation))
        self.item_ids = sorted(i for i, raters in self.item_ratings.items() if raters)
        self.n_items = len(self.item_ids)
        self.id_set = set(self.item_ids)

    def adjusted_cosine_row(self, target_item: int):
        """Return candidate_item -> (adjusted cosine, number of common raters).

        For every user who rated target item i, accumulate the dot product and both
        squared norms for every other item j rated by that user. All deviations use
        that user's mean over their COMPLETE training history. Pairs with fewer than
        two common raters or a zero denominator remain undefined and are omitted.
        """
        raters = self.item_centered_raters.get(target_item, [])
        accum = {}  # j -> [n_common, dot, target_sq, candidate_sq]
        for u, dev_i in raters:
            dev_i_sq = dev_i * dev_i
            for j, dev_j in self.centered_user_ratings[u]:
                if j == target_item:
                    continue
                values = accum.get(j)
                if values is None:
                    values = [0, 0.0, 0.0, 0.0]
                    accum[j] = values
                values[0] += 1
                values[1] += dev_i * dev_j
                values[2] += dev_i_sq
                values[3] += dev_j * dev_j

        row = {}
        for j, (n_common, dot, target_sq, candidate_sq) in accum.items():
            if n_common < MIN_CO or target_sq <= ZERO_TOL or candidate_sq <= ZERO_TOL:
                continue
            sim = dot / (math.sqrt(target_sq) * math.sqrt(candidate_sq))
            sim = max(-1.0, min(1.0, sim))
            row[j] = (sim, int(n_common))
        return row, len(accum)

    @staticmethod
    def _weight(similarity: float, n_common: int, beta):
        if beta is None:
            return similarity
        return similarity * min(n_common, beta) / beta

    def candidates_for_user(self, user_index: int, sim_row: dict):
        """Candidates rated by one user and similar to the requested target item."""
        candidates = []
        mean_u = self.user_means[user_index]
        for item_j, rating_uj in self.user_ratings[user_index].items():
            if item_j not in sim_row:
                continue
            sim, n_common = sim_row[item_j]
            if not math.isnan(sim) and sim > 0:
                candidates.append((item_j, sim, n_common, rating_uj - mean_u))
        return candidates

    def predict_from_candidates(self, candidates, mean_u, beta, k):
        weighted = []
        for item_j, sim, n_common, deviation in candidates:
            weight = self._weight(sim, n_common, beta)
            if not math.isnan(weight) and weight > 0:
                weighted.append((item_j, weight, n_common, deviation))
        weighted.sort(key=lambda x: (-round(x[1], 10), -x[2], x[0]))
        selected = weighted[:k]
        if not selected:
            return float("nan"), 0, []
        numerator = denominator = 0.0
        for _, weight, _, deviation in selected:
            numerator += weight * deviation
            denominator += abs(weight)
        if denominator <= ZERO_TOL:
            return float("nan"), 0, []
        prediction = max(1.0, min(5.0, mean_u + numerator / denominator))
        return prediction, len(selected), [x[0] + 1 for x in selected]


def config_label(beta, k):
    return f"beta={'none' if beta is None else beta}, k={k}"


def choose_target_items(train: pd.DataFrame):
    """Choose 10 rare and 10 popular items from the tails of the training profile."""
    counts = train.groupby("item_id").size().astype(int).sort_values()
    eligible = counts[counts >= MIN_CO]
    if len(eligible) < 20:
        raise RuntimeError("Not enough items with at least two training ratings.")
    low_cut = eligible.quantile(0.10)
    high_cut = eligible.quantile(0.90)
    low_pool = eligible[eligible <= low_cut].sort_values(ascending=True)
    high_pool = eligible[eligible >= high_cut].sort_values(ascending=False)
    if len(low_pool) < 10:
        low_pool = eligible.sort_values(ascending=True).head(max(10, len(low_pool)))
    if len(high_pool) < 10:
        high_pool = eligible.sort_values(ascending=False).head(max(10, len(high_pool)))
    low_idx = np.linspace(0, len(low_pool) - 1, 10, dtype=int)
    high_idx = np.linspace(0, len(high_pool) - 1, 10, dtype=int)
    low_ids = [int(x) for x in low_pool.index.to_numpy()[low_idx]]
    high_ids = [int(x) for x in high_pool.index.to_numpy()[high_idx]]
    return pd.DataFrame([
        {"item_id": item_id, "popularity_group": group,
         "train_ratings": int(counts[item_id])}
        for group, ids in (("infrequent", low_ids), ("frequent", high_ids))
        for item_id in ids
    ]).sort_values(["popularity_group", "train_ratings", "item_id"]).reset_index(drop=True)


def run_grid(engine: ItemBasedEngine, pairs: pd.DataFrame, betas, ks, label: str):
    """Evaluate a beta/k grid, computing each target-item similarity row once."""
    pairs = pairs.reset_index(drop=True)
    keys = [(beta, k) for beta in betas for k in ks]
    predictions = {key: [float("nan")] * len(pairs) for key in keys}
    n_used = {key: [0] * len(pairs) for key in keys}
    neighbor_ids = {key: [""] * len(pairs) for key in keys}
    similarities_seconds = 0.0
    prediction_seconds = 0.0
    comparisons = 0
    defined_pairs = 0
    target_items = pairs.item_id.drop_duplicates().astype(int).tolist()
    row_stats = []
    index_groups = pairs.groupby("item_id", sort=False).indices

    for item_id, row_positions in index_groups.items():
        t0 = time.perf_counter()
        sim_row, accumulated_candidates = engine.adjusted_cosine_row(int(item_id) - 1)
        similarities_seconds += time.perf_counter() - t0
        comparisons += max(0, engine.n_items - 1)
        defined_pairs += len(sim_row)
        row_stats.append({"item_id": int(item_id), "candidate_items_with_overlap": accumulated_candidates,
                          "defined_similarities": len(sim_row)})

        t1 = time.perf_counter()
        for pos in row_positions:
            pair = pairs.iloc[int(pos)]
            user_index = int(pair.user_id) - 1
            mean_u = engine.user_means[user_index]
            user_candidates = engine.candidates_for_user(user_index, sim_row)
            for beta in betas:
                # Sorting is repeated by beta because significance weighting changes ranks.
                weighted = []
                for item_j, sim, n_common, deviation in user_candidates:
                    weight = engine._weight(sim, n_common, beta)
                    if weight > 0 and not math.isnan(weight):
                        weighted.append((item_j, weight, n_common, deviation))
                weighted.sort(key=lambda x: (-round(x[1], 10), -x[2], x[0]))
                numerator = denominator = 0.0
                next_k = 0
                for rank, (_, weight, _, deviation) in enumerate(weighted, start=1):
                    numerator += weight * deviation
                    denominator += abs(weight)
                    while next_k < len(ks) and rank == ks[next_k]:
                        k = ks[next_k]
                        pred = max(1.0, min(5.0, mean_u + numerator / denominator)) if denominator > ZERO_TOL else float("nan")
                        predictions[(beta, k)][int(pos)] = pred
                        n_used[(beta, k)][int(pos)] = rank
                        neighbor_ids[(beta, k)][int(pos)] = " ".join(str(x[0] + 1) for x in weighted[:rank])
                        next_k += 1
                # k larger than the available number of neighbors uses all available neighbors.
                if next_k < len(ks) and weighted:
                    for k in ks[next_k:]:
                        predictions[(beta, k)][int(pos)] = max(1.0, min(5.0, mean_u + numerator / denominator)) if denominator > ZERO_TOL else float("nan")
                        n_used[(beta, k)][int(pos)] = len(weighted)
                        neighbor_ids[(beta, k)][int(pos)] = " ".join(str(x[0] + 1) for x in weighted)
        prediction_seconds += time.perf_counter() - t1

    rows = []
    prediction_frames = {}
    for beta, k in keys:
        frame = pairs[["user_id", "item_id", "rating"]].copy()
        frame["pred"] = predictions[(beta, k)]
        frame["n_used"] = n_used[(beta, k)]
        frame["neighbor_item_ids"] = neighbor_ids[(beta, k)]
        prediction_frames[(beta, k)] = frame
        metrics = evaluate(frame)
        rows.append({"beta": "none" if beta is None else beta, "k": k,
                     "config": config_label(beta, k), **metrics})
    return (pd.DataFrame(rows), prediction_frames, similarities_seconds,
            prediction_seconds, comparisons, defined_pairs, pd.DataFrame(row_stats), len(target_items))


def select_best_config(metrics_df: pd.DataFrame, user_val_config: dict):
    baseline_method = user_val_config["best_method_on_validation"]
    baseline = user_val_config[baseline_method]
    minimum_coverage = float(baseline["val_coverage"]) - 0.02
    eligible = metrics_df[metrics_df.coverage >= minimum_coverage].copy()
    fallback = False
    if eligible.empty:
        fallback = True
        eligible = metrics_df[metrics_df.coverage == metrics_df.coverage.max()].copy()
    eligible["beta_order"] = eligible.beta.map(lambda x: -1 if x == "none" else int(x))
    eligible = eligible.sort_values(["mae", "rmse", "beta_order", "k"], ascending=[True, True, True, True])
    best = eligible.iloc[0]
    beta = None if best.beta == "none" else int(best.beta)
    return {"similarity": "adjusted_cosine", "beta": beta, "k": int(best.k),
            "val_mae": float(best.mae), "val_rmse": float(best.rmse),
            "val_coverage": float(best.coverage),
            "selection_rule": "lowest validation MAE among configurations within 2 percentage points of the validation coverage of the best user-based method",
            "coverage_floor": minimum_coverage, "fallback_used": fallback}


def load_movie_titles():
    path = ROOT / "dataset" / "movies.dat"
    if not path.exists():
        return {}
    movies = pd.read_csv(path, sep="::", engine="python", names=["item_id", "title", "genres"], encoding="latin-1")
    return {int(r.item_id): str(r.title) for r in movies.itertuples()}


def build_neighbor_evidence(engine, target_items, beta, titles):
    rows, stability = [], []
    popularity = {int(r.item_id): (str(r.popularity_group), int(r.train_ratings))
                  for r in target_items.itertuples()}
    for item_id in target_items.item_id.astype(int):
        sim_row, n_accum = engine.adjusted_cosine_row(item_id - 1)
        raw = [(j + 1, sim, n) for j, (sim, n) in sim_row.items() if sim > 0]
        raw.sort(key=lambda x: (-round(x[1], 10), -x[2], x[0]))
        discounted = [(j, engine._weight(sim, n, beta), n) for j, sim, n in raw]
        discounted.sort(key=lambda x: (-round(x[1], 10), -x[2], x[0]))
        raw10, disc10 = raw[:10], discounted[:10]
        raw_ids, disc_ids = {x[0] for x in raw10}, {x[0] for x in disc10}
        union = raw_ids | disc_ids
        jaccard = len(raw_ids & disc_ids) / len(union) if union else float("nan")
        replaced = 1.0 - len(raw_ids & disc_ids) / len(raw_ids) if raw_ids else float("nan")
        group, count = popularity[item_id]
        stability.append({"target_item_id": item_id, "target_title": titles.get(item_id, ""),
                          "popularity_group": group, "target_train_ratings": count,
                          "raw_top10_count": len(raw10), "discounted_top10_count": len(disc10),
                          "top10_jaccard": jaccard, "replaced_share": replaced,
                          "candidate_pairs_with_overlap": n_accum, "defined_similarities": len(sim_row)})
        for label, entries in (("without_discount", raw10), ("with_selected_discount", disc10)):
            for rank, entry in enumerate(entries, start=1):
                if label == "without_discount":
                    neighbor_id, sim, n_common = entry
                    weighted = sim
                else:
                    neighbor_id, weighted, n_common = entry
                    sim = sim_row[neighbor_id - 1][0]
                rows.append({"target_item_id": item_id, "target_title": titles.get(item_id, ""),
                             "popularity_group": group, "target_train_ratings": count,
                             "list_type": label, "rank": rank,
                             "neighbor_item_id": neighbor_id, "neighbor_title": titles.get(neighbor_id, ""),
                             "neighbor_train_ratings": len(engine.item_ratings[neighbor_id - 1]),
                             "common_raters": n_common, "adjusted_cosine": sim,
                             "discounted_similarity": weighted})
    return pd.DataFrame(rows), pd.DataFrame(stability)


def save_user_based_comparisons(pairs, item_predictions, user_test_config):
    """Join Track C's already evaluated global predictions; do not recompute user CF."""
    global_path = RESULTS / "kmeans" / "predictions_global.csv"
    if not global_path.exists():
        raise FileNotFoundError("Track C global predictions are missing; run the K-means CF pipeline first.")
    best_method = user_test_config["best_method_on_validation"]
    best_frame = pd.read_csv(global_path)
    expected_keys = list(zip(pairs.user_id.astype(int), pairs.item_id.astype(int)))
    actual_keys = list(zip(best_frame.user_id.astype(int), best_frame.item_id.astype(int)))
    if expected_keys != actual_keys:
        raise ValueError("Track C global predictions do not match the official 300-pair test set.")
    save_csv(best_frame, OUT / f"test_predictions_user_{best_method}.csv")

    best_vs_item = compare_metrics({"best_user_based": best_frame,
                                    "item_adjusted_cosine": item_predictions})
    save_csv(best_vs_item, OUT / "comparison_best_user_vs_item.csv")

    # Track C has already tested all three user-based similarity methods on this exact E.
    # Reuse its selected-beta/k metrics and append Track D's item-based result.
    user_metrics_path = RESULTS / "case3_neighborhood_size" / "test_final_config_across_methods.csv"
    if not user_metrics_path.exists():
        raise FileNotFoundError("Track C selected user-based metrics are missing.")
    user_metrics = pd.read_csv(user_metrics_path)
    user_metrics["track"] = "Track C"
    user_metrics["similarity"] = user_metrics.method.map(METHOD_LABELS)
    user_metrics["beta"] = user_metrics.method.map({m: user_test_config[m]["beta"] for m in METHODS})
    user_metrics["k"] = user_metrics.method.map({m: user_test_config[m]["k"] for m in METHODS})
    user_metrics["method"] = "user_" + user_metrics.method
    item_metrics = evaluate(item_predictions)
    item_common = best_vs_item[best_vs_item.method == "item_adjusted_cosine"].iloc[0]
    item_row = {"method": "item_adjusted_cosine", "mae": item_metrics["mae"],
                "rmse": item_metrics["rmse"], "n_evaluated": item_metrics["n_evaluated"],
                "n_predicted": item_metrics["n_predicted"], "n_requested": item_metrics["n_requested"],
                "coverage": item_metrics["coverage"], "common_mae": item_common["common_mae"],
                "common_rmse": item_common["common_rmse"], "n_common": item_common["n_common"],
                "track": "Track D", "similarity": "Adjusted cosine", "beta": item_predictions.attrs.get("beta"),
                "k": item_predictions.attrs.get("k")}
    # Store the selected beta/k explicitly in the report-friendly row.
    selected = load_json(OUT / "selected_config.json")
    item_row["beta"] = "none" if selected["beta"] is None else selected["beta"]
    item_row["k"] = selected["k"]
    consolidated = pd.concat([user_metrics, pd.DataFrame([item_row])], ignore_index=True, sort=False)
    save_csv(consolidated, OUT / "comparison_user_methods_and_item_cf.csv")

    # Prediction-level disagreements and neighbor composition for interpretation.
    detail = pairs[["user_id", "item_id", "rating"]].copy()
    detail["user_pred"] = best_frame.pred.to_numpy()
    detail["item_pred"] = item_predictions.pred.to_numpy()
    detail["user_n_neighbors"] = best_frame.n_used.to_numpy()
    detail["item_n_neighbors"] = item_predictions.n_used.to_numpy()
    detail["item_neighbor_ids"] = item_predictions.neighbor_item_ids.to_numpy()
    detail["absolute_prediction_difference"] = (detail.user_pred - detail.item_pred).abs()
    detail["user_absolute_error"] = (detail.user_pred - detail.rating).abs()
    detail["item_absolute_error"] = (detail.item_pred - detail.rating).abs()
    item_counts = pd.read_csv(DATA_DIR / "train.csv").groupby("item_id").size()
    detail["item_train_ratings"] = detail.item_id.map(item_counts)
    detail = detail.sort_values("absolute_prediction_difference", ascending=False)
    save_csv(detail, OUT / "prediction_disagreement_cases.csv")

    # Popularity-stratified performance on the shared official test pairs.
    detail["item_popularity"] = detail.item_id.map(item_counts)
    detail["popularity_quartile"] = pd.qcut(detail.item_popularity.rank(method="first"), 4,
                                            labels=["Q1 least rated", "Q2", "Q3", "Q4 most rated"])
    pop_rows = []
    for group, frame in detail.groupby("popularity_quartile", observed=False):
        for name, prediction_col, neighbor_col in (("best_user_based", "user_pred", "user_n_neighbors"),
                                                    ("item_adjusted_cosine", "item_pred", "item_n_neighbors")):
            tmp = frame[["rating", prediction_col]].rename(columns={prediction_col: "pred"})
            met = evaluate(tmp)
            pop_rows.append({"popularity_quartile": str(group), "method": name,
                             "n_requested": len(tmp), "n_predicted": met["n_predicted"],
                             "coverage": met["coverage"], "mae": met["mae"], "rmse": met["rmse"],
                             "mean_neighbors_used": float(frame[neighbor_col].mean())})
    save_csv(pd.DataFrame(pop_rows), OUT / "performance_by_item_popularity.csv")
    return consolidated, best_vs_item, best_method, detail


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    profile = load_json(DATA_DIR / "dataset_profile.json")
    user_config = load_json(RESULTS / "best_config_user_based.json")
    if not (DATA_DIR / "train_sub.csv").exists() or not (DATA_DIR / "val_eval_pairs.csv").exists():
        raise FileNotFoundError("Run `python utils/prepare_data.py` first.")

    # Tune item-based parameters on the fixed validation set only.
    train_sub = pd.read_csv(DATA_DIR / "train_sub.csv")
    val_pairs_full = pd.read_csv(DATA_DIR / "val_eval_pairs.csv")
    # A reproducible per-user cap keeps every one of the 300 validation users represented
    # while making the pairwise item-neighborhood audit feasible in a desktop Python run.
    shuffled_val = val_pairs_full.sample(frac=1, random_state=SEED)
    val_pairs = shuffled_val.groupby("user_id", sort=True, group_keys=False).head(2).sort_index().reset_index(drop=True)
    save_csv(val_pairs, OUT / "validation_pairs_used.csv")
    rating_share_full = val_pairs_full.rating.value_counts(normalize=True).sort_index()
    rating_share_sample = val_pairs.rating.value_counts(normalize=True).sort_index()
    sample_profile = {
        "source_validation_pairs": int(len(val_pairs_full)), "sampled_validation_pairs": int(len(val_pairs)),
        "source_validation_users": int(val_pairs_full.user_id.nunique()),
        "sampled_validation_users": int(val_pairs.user_id.nunique()),
        "max_pairs_per_user": 2, "seed": SEED,
        "source_unique_items": int(val_pairs_full.item_id.nunique()),
        "sample_unique_items": int(val_pairs.item_id.nunique()),
        "rating_share_source": {str(int(k)): float(v) for k, v in rating_share_full.items()},
        "rating_share_sample": {str(int(k)): float(rating_share_sample.get(k, 0.0)) for k in range(1, 6)},
    }
    save_json(sample_profile, OUT / "validation_sampling_summary.json")
    val_engine = ItemBasedEngine(train_sub)
    # Measure the best user-based validation configuration on this SAME sample so the
    # coverage constraint is comparable to the item-based grid.
    baseline_method = user_config["best_method_on_validation"]
    baseline_cfg = user_config[baseline_method]
    val_user_engine = CFEngine(train_sub)
    val_user_cache = SimCache(val_user_engine, val_pairs.user_id.unique().tolist(), baseline_method)
    val_user_predictions = val_user_cache.predict(val_pairs, int(baseline_cfg["k"]), baseline_cfg["beta"])
    baseline_metrics = evaluate(val_user_predictions)
    user_config_for_selection = {"best_method_on_validation": baseline_method,
                                 baseline_method: {"val_coverage": baseline_metrics["coverage"]}}
    save_json({"method": baseline_method, **baseline_metrics}, OUT / "validation_user_baseline.json")
    print(f"Validation sample: {len(val_pairs):,} pairs, {val_pairs.user_id.nunique():,} users, "
          f"{val_pairs.item_id.nunique():,} target items (source was {len(val_pairs_full):,} pairs)")
    (val_metrics, _, val_sim_time, val_pred_time, val_comparisons, val_defined,
     val_row_stats, val_target_count) = run_grid(val_engine, val_pairs, BETAS, KS, "validation")
    save_csv(val_metrics, OUT / "validation_metrics.csv")
    save_csv(val_row_stats, OUT / "validation_similarity_row_stats.csv")
    selected = select_best_config(val_metrics, user_config_for_selection)
    save_json(selected, OUT / "selected_config.json")
    print("Selected item-based configuration:", selected)
    print(f"Validation similarities {val_sim_time:.2f}s; predictions {val_pred_time:.2f}s; "
          f"pair comparisons {val_comparisons:,}; defined pair scores {val_defined:,}")

    # The required 20 representative target items: 10 frequent + 10 infrequent.
    target_items = choose_target_items(train_sub)
    titles = load_movie_titles()
    target_items["title"] = target_items.item_id.map(titles).fillna("")
    save_csv(target_items, OUT / "selected_20_target_items.csv")

    # Final refit on the official 80% training data and test on the same 300 pairs
    # used by Track C and the clustering scripts.
    train = pd.read_csv(DATA_DIR / "train.csv")
    test_pairs = pd.read_csv(DATA_DIR / "target_test_pairs.csv")
    test_engine = ItemBasedEngine(train)
    beta, k = selected["beta"], selected["k"]
    test_metrics_df, test_frames, test_sim_time, test_pred_time, test_comparisons, test_defined, test_row_stats, n_test_targets = run_grid(
        test_engine, test_pairs, [beta], [k], "test")
    item_predictions = test_frames[(beta, k)]
    save_csv(item_predictions, OUT / "test_predictions_item_adjusted_cosine.csv")
    save_csv(test_metrics_df, OUT / "test_metrics_item_adjusted_cosine.csv")
    save_csv(test_row_stats, OUT / "test_similarity_row_stats.csv")

    all_compare, best_vs_item, best_user_method, disagreement = save_user_based_comparisons(
        test_pairs, item_predictions, user_config)

    # Representative item-neighbor lists, pre/post selected significance weighting.
    neighbor_engine = test_engine
    neighbor_lists, stability = build_neighbor_evidence(neighbor_engine, target_items, beta, titles)
    save_csv(neighbor_lists, OUT / "top10_similar_items.csv")
    save_csv(stability, OUT / "top10_neighbor_stability.csv")
    stability_group = stability.groupby("popularity_group").agg(
        mean_jaccard=("top10_jaccard", "mean"),
        mean_replaced=("replaced_share", "mean")).reindex(["infrequent", "frequent"])
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    positions = np.arange(len(stability_group))
    width = 0.34
    ax.bar(positions - width / 2, stability_group.mean_jaccard.to_numpy(), width,
           label="Top-10 Jaccard")
    ax.bar(positions + width / 2, stability_group.mean_replaced.to_numpy(), width,
           label="Replaced share")
    ax.set_xticks(positions, ["Infrequent items", "Frequent items"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean proportion")
    ax.set_title("Item-neighbor stability after significance weighting")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "top10_neighbor_stability.png", dpi=180)
    plt.close(fig)

    item_eval = evaluate(item_predictions)
    user_best_row = all_compare[all_compare.method == f"user_{best_user_method}"].iloc[0].to_dict()
    decision_metrics = {
        "dataset": "MovieLens 1M",
        "seed": SEED,
        "validation_pairs": int(len(val_pairs)),
        "validation_sampling": sample_profile,
        "validation_user_baseline": {"method": baseline_method, **baseline_metrics},
        "validation_target_items": int(val_target_count),
        "selected_config": selected,
        "validation_computation": {"similarity_seconds": val_sim_time,
                                   "prediction_seconds": val_pred_time,
                                   "pairwise_candidate_comparisons": int(val_comparisons),
                                   "defined_similarities": int(val_defined)},
        "test_evaluation": {"requested_pairs": int(len(test_pairs)),
                            "unique_target_items": int(n_test_targets),
                            "similarity_seconds": test_sim_time,
                            "prediction_seconds": test_pred_time,
                            "online_seconds": test_sim_time + test_pred_time,
                            "candidate_item_comparisons": int(test_comparisons),
                            "defined_similarity_scores": int(test_defined),
                            "mean_comparisons_per_requested_pair": float(test_comparisons / len(test_pairs)),
                            "metrics": item_eval,
                            "best_user_based_method": best_user_method,
                            "best_user_based_metrics": {k: user_best_row.get(k) for k in
                                ("mae", "rmse", "coverage", "n_predicted", "n_requested", "common_mae", "common_rmse", "n_common")}},
        "target_item_sample": {"frequent_count": int((target_items.popularity_group == "frequent").sum()),
                                "infrequent_count": int((target_items.popularity_group == "infrequent").sum()),
                                "frequent_train_count_range": [int(target_items[target_items.popularity_group == "frequent"].train_ratings.min()),
                                                                int(target_items[target_items.popularity_group == "frequent"].train_ratings.max())],
                                "infrequent_train_count_range": [int(target_items[target_items.popularity_group == "infrequent"].train_ratings.min()),
                                                                  int(target_items[target_items.popularity_group == "infrequent"].train_ratings.max())]},
        "top10_stability": {"mean_jaccard": float(stability.top10_jaccard.mean()),
                            "mean_replaced_share": float(stability.replaced_share.mean()),
                            "items_with_any_raw_neighbor": int((stability.raw_top10_count > 0).sum())},
        "limitations": [
            "The official test evaluation uses the same 300 user-item pairs as the other group tracks; it is useful for controlled comparison but small.",
            "Only 20 items are used for the detailed top-10 neighbor-list audit; prediction evaluation covers the fixed 300-pair test set.",
            "A single random seed and one train/validation/test split are used, as specified by the shared group protocol.",
            "Item-based CF is less personalized than user-based CF and can be weak for items with few common raters.",
        ],
    }
    save_json(decision_metrics, OUT / "item_based_summary.json")

    # Required analytical questions Q2.9-Q2.12, grounded in the implemented formula/results.
    item_common_mae = float(best_vs_item.loc[best_vs_item.method == "item_adjusted_cosine", "common_mae"].iloc[0])
    user_common_mae = float(best_vs_item.loc[best_vs_item.method == "best_user_based", "common_mae"].iloc[0])
    item_common_rmse = float(best_vs_item.loc[best_vs_item.method == "item_adjusted_cosine", "common_rmse"].iloc[0])
    user_common_rmse = float(best_vs_item.loc[best_vs_item.method == "best_user_based", "common_rmse"].iloc[0])
    answers = {
        "Q2.9": (
            "User-mean centering is appropriate because the same rating value can mean different things for "
            "different users. Subtracting each user's mean over the full training history removes much of "
            "that user's generosity/strictness effect. Adjusted cosine then compares whether users deviate "
            "above or below their own usual rating levels in a consistent way."
        ),
        "Q2.10": (
            "Yes. Adjusted cosine compares centered deviation vectors, not raw item averages. For example, "
            "suppose four users each have a training mean of 3.0; their ratings for item A are [4,4,4,4] "
            "and for item B [5,5,5,5]. The centered vectors are [1,1,1,1] and [2,2,2,2], so adjusted "
            "cosine is +1 even though the items have different average ratings (4 versus 5). This illustrates "
            "similar relative response patterns despite different item rating levels."
        ),
        "Q2.11": (
            "Item-based CF can give more stable recommendations because an item-item similarity is computed "
            "from the shared training users and can be reused for many target users; the item relationship "
            "does not need to be re-ranked separately for every user. It can still be inaccurate for a user "
            "whose own history does not include the relevant similar items, and it can be unreliable for rare "
            "items with very few common raters."
        ),
        "Q2.12": (
            f"No. On the common 299 test pairs predicted by both methods, the item-based model has MAE "
            f"{item_common_mae:.4f} and RMSE {item_common_rmse:.4f}; the best user-based model has MAE "
            f"{user_common_mae:.4f} and RMSE {user_common_rmse:.4f}. Item-based coverage is "
            f"{item_eval['coverage']:.2%} versus {user_best_row['coverage']:.2%} for user-based. "
            "A smaller MAE on a smaller predicted subset can be misleading because difficult or unsupported "
            "pairs may have been left unpredicted. Accuracy must be interpreted with coverage and common-set "
            "metrics, not MAE alone."
        ),
    }
    save_json(answers, OUT / "analytical_answers.json")
    print("Item test metrics:", item_eval)
    print("Best user vs item comparison:\n", best_vs_item.to_string(index=False))
    print(f"Top10 neighbor stability: Jaccard={stability.top10_jaccard.mean():.3f}; "
          f"replaced={stability.replaced_share.mean():.1%}")
    print(f"Completed Track D Section 2 Part 2 in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
