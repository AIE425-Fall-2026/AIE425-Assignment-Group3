# Authors: Ali Abdelhameed Abdo (223105892), Amr Ussama Nour-eldin Mohamed (223105975), Mazen Karim Alaaeldin Abdelrahmen (222200065) | AIE425 Assignment 1 (Track D, whole group)
"""Track D - Section 3 Part 4: evidence-based final recommender engineering decision.

Reads the saved results of Tracks A, B, C and D. No experiment is selected using the
final test results: item-based beta/k were selected on the validation split by Track D.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from utils.config import RESULTS, DATA_DIR, load_json, save_csv, save_json

OUT = RESULTS / "final_decision"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    timing = pd.read_csv(RESULTS / "complexity" / "timing_and_accuracy.csv")
    memory = pd.read_csv(RESULTS / "complexity" / "memory_estimates.csv")
    item = load_json(RESULTS / "item_based" / "item_based_summary.json")
    item_config = load_json(RESULTS / "item_based" / "selected_config.json")
    profile = load_json(DATA_DIR / "dataset_profile.json")
    relaxed = load_json(RESULTS / "complexity" / "relaxed_selected.json")
    n_users = int(profile["users"])
    n_items = int(profile["items"])
    n_pairs = int(item["test_evaluation"]["requested_pairs"])
    n_unique_test_items = int(item["test_evaluation"]["unique_target_items"])

    def row(config):
        matches = timing[timing.config == config]
        if matches.empty:
            raise ValueError(f"Missing Track C complexity row: {config}")
        return matches.iloc[0]

    global_user = row("global")
    strict = row("strict K=5")
    relaxed_row = row("relaxed K=5")
    mem_global = float(memory[memory.K == "global"].dense_MiB.iloc[0])
    mem_k5 = float(memory[memory.K.astype(str) == "5"].dense_MiB.iloc[0])
    item_comparisons = n_unique_test_items * max(0, n_items - 1)
    item_similarity_seconds = float(item["test_evaluation"]["similarity_seconds"])
    item_prediction_seconds = float(item["test_evaluation"]["prediction_seconds"])
    item_total_seconds = item_similarity_seconds + item_prediction_seconds
    item_memory = n_items * n_items * 8 / (1024 ** 2)

    rows = [
        {"configuration": "Global user-based CF", "similarity": "Mean-centered cosine",
         "beta": 40, "k": 40, "mae": float(global_user.mae), "rmse": float(global_user.rmse),
         "coverage": float(global_user.coverage), "requested_pairs": n_pairs,
         "similarity_comparisons_total": int(round(global_user.comparisons_per_target * 30)),
         "comparisons_per_requested_pair": float(global_user.comparisons_per_target * 30 / n_pairs),
         "similarity_build_seconds": float(global_user.similarity_seconds),
         "prediction_seconds_after_similarity": float(global_user.prediction_seconds),
         "measured_batch_total_seconds": float(global_user.online_seconds),
         "dense_float64_similarity_memory_mib": mem_global,
         "principal_limitation": "Requires a user-neighbor row for every active target user; query cost grows with the active user population."},
        {"configuration": "Global item-based CF", "similarity": "Adjusted cosine",
         "beta": item_config["beta"], "k": item_config["k"],
         "mae": float(item["test_evaluation"]["metrics"]["mae"]),
         "rmse": float(item["test_evaluation"]["metrics"]["rmse"]),
         "coverage": float(item["test_evaluation"]["metrics"]["coverage"]),
         "requested_pairs": n_pairs,
         "similarity_comparisons_total": int(item_comparisons),
         "comparisons_per_requested_pair": float(item_comparisons / n_pairs),
         "similarity_build_seconds": item_similarity_seconds,
         "prediction_seconds_after_similarity": item_prediction_seconds,
         "measured_batch_total_seconds": item_total_seconds,
         "dense_float64_similarity_memory_mib": item_memory,
         "principal_limitation": "The first similarity build is costly; infrequent items have weak or undefined evidence, and item-based CF is less personalized."},
        {"configuration": "Strict clustering-based user CF (K=5)", "similarity": "Mean-centered cosine",
         "beta": 40, "k": 40, "mae": float(strict.mae), "rmse": float(strict.rmse),
         "coverage": float(strict.coverage), "requested_pairs": n_pairs,
         "similarity_comparisons_total": int(round(strict.comparisons_per_target * 30)),
         "comparisons_per_requested_pair": float(strict.comparisons_per_target * 30 / n_pairs),
         "similarity_build_seconds": float(strict.similarity_seconds),
         "prediction_seconds_after_similarity": float(strict.prediction_seconds),
         "measured_batch_total_seconds": float(strict.online_seconds),
         "dense_float64_similarity_memory_mib": mem_k5,
         "principal_limitation": "Users in other clusters are excluded, including genuinely similar cross-cluster neighbors."},
        {"configuration": "Boundary-relaxed clustering-based user CF (K=5)", "similarity": "Mean-centered cosine",
         "beta": 40, "k": 40, "mae": float(relaxed_row.mae), "rmse": float(relaxed_row.rmse),
         "coverage": float(relaxed_row.coverage), "requested_pairs": n_pairs,
         "similarity_comparisons_total": int(round(relaxed_row.comparisons_per_target * 30)),
         "comparisons_per_requested_pair": float(relaxed_row.comparisons_per_target * 30 / n_pairs),
         "similarity_build_seconds": float(relaxed_row.similarity_seconds),
         "prediction_seconds_after_similarity": float(relaxed_row.prediction_seconds),
         "measured_batch_total_seconds": float(relaxed_row.online_seconds),
         "dense_float64_similarity_memory_mib": mem_k5,
         "principal_limitation": "Boundary search recovers some cross-cluster neighbors but spends much of the strict-clustering saving."},
    ]
    table = pd.DataFrame(rows)
    save_csv(table, OUT / "engineering_decision_comparison.csv")

    # Compare item-based and the best user-based method on exactly the 299 pairs
    # for which both produce predictions.
    pairwise = pd.read_csv(RESULTS / "item_based" / "comparison_best_user_vs_item.csv")
    save_csv(pairwise, OUT / "best_user_vs_item_common_pairs.csv")

    user = table[table.configuration == "Global user-based CF"].iloc[0]
    item_row = table[table.configuration == "Global item-based CF"].iloc[0]
    strict_row = table[table.configuration == "Strict clustering-based user CF (K=5)"].iloc[0]
    relaxed_decision_row = table[table.configuration == "Boundary-relaxed clustering-based user CF (K=5)"].iloc[0]
    item_mae_delta = float(item_row.mae - user.mae)
    item_rmse_delta = float(item_row.rmse - user.rmse)
    strict_mae_delta = float(strict_row.mae - user.mae)
    relaxed_mae_delta_vs_strict = float(relaxed_decision_row.mae - strict_row.mae)
    item_online_speedup = float(user.prediction_seconds_after_similarity / item_row.prediction_seconds_after_similarity)
    item_total_speed_ratio = float(item_row.measured_batch_total_seconds / user.measured_batch_total_seconds)

    recommendation = (
        f"Recommended configuration for a high-query-volume deployment: global item-based CF with "
        f"adjusted cosine, beta={item_config['beta']}, k={item_config['k']}, provided that item-item "
        "similarities are precomputed and cached offline. On the shared 300-pair test set it achieves "
        f"MAE={item_row.mae:.4f}, RMSE={item_row.rmse:.4f}, and coverage={item_row.coverage:.2%}. "
        f"Compared with global mean-centered user CF, its MAE is {item_mae_delta:+.4f}, its RMSE is "
        f"{item_rmse_delta:+.4f}, and coverage is lower by {(user.coverage-item_row.coverage)*100:.2f} "
        f"percentage points. Once the target-item similarity rows exist, the measured prediction phase "
        f"is {item_online_speedup:.1f}x faster ({item_row.prediction_seconds_after_similarity:.3f}s vs "
        f"{user.prediction_seconds_after_similarity:.3f}s for the 300-pair batch); the dense float64 "
        f"matrix estimate is {item_row.dense_float64_similarity_memory_mib:.1f} MiB vs "
        f"{user.dense_float64_similarity_memory_mib:.1f} MiB. However, the measured first-build-plus-predict "
        f"batch is {item_total_speed_ratio:.1f}x the user-based batch time, so this choice depends on "
        "amortizing the offline similarity build across repeated requests. If offline precomputation is "
        "not available, or minimum MAE and complete coverage are the overriding objectives, keep global "
        "mean-centered user-based CF (beta=40, k=40) as the safer default."
    )
    findings = [
        f"Strict K=5 clustering is the fastest measured batch ({strict_row.measured_batch_total_seconds:.3f}s) and cuts the global user-based comparison count by {(1-strict_row.similarity_comparisons_total/user.similarity_comparisons_total)*100:.1f}%, but its MAE is worse by {strict_mae_delta:.4f} and coverage falls from {user.coverage:.2%} to {strict_row.coverage:.2%}.",
        f"Boundary relaxation improves strict K=5 MAE by {-relaxed_mae_delta_vs_strict:.4f} and raises coverage to {relaxed_decision_row.coverage:.2%}, but its batch time increases from {strict_row.measured_batch_total_seconds:.3f}s to {relaxed_decision_row.measured_batch_total_seconds:.3f}s and its comparisons increase from {strict_row.similarity_comparisons_total:,} to {relaxed_decision_row.similarity_comparisons_total:,}.",
        f"Item-based CF has near-full coverage ({item_row.coverage:.2%}) and lower RMSE than global user CF by {-item_rmse_delta:.4f}, but it uses {item_row.similarity_comparisons_total/user.similarity_comparisons_total:.1f}x as many target-specific similarity comparisons in this workload and takes longer before its similarity rows are cached.",
    ]
    scope = {
        "dataset_specific": [
            f"MovieLens 1M with {n_users:,} users, {n_items:,} items, {profile['ratings']:,} ratings, and {profile['sparsity_percent']:.2f}% sparsity.",
            "The β=40, k=10 item-based choice, the reported errors, and the K=5 clustering trade-off are specific to seed 425 and this fixed split.",
            "The item test evaluation uses the 300 official target pairs and 260 unique target items; only 299 pairs received an item-based prediction.",
        ],
        "potentially_general": [
            "Item-item similarities can be precomputed and reused across many users, moving cost from query time to offline maintenance.",
            "Significance weighting is important when similarity scores are supported by small overlaps.",
            "Clustering can discard useful neighbors across cluster boundaries; boundary relaxation trades some of its savings to recover them.",
            "A lower MAE or a lower comparison count alone is not sufficient: coverage, RMSE, latency, memory, and update cost must also be considered.",
        ],
    }
    result = {
        "recommended_configuration": "Global item-based CF with adjusted cosine, beta=40, k=10, with offline precomputation and caching",
        "recommendation_text": recommendation,
        "quantitative_findings": findings,
        "dataset_specific_vs_general": scope,
        "relaxation_selected": relaxed,
        "item_based_config": item_config,
        "test_pairs": n_pairs,
        "item_target_items_in_test": n_unique_test_items,
        "common_pair_comparison": pairwise.to_dict(orient="records"),
        "answer_to_cheapest_question": (
            "No. Strict K=5 has the lowest measured batch time, but it sacrifices accuracy and coverage. "
            "Boundary relaxation recovers some quality at higher cost. The item-based option is not the "
            "cheapest first build, but can be efficient at serving time when item similarities are cached."
        ),
    }
    save_json(result, OUT / "engineering_decision.json")
    (OUT / "engineering_decision_summary.md").write_text(
        "# Final Engineering Decision\n\n" + recommendation + "\n\n## Quantitative findings\n\n" +
        "\n".join(f"- {x}" for x in findings) +
        "\n\n## Dataset-specific conclusions\n\n" + "\n".join(f"- {x}" for x in scope["dataset_specific"]) +
        "\n\n## General design lessons\n\n" + "\n".join(f"- {x}" for x in scope["potentially_general"]) + "\n",
        encoding="utf-8")

    # A compact plot supporting the accuracy/runtime trade-off.
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for r in table.itertuples():
        ax.scatter(r.measured_batch_total_seconds, r.mae, s=70)
        ax.annotate(r.configuration.replace(" CF", ""),
                    (r.measured_batch_total_seconds, r.mae), xytext=(6, 5),
                    textcoords="offset points", fontsize=8)
    ax.set_xlabel("Measured similarity-build + prediction time (seconds; 300-pair batch)")
    ax.set_ylabel("MAE (lower is better)")
    ax.set_title("Accuracy versus measured batch time")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_vs_batch_time.png", dpi=180)
    plt.close(fig)

    print(table[["configuration", "mae", "rmse", "coverage", "similarity_comparisons_total",
                 "measured_batch_total_seconds", "dense_float64_similarity_memory_mib"]].to_string(index=False))
    print("\nRecommendation:\n", recommendation)


if __name__ == "__main__":
    main()
