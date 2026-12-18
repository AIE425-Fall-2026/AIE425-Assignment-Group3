# Author: Mazen Karim Alaaeldin Abdelrahmen | ID: 222200065 | AIE425 Assignment 1 (Track C)
"""Section 2 Part 1, Case study 3: neighborhood size versus prediction quality (Q2.8)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.cf_engine import CFEngine, SimCache, load_split
from utils.config import (BEST_CONFIG, CASE2_DIR, CASE3_DIR, KS, METHODS, METHOD_COLORS,
                          METHOD_LABELS, beta_label, load_json, save_csv, save_json)
from utils.metrics import compare, evaluate


def make_plots(table):
    for metric, ylabel, fname in [("mae", "MAE", "mae_vs_k.png"),
                                  ("coverage", "Coverage (%)", "coverage_vs_k.png")]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, split, title in [(axes[0], "val", "Validation"), (axes[1], "test", "Test (E)")]:
            for method, style in zip(METHODS, ["o-", "s--", "^:"]):
                part = table[table["method"] == method]
                y = part[f"{split}_{metric}"] * (100 if metric == "coverage" else 1)
                ax.plot(part["k"], y, style, color=METHOD_COLORS[method],
                        label=f"{METHOD_LABELS[method]} (beta={part['beta'].iloc[0]})")
            ax.set_title(f"{title}: {ylabel} vs neighborhood size")
            ax.set_xticks(KS)
            ax.set_xlabel("Maximum neighbors k")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
        axes[0].legend()
        fig.tight_layout()
        fig.savefig(CASE3_DIR / fname, dpi=200)
        plt.close(fig)


def main():
    CASE3_DIR.mkdir(parents=True, exist_ok=True)
    best_beta = load_json(CASE2_DIR / "selected_beta.json")
    targets = load_split("target_users")["user_id"].tolist()
    pairs = load_split("target_test_pairs")
    extended = load_split("extended_test_pairs")
    val_pairs = load_split("val_eval_pairs")
    val_users = load_split("validation_users")["user_id"].tolist()
    engine = CFEngine(load_split("train"))
    engine_sub = CFEngine(load_split("train_sub"))

    rows, per_user, test_preds = [], [], {}
    for method in METHODS:
        beta = best_beta[method]
        cache_test = SimCache(engine, targets, method)
        cache_val = SimCache(engine_sub, val_users, method)
        cache_ext = SimCache(engine, extended["user_id"], method)
        for k in KS:
            frames = {"val": cache_val.predict(val_pairs, k, beta),
                      "test": cache_test.predict(pairs, k, beta),
                      "extended": cache_ext.predict(extended, k, beta)}
            test_preds[(method, k)] = frames["test"]
            row = {"method": method, "beta": beta_label(beta), "k": k}
            for split, frame in frames.items():
                res = evaluate(frame)
                for key in ("mae", "rmse", "coverage", "n_predicted", "n_requested"):
                    row[f"{split}_{key}"] = res[key]
                predicted = frame[frame["pred"].notna()]
                row[f"{split}_mean_n_used"] = float(predicted["n_used"].mean())
                row[f"{split}_pct_n_used_below_k"] = float(100 * (predicted["n_used"] < k).mean())
            rows.append(row)
            err = (frames["test"]["pred"] - frames["test"]["rating"]).abs()
            for user_id, mae in err.groupby(frames["test"]["user_id"]).mean().items():
                per_user.append({"method": method, "k": k, "user_id": user_id, "mae": mae})
            print(method, k, f"val_mae={row['val_mae']:.4f} test_mae={row['test_mae']:.4f} "
                             f"n_used={row['test_mean_n_used']:.2f}")
    table = pd.DataFrame(rows)
    save_csv(table, CASE3_DIR / "metrics_by_k.csv")

    commons = []
    for method in METHODS:
        res = compare({str(k): test_preds[(method, k)] for k in KS}).rename(columns={"method": "k"})
        res.insert(0, "method", method)
        commons.append(res)
    save_csv(pd.concat(commons), CASE3_DIR / "test_common_subset_by_k.csv")

    # Users whose MAE gets worse as k grows
    wide = pd.DataFrame(per_user).pivot_table(index=["method", "user_id"], columns="k", values="mae")
    wide.columns = [f"mae_k{k}" for k in wide.columns]
    wide = wide.reset_index()
    cols = [f"mae_k{k}" for k in KS]
    wide["worse_at_largest_k"] = wide[cols[-1]] > wide[cols[0]] + 1e-9
    steps = np.diff(wide[cols].to_numpy(), axis=1)
    wide["never_improves_with_k"] = (steps >= -1e-9).all(axis=1) & wide["worse_at_largest_k"]
    wide["increase"] = wide[cols[-1]] - wide[cols[0]]
    save_csv(wide, CASE3_DIR / "per_user_mae_by_k.csv")
    worse = wide[wide["worse_at_largest_k"]].sort_values(["method", "increase"], ascending=[True, False])
    save_csv(worse, CASE3_DIR / "users_worse_with_larger_k.csv")
    worse_summary = wide.groupby("method", sort=False).agg(
        users=("user_id", "size"), worse=("worse_at_largest_k", "sum"),
        monotonically_worse=("never_improves_with_k", "sum")).reset_index()
    save_csv(worse_summary, CASE3_DIR / "users_worse_summary.csv")

    # Recommendation and final configuration, from validation only
    config = {}
    for method in METHODS:
        part = table[table["method"] == method]
        winner = part.sort_values(["val_mae", "k"]).iloc[0]
        config[method] = {"beta": best_beta[method], "k": int(winner["k"]),
                          "val_mae": float(winner["val_mae"]),
                          "val_rmse": float(winner["val_rmse"]),
                          "val_coverage": float(winner["val_coverage"])}
    best_method = min(config, key=lambda m: config[m]["val_mae"])
    config["best_method_on_validation"] = best_method
    save_json(config, BEST_CONFIG)
    save_csv(compare({m: test_preds[(m, config[m]["k"])] for m in METHODS}),
             CASE3_DIR / "test_final_config_across_methods.csv")
    make_plots(table)
    print(worse_summary.to_string(index=False))
    print(config)


if __name__ == "__main__":
    main()
