# Author: Ali Abdelhameed Abdo | ID: 223105892 | AIE425 Assignment 1 (Track A)
"""Section 1 Part 1: rating distribution and user behavior (tasks 1-8, Q1.1-Q1.3).

Uses the full cleaned MovieLens 1M data for the dataset statistics (Part 1 describes the
dataset itself); only Q1.3's out-of-sample check uses the official train/test split.
Similarity functions of Track C's cf_engine are reused for the Task 8 / Q1.2 demonstrations.
numpy matrix products are used only as a fast way to count co-ratings for descriptive
statistics (no CF prediction is produced here). Seed 425.
"""
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.cf_engine import mean_centered_cosine, pearson, raw_cosine
from utils.config import DATA_DIR, RESULTS, SEED, load_json, save_csv, save_json
from utils.prepare_data import load_and_clean

OUT = RESULTS / "section1_part1"
MOVIES = ROOT / "dataset" / "movies.dat"
CAT_Z = 0.5          # strict / generous cut-off in standard deviations of the user means
MEAN_TOL = 0.01      # "nearly identical" average rating (Task 8)
MIN_N_TRIPLE = 50    # users in Task 8 need a real history
BLOCK = 500


def fisher_ci(r, n):
    z, se = math.atanh(r), 1 / math.sqrt(n - 3)
    return math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)


def pearson_manual(x, y):
    mx, my = x.mean(), y.mean()
    return float(((x - mx) * (y - my)).sum() / math.sqrt(((x - mx) ** 2).sum() * ((y - my) ** 2).sum()))


def spearman_manual(x, y):
    return pearson_manual(pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy())


def pair_pearson_blocks(R, M, rows, min_co):
    """Pearson over co-rated items between users `rows` and all users (matrix products)."""
    R2 = R * R
    n = M[rows] @ M.T
    sx, sy = R[rows] @ M.T, M[rows] @ R.T
    sxy = R[rows] @ R.T
    sxx, syy = R2[rows] @ M.T, M[rows] @ R2.T
    num = n * sxy - sx * sy
    den = np.sqrt(np.maximum(n * sxx - sx ** 2, 0) * np.maximum(n * syy - sy ** 2, 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where((den > 1e-9) & (n >= min_co), num / den, np.nan)
    return r, n


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, _ = load_and_clean()
    profile = load_json(DATA_DIR / "dataset_profile.json")
    m, n_items, n_r = df["user_id"].nunique(), df["item_id"].nunique(), len(df)
    answers = {"users": m, "items": n_items, "ratings": n_r}

    # ------------------------------------------------ Task 1: counts, means, distribution
    users = df.groupby("user_id")["rating"].agg(n_ratings="size", mean_rating="mean",
                                                 std_rating=lambda s: s.std(ddof=0)).reset_index()
    movies = pd.read_csv(MOVIES, sep="::", engine="python", names=["item_id", "title", "genres"],
                         encoding="latin-1")
    items = df.groupby("item_id")["rating"].agg(n_ratings="size", mean_rating="mean",
                                                 std_rating=lambda s: s.std(ddof=0)).reset_index()
    items = items.merge(movies[["item_id", "title"]], on="item_id", how="left")
    dist = df["rating"].value_counts().sort_index()
    dist_df = pd.DataFrame({"rating": dist.index.astype(int), "count": dist.values,
                            "percent": 100 * dist.values / n_r})
    save_csv(users, OUT / "user_statistics.csv")
    save_csv(items, OUT / "item_statistics.csv")
    save_csv(dist_df, OUT / "rating_distribution.csv")
    describe = pd.DataFrame({"ratings_per_user": users["n_ratings"].describe(),
                             "ratings_per_item": items["n_ratings"].describe(),
                             "user_mean_rating": users["mean_rating"].describe(),
                             "item_mean_rating": items["mean_rating"].describe()})
    save_csv(describe.reset_index().rename(columns={"index": "statistic"}), OUT / "summary_statistics.csv")
    answers["global_mean"] = float(df["rating"].mean())
    answers["global_std"] = float(df["rating"].std(ddof=0))
    answers["user_count_stats"] = {k: float(v) for k, v in users["n_ratings"].describe().items()}
    answers["item_count_stats"] = {k: float(v) for k, v in items["n_ratings"].describe().items()}
    answers["items_with_fewer_than_20_ratings_pct"] = float(100 * (items["n_ratings"] < 20).mean())

    # ------------------------------------------------ Task 2: density and sparsity
    density = 100 * n_r / (m * n_items)
    sparsity = 100 * (1 - n_r / (m * n_items))
    assert abs(density - profile["density_percent"]) < 1e-9, "disagrees with Track C's profile"
    answers.update({"density_percent": density, "sparsity_percent": sparsity,
                    "density_plus_sparsity": density + sparsity, "possible_ratings": m * n_items})

    # ------------------------------------------------ Task 3: shape of the distribution
    p = dist.values / n_r
    values = dist.index.to_numpy(float)
    mu, sd = df["rating"].mean(), df["rating"].std(ddof=0)
    skew = float((((df["rating"] - mu) / sd) ** 3).mean())
    mode = int(dist.idxmax())
    j_shaped = mode == 5 and all(np.diff(p) > 0)
    u_shaped = p[0] > p[1] and p[4] > p[3] and p[2] < min(p[0], p[4])
    answers["shape"] = {"mode": mode, "skewness": skew, "share_4_5_percent": float(100 * (p[3] + p[4])),
                        "share_1_2_percent": float(100 * (p[0] + p[1])),
                        "share_5_percent": float(100 * p[4]), "share_4_percent": float(100 * p[3]),
                        "share_3_percent": float(100 * p[2]), "is_j_shaped": bool(j_shaped),
                        "is_u_shaped": bool(u_shaped),
                        "verdict": "J-shaped" if j_shaped else "U-shaped" if u_shaped else
                        "unimodal, left-skewed (mode 4), neither J- nor U-shaped"}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(dist_df["rating"], dist_df["count"], color="#0072B2")
    for b, pct in zip(bars, dist_df["percent"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{pct:.1f}%", ha="center", va="bottom")
    ax.set_title("Global rating frequency distribution (MovieLens 1M)")
    ax.set_xlabel("Rating value")
    ax.set_ylabel("Number of ratings")
    ax.set_ylim(0, dist.max() * 1.12)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "rating_distribution.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(users["n_ratings"], bins=np.logspace(np.log10(20), np.log10(users["n_ratings"].max()), 40),
                 color="#009E73")
    axes[0].set_xscale("log")
    axes[0].set_title("Ratings per user")
    axes[0].set_xlabel("Number of ratings (log scale)")
    axes[0].set_ylabel("Number of users")
    axes[1].hist(items["n_ratings"], bins=np.logspace(0, np.log10(items["n_ratings"].max()), 40),
                 color="#D55E00")
    axes[1].set_xscale("log")
    axes[1].set_title("Ratings per item")
    axes[1].set_xlabel("Number of ratings (log scale)")
    axes[1].set_ylabel("Number of items")
    for a in axes:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "activity_distributions.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------ Task 4: top 10% most rated items
    n_top = math.ceil(0.10 * n_items)
    ranked = items.sort_values(["n_ratings", "item_id"], ascending=[False, True]).reset_index(drop=True)
    top = ranked.head(n_top)
    share = 100 * top["n_ratings"].sum() / n_r
    save_csv(top, OUT / "top10pct_items.csv")
    cum = 100 * ranked["n_ratings"].cumsum() / n_r
    answers["top10pct"] = {"n_items": n_top, "share_of_ratings_percent": float(share),
                           "min_ratings_in_top": int(top["n_ratings"].min()),
                           "bottom50pct_items_share_percent": float(100 * ranked["n_ratings"].tail(n_items // 2).sum() / n_r),
                           "top_5_titles": top["title"].head(5).tolist()}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    x = 100 * (np.arange(n_items) + 1) / n_items
    ax.plot(x, cum, color="#0072B2", label="Cumulative share of ratings")
    ax.plot([0, 100], [0, 100], "--", color="grey", label="Equal popularity")
    ax.axvline(10, color="#D55E00", linestyle=":", label=f"Top 10% = {share:.1f}% of ratings")
    ax.set_title("Popularity concentration: items ranked by number of ratings")
    ax.set_xlabel("Items ranked by popularity (%)")
    ax.set_ylabel("Cumulative share of all ratings (%)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "popularity_concentration.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------ Tasks 5-6: user categories
    mu_u, sd_u = users["mean_rating"].mean(), users["mean_rating"].std(ddof=0)
    lo, hi = mu_u - CAT_Z * sd_u, mu_u + CAT_Z * sd_u
    users["category"] = np.where(users["mean_rating"] < lo, "strict",
                                 np.where(users["mean_rating"] > hi, "generous", "moderate"))
    cats = users.groupby("category").agg(
        users=("user_id", "size"), mean_of_user_means=("mean_rating", "mean"),
        mean_ratings_per_user=("n_ratings", "mean"), median_ratings_per_user=("n_ratings", "median"),
        total_ratings=("n_ratings", "sum")).reindex(["strict", "moderate", "generous"])
    cats["user_percent"] = 100 * cats["users"] / m
    cats["rating_activity_share_percent"] = 100 * cats["total_ratings"] / n_r
    save_csv(cats.reset_index(), OUT / "user_categories.csv")
    save_csv(users, OUT / "user_statistics.csv")
    answers["categories"] = {"criterion": f"strict if mean < {lo:.4f}; generous if mean > {hi:.4f}; "
                             f"else moderate (mean of user means {mu_u:.4f} +/- {CAT_Z} x sd {sd_u:.4f})",
                             "lower_cut": float(lo), "upper_cut": float(hi),
                             "mean_of_user_means": float(mu_u), "sd_of_user_means": float(sd_u),
                             "table": cats.round(4).reset_index().to_dict(orient="records")}
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(users["mean_rating"], bins=40, color="#999999")
    ax.axvline(lo, color="#D55E00", linestyle="--", label=f"strict < {lo:.2f}")
    ax.axvline(hi, color="#009E73", linestyle="--", label=f"generous > {hi:.2f}")
    ax.set_title("Distribution of user average ratings and category cut-offs")
    ax.set_xlabel("User average rating")
    ax.set_ylabel("Number of users")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "user_mean_distribution.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------ Task 7: activity versus average rating
    nn, mm = users["n_ratings"].to_numpy(float), users["mean_rating"].to_numpy()
    r_p, r_s, r_l = pearson_manual(nn, mm), spearman_manual(nn, mm), pearson_manual(np.log(nn), mm)
    users["activity_quintile"] = pd.qcut(users["n_ratings"].rank(method="first"), 5,
                                         labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"])
    quint = users.groupby("activity_quintile", observed=True).agg(
        users=("user_id", "size"), min_n=("n_ratings", "min"), max_n=("n_ratings", "max"),
        mean_of_user_means=("mean_rating", "mean"), share_strict=("category", lambda s: (s == "strict").mean()),
        share_generous=("category", lambda s: (s == "generous").mean())).reset_index()
    save_csv(quint, OUT / "activity_vs_mean_quintiles.csv")
    answers["activity_vs_mean"] = {
        "pearson_n_vs_mean": r_p, "pearson_ci95": fisher_ci(r_p, m),
        "spearman_n_vs_mean": r_s, "spearman_ci95": fisher_ci(r_s, m),
        "pearson_log_n_vs_mean": r_l,
        "slope_mean_per_log10_n": float(np.polyfit(np.log10(nn), mm, 1)[0]),
        "lowest_quintile_mean": float(quint["mean_of_user_means"].iloc[0]),
        "highest_quintile_mean": float(quint["mean_of_user_means"].iloc[-1])}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.scatter(nn, mm, s=6, alpha=0.35, color="#0072B2")
    coef = np.polyfit(np.log10(nn), mm, 1)
    xs = np.logspace(np.log10(nn.min()), np.log10(nn.max()), 100)
    ax.plot(xs, coef[0] * np.log10(xs) + coef[1], color="#D55E00",
            label=f"Trend (Spearman rho = {r_s:.3f})")
    ax.set_xscale("log")
    ax.set_title("Number of ratings versus average rating per user")
    ax.set_xlabel("Number of ratings by the user (log scale)")
    ax.set_ylabel("User average rating")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "activity_vs_mean_scatter.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------ Task 8: same average, different histories
    hist = np.zeros((m, 5))
    uidx = df["user_id"].to_numpy() - 1
    np.add.at(hist, (uidx, df["rating"].to_numpy().astype(int) - 1), 1)
    prop = hist / hist.sum(axis=1, keepdims=True)
    order = np.argsort(mm)
    best = None
    for pos in range(m):
        i = order[pos]
        if nn[i] < MIN_N_TRIPLE:
            continue
        window = [j for j in order[pos:] if mm[j] - mm[i] <= MEAN_TOL and nn[j] >= MIN_N_TRIPLE]
        if len(window) < 3:
            continue
        P = prop[window]
        D = 0.5 * np.abs(P[:, None, :] - P[None, :, :]).sum(axis=2)       # total-variation distance
        a, b = np.unravel_index(np.argmax(D), D.shape)
        c = int(np.argmax(np.minimum(D[a], D[b])))
        score = min(D[a, b], D[a, c], D[b, c])
        if best is None or score > best[0]:
            best = (score, [window[a], window[b], window[c]])
    score, trio = best
    ratings_of = {u: {} for u in trio}
    for u in trio:
        sub = df[df["user_id"] == u + 1]
        ratings_of[u] = dict(zip(sub["item_id"] - 1, sub["rating"].astype(float)))
    rows = [{"user_id": u + 1, "n_ratings": int(nn[u]), "mean_rating": float(mm[u]),
             "std_rating": float(users["std_rating"].iloc[u]),
             **{f"pct_{k + 1}_star": float(100 * prop[u, k]) for k in range(5)}} for u in trio]
    save_csv(pd.DataFrame(rows), OUT / "task8_three_users.csv")
    pair_rows = []
    for ia in range(3):
        for ib in range(ia + 1, 3):
            u, v = trio[ia], trio[ib]
            rc, nco = raw_cosine(ratings_of[u], ratings_of[v])
            mc, _ = mean_centered_cosine(ratings_of[u], ratings_of[v], mm[u], mm[v])
            pe, _ = pearson(ratings_of[u], ratings_of[v])
            pair_rows.append({"user_a": u + 1, "user_b": v + 1, "histogram_TV_distance": float(0.5 * np.abs(prop[u] - prop[v]).sum()),
                              "n_co_rated": nco, "raw_cosine": rc, "mean_centered_cosine": mc, "pearson": pe})
    save_csv(pd.DataFrame(pair_rows), OUT / "task8_pairwise_similarity.csv")
    answers["task8"] = {"min_pairwise_TV_distance": float(score), "users": rows, "pairs": pair_rows}
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    width = 0.26
    for k, u in enumerate(trio):
        ax.bar(np.arange(1, 6) + (k - 1) * width, 100 * prop[u], width,
               label=f"User {u + 1} (mean {mm[u]:.3f}, n={int(nn[u])})")
    ax.set_title("Three users with the same average rating but different rating histories")
    ax.set_xlabel("Rating value")
    ax.set_ylabel("Share of the user's ratings (%)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "task8_three_users.png", dpi=200)
    plt.close(fig)

    # ------------------------------------------------ Q1.1 evidence: do users share preferences?
    R = np.zeros((m, int(df["item_id"].max())), dtype=np.float32)
    R[uidx, df["item_id"].to_numpy() - 1] = df["rating"].to_numpy(np.float32)
    M = (R > 0).astype(np.float32)
    sample = np.sort(np.random.default_rng(SEED).choice(m, 300, replace=False))
    r, nco = pair_pearson_blocks(R, M, sample, 10)
    for k, u in enumerate(sample):
        r[k, u] = np.nan
    vals = r[~np.isnan(r)]
    modal = hist.argmax(axis=1) + 1
    answers["q11"] = {
        "sampled_users": 300, "pairs_with_10_or_more_corated": int(vals.size),
        "mean_pearson": float(vals.mean()), "share_negative": float((vals < 0).mean()),
        "share_abs_below_0.2": float((np.abs(vals) < 0.2).mean()),
        "share_above_0.5": float((vals > 0.5).mean()),
        "users_whose_modal_rating_is": {str(k): float(100 * (modal == k).mean()) for k in range(1, 6)},
        "share_users_with_5star_pct_above_global_5star_pct": float((prop[:, 4] > p[4]).mean()),
        "user_mean_5th_95th_percentile": [float(np.percentile(mm, 5)), float(np.percentile(mm, 95))],
        "user_std_mean": float(users["std_rating"].mean())}

    # ------------------------------------------------ Q1.2 evidence: same mean, opposite taste
    toy = {"A": [5, 4, 2, 1], "B": [1, 2, 4, 5]}
    ua, ub = dict(enumerate(map(float, toy["A"]))), dict(enumerate(map(float, toy["B"])))
    answers["q12_toy"] = {"A": toy["A"], "B": toy["B"], "mean_A": 3.0, "mean_B": 3.0,
                          "raw_cosine": raw_cosine(ua, ub)[0], "mean_centered_cosine": mean_centered_cosine(ua, ub, 3.0, 3.0)[0],
                          "pearson": pearson(ua, ub)[0]}
    best_pair = None
    for start in range(0, m, BLOCK):
        rows_ = np.arange(start, min(start + BLOCK, m))
        r_b, n_b = pair_pearson_blocks(R, M, rows_, 30)
        gap = np.abs(mm[rows_][:, None] - mm[None, :])
        ok = (gap < 0.05) & ~np.isnan(r_b)
        ok[np.arange(len(rows_)), rows_] = False
        if ok.any():
            masked = np.where(ok, r_b, np.inf)
            k, v = np.unravel_index(np.argmin(masked), masked.shape)
            if best_pair is None or masked[k, v] < best_pair[0]:
                best_pair = (float(masked[k, v]), int(rows_[k]), int(v))
    _, ua_i, ub_i = best_pair
    da = dict(zip(df.loc[df["user_id"] == ua_i + 1, "item_id"] - 1, df.loc[df["user_id"] == ua_i + 1, "rating"].astype(float)))
    db = dict(zip(df.loc[df["user_id"] == ub_i + 1, "item_id"] - 1, df.loc[df["user_id"] == ub_i + 1, "rating"].astype(float)))
    rc, nco_ = raw_cosine(da, db)
    answers["q12_real"] = {"user_a": ua_i + 1, "user_b": ub_i + 1, "mean_a": float(mm[ua_i]), "mean_b": float(mm[ub_i]),
                           "n_co_rated": nco_, "raw_cosine": rc,
                           "mean_centered_cosine": mean_centered_cosine(da, db, mm[ua_i], mm[ub_i])[0],
                           "pearson": pearson(da, db)[0]}

    # ------------------------------------------------ Q1.3 evidence: 5.0 from 2 users vs 4.3 from 500
    all_ratings = df.merge(items[["item_id", "mean_rating"]].rename(columns={"mean_rating": "mean_rating_item"}),
                           on="item_id")
    within = float(((all_ratings["rating"] - all_ratings["mean_rating_item"]) ** 2).sum() /
                   (n_r - n_items))                                   # pooled within-item variance
    big = items[items["n_ratings"] >= 50]
    between = float(big["mean_rating"].var(ddof=0) - (within / big["n_ratings"]).mean())
    prior_strength = within / between
    gmean = float(items["mean_rating"].mean())

    def shrunk(n, m_):
        return (prior_strength * gmean + n * m_) / (prior_strength + n)

    few = items[(items["n_ratings"] <= 3) & (items["mean_rating"] == 5.0)].sort_values("n_ratings")
    pool = items[(items["n_ratings"] >= 500)].copy()
    pool["gap"] = (pool["mean_rating"] - 4.3).abs()
    big_ex = pool.sort_values("gap").iloc[0]
    train, test = pd.read_csv(DATA_DIR / "train.csv"), pd.read_csv(DATA_DIR / "test.csv")
    tr = train.groupby("item_id")["rating"].agg(["size", "mean"])
    te_all = test.merge(tr, left_on="item_id", right_index=True)
    def holdout(mask):
        sel = te_all[mask(te_all)]
        return {"n_test_ratings": int(len(sel)), "mean_test_rating": float(sel["rating"].mean()) if len(sel) else None}
    answers["q13"] = {
        "within_item_variance": within, "between_item_variance": between,
        "prior_strength_C": prior_strength, "global_item_mean": gmean,
        "items_with_mean_5_and_at_most_3_ratings": int(len(few)),
        "items_with_mean_5_and_exactly_2_ratings": int((few["n_ratings"] == 2).sum()),
        "ci_two_users_5.0": [5 - 1.96 * math.sqrt(within / 2), 5.0],
        "shrunk_two_users_5.0": shrunk(2, 5.0),
        "example_big_item": {"title": str(big_ex["title"]), "n": int(big_ex["n_ratings"]), "mean": float(big_ex["mean_rating"]),
                             "ci95": [float(big_ex["mean_rating"] - 1.96 * math.sqrt(within / big_ex["n_ratings"])),
                                      float(big_ex["mean_rating"] + 1.96 * math.sqrt(within / big_ex["n_ratings"]))],
                             "shrunk": float(shrunk(big_ex["n_ratings"], big_ex["mean_rating"]))},
        "holdout_items_train_n_le3_mean5": holdout(lambda d: (d["size"] <= 3) & (d["mean"] == 5.0)),
        "holdout_items_train_n_le5_mean_ge4.5": holdout(lambda d: (d["size"] <= 5) & (d["mean"] >= 4.5)),
        "holdout_items_train_n_ge500_mean_4.2_4.4": holdout(lambda d: (d["size"] >= 500) & d["mean"].between(4.2, 4.4))}
    answers["q13"]["n_items_train_n_le5_mean_ge4.5"] = int(((tr["size"] <= 5) & (tr["mean"] >= 4.5)).sum())
    save_csv(few.head(50), OUT / "q13_items_mean5_few_ratings.csv")

    save_json(answers, OUT / "part1_answers.json")
    print(pd.Series({k: v for k, v in answers.items() if not isinstance(v, (dict, list))}).to_string())
    for key in ("shape", "top10pct", "activity_vs_mean", "q11", "q12_toy", "q12_real", "q13"):
        print(key, answers[key])
    print(cats.round(3).to_string())
    print(pd.DataFrame(rows).round(3).to_string(), "\n", pd.DataFrame(pair_rows).round(3).to_string())


if __name__ == "__main__":
    main()
