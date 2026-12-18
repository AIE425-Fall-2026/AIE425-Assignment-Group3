# Author: Amr Ussama Nour-eldin Mohamed | ID: 223105975 | AIE425 Assignment 1 (Track B)
"""Section 1 Part 2: co-rating evidence and similarity reliability (Q1.4 - Q1.6).

Uses the shared split and engine (utils/prepare_data.py, utils/cf_engine.py).
Raw cosine is computed on co-rated items only, exactly as in Section 2.
Co-rating counts and Jaccard use the training set only.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.cf_engine import load_split
from utils.trackb_compat import CFEngine   # adapter: Track C's engine plus sparse matrices
from utils.config import MIN_CO, RESULTS, save_csv, save_json

OUT = RESULTS / "section1_part2"
LOW_MAX = 5            # low overlap: 2..5 co-rated items
HIGH_MIN = 50          # high overlap: at least 50 co-rated items (pair selection, plots)
Q15_LOW_MAX, Q15_HIGH_MIN, Q15_TOP = 5, 30, 10   # Q1.5 experiment (3 vs 30 ratings, rounded)
N_PAIRS = 5
RMSD_MAX, JACCARD_MAX, AGREE_MIN_CO = 0.5, 0.05, 5
TOP_FRACTION = 0.10    # "high" cosine / Jaccard = top 10% of defined pairs


def cosine_of(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(a @ b / np.sqrt((a @ a) * (b @ b)))


def corated(engine, u, v):
    """Item ids and the two users' ratings on their co-rated items (0-based users)."""
    ru, rv = engine.R[u], engine.R[v]
    common = np.intersect1d(ru.indices, rv.indices)
    return (common + 1,
            np.asarray(ru[:, common].todense()).ravel(),
            np.asarray(rv[:, common].todense()).ravel())


def build_pair_table(engine, targets):
    tu = targets - 1
    sim, n = engine.similarities(tu, "raw_cosine")
    n = n.astype(np.int64)
    rows = []
    cnt = engine.count
    for i, u in enumerate(tu):
        n[i, u] = 0                                   # a user is not their own neighbor
        cand = np.flatnonzero(n[i] >= 1)              # eligible: at least one co-rated item
        nco = n[i, cand]
        rows.append(pd.DataFrame({
            "target": u + 1, "candidate": cand + 1, "n_co": nco,
            "cosine": sim[i, cand],                    # NaN when n_co < MIN_CO
            "jaccard": nco / (cnt[u] + cnt[cand] - nco),
            "n_target": int(cnt[u]), "n_candidate": cnt[cand].astype(int)}))
    pairs = pd.concat(rows, ignore_index=True)

    # Root-mean-square rating difference on co-rated items, from sparse sums only.
    sxy = (engine.R[tu] @ engine.R.T).toarray()
    sxx = (engine.R2[tu] @ engine.M.T).toarray()
    syy = (engine.M[tu] @ engine.R2.T).toarray()
    index = {int(u): i for i, u in enumerate(tu)}
    r = np.array([index[t - 1] for t in pairs["target"]])
    c = pairs["candidate"].to_numpy() - 1
    msd = (sxx[r, c] + syy[r, c] - 2 * sxy[r, c]) / pairs["n_co"].to_numpy()
    pairs["rmsd_co"] = np.sqrt(np.maximum(msd, 0))
    return pairs


def pick(pairs, mask, n_pairs):
    """Best pair per target (cosine, then fewer co-rated items, then ids); top n_pairs targets."""
    sub = pairs[mask].copy()
    sub["cos_r"] = sub["cosine"].round(10)
    sub = sub.sort_values(["cos_r", "n_co", "target", "candidate"],
                          ascending=[False, True, True, True])
    return sub.drop_duplicates("target").head(n_pairs).drop(columns="cos_r")


def describe_pairs(engine, chosen, label):
    out = []
    for row in chosen.to_dict("records"):
        items, a, b = corated(engine, int(row["target"]) - 1, int(row["candidate"]) - 1)
        shown = slice(0, 8)
        out.append({"group": label, **row,
                    "co_rated_items": " ".join(map(str, items[shown])) + (" ..." if len(items) > 8 else ""),
                    "target_ratings": " ".join(f"{x:g}" for x in a[shown]) + (" ..." if len(items) > 8 else ""),
                    "candidate_ratings": " ".join(f"{x:g}" for x in b[shown]) + (" ..." if len(items) > 8 else "")})
    return pd.DataFrame(out)


def overlap_statistics(pairs):
    per_target = pairs.groupby("target")["n_co"].agg(
        eligible_candidates="size", mean_n_co="mean", median_n_co="median",
        min_n_co="min", max_n_co="max").reset_index()
    per_target["share_n_co_1"] = pairs.groupby("target")["n_co"].apply(lambda s: (s == 1).mean()).to_numpy()
    per_target["share_n_co_le5"] = pairs.groupby("target")["n_co"].apply(lambda s: (s <= 5).mean()).to_numpy()
    per_target["share_n_co_ge30"] = pairs.groupby("target")["n_co"].apply(lambda s: (s >= 30).mean()).to_numpy()
    q = pairs["n_co"].quantile([0.5, 0.75, 0.9, 0.99]).to_dict()
    overall = {"eligible_pairs": int(len(pairs)),
               "pairs_n_co_1": int((pairs["n_co"] == 1).sum()),
               "pairs_n_co_2_to_5": int(pairs["n_co"].between(2, 5).sum()),
               "pairs_n_co_ge30": int((pairs["n_co"] >= 30).sum()),
               "pairs_n_co_ge50": int((pairs["n_co"] >= 50).sum()),
               "share_n_co_le5_percent": float(100 * (pairs["n_co"] <= 5).mean()),
               "n_co_percentiles": {f"p{int(100 * k)}": float(v) for k, v in q.items()},
               "mean_n_co": float(pairs["n_co"].mean()), "max_n_co": int(pairs["n_co"].max())}
    return per_target, overall


def cosine_vs_jaccard(defined):
    spearman = float(defined[["cosine", "jaccard"]].corr(method="spearman").iloc[0, 1])
    pearson = float(defined[["cosine", "jaccard"]].corr().iloc[0, 1])
    cos_cut = float(defined["cosine"].quantile(1 - TOP_FRACTION))
    jac_cut = float(defined["jaccard"].quantile(1 - TOP_FRACTION))
    hc, hj = defined["cosine"] >= cos_cut, defined["jaccard"] >= jac_cut
    table = pd.crosstab(hc.rename("high_cosine"), hj.rename("high_jaccard"))
    both = int((hc & hj).sum())
    return {"spearman": spearman, "pearson": pearson, "cosine_cut_top10pct": cos_cut,
            "jaccard_cut_top10pct": jac_cut, "n_high_cosine": int(hc.sum()),
            "n_high_jaccard": int(hj.sum()), "n_both": both,
            "share_of_high_cosine_also_high_jaccard": both / max(int(hc.sum()), 1),
            "expected_share_if_independent": TOP_FRACTION,
            "cosine_ge_0.99_and_jaccard_le_0.02": int(((defined["cosine"] >= 0.99) &
                                                       (defined["jaccard"] <= 0.02)).sum()),
            "cosine_ge_0.99_total": int((defined["cosine"] >= 0.99).sum())}, table


def reliability_experiment(engine, pairs, test):
    """Q1.5: low-overlap vs high-overlap top-10 raw-cosine neighbors predicting held-out ratings.

    A neighbor's own rating is used as the prediction; MAE is taken over (target, item, neighbor)
    triples where the neighbor rated the item in training."""
    rows = []
    for target, grp in pairs[pairs["cosine"].notna()].groupby("target"):
        groups = {"low overlap (2-5 co-rated)": grp[grp["n_co"].between(2, Q15_LOW_MAX)],
                  "high overlap (>=30 co-rated)": grp[grp["n_co"] >= Q15_HIGH_MIN]}
        if len(groups["high overlap (>=30 co-rated)"]) < Q15_TOP:
            continue                                   # not enough high-overlap candidates
        held = test[test["user_id"] == target]
        items = held["item_id"].to_numpy() - 1
        actual = held["rating"].to_numpy(float)
        for name, g in groups.items():
            g = g.assign(cos_r=g["cosine"].round(10)).sort_values(
                ["cos_r", "n_co", "candidate"], ascending=[False, False, True]).head(Q15_TOP)
            R = engine.R[g["candidate"].to_numpy() - 1][:, items].toarray()
            rated = R > 0
            err = np.abs(R - actual[None, :])[rated]
            rows.append({"target": target, "group": name, "n_neighbors": len(g),
                         "mean_cosine": g["cosine"].mean(), "mean_n_co": g["n_co"].mean(),
                         "n_triples": int(rated.sum()),
                         "mae": float(err.mean()) if len(err) else np.nan})
    return pd.DataFrame(rows)


def cumulative_cosine(engine, target, candidate):
    items, a, b = corated(engine, target - 1, candidate - 1)
    return pd.DataFrame({"n_co_used": np.arange(2, len(items) + 1),
                         "added_item": items[1:], "target_rating": a[1:], "candidate_rating": b[1:],
                         "cosine": [cosine_of(a[:k], b[:k]) for k in range(2, len(items) + 1)]})


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = load_split("train")
    test = load_split("test")
    targets = load_split("target_users")["user_id"].to_numpy()
    engine = CFEngine(train)

    pairs = build_pair_table(engine, targets)
    save_csv(pairs, OUT / "co_rating_pairs_all_targets.csv")
    per_target, overall = overlap_statistics(pairs)
    save_csv(per_target, OUT / "co_rating_summary_per_target.csv")
    defined = pairs[pairs["cosine"].notna()]
    overall["defined_cosine_pairs"] = int(len(defined))
    overall["min_co_rated_for_similarity"] = MIN_CO

    # Tasks 2-4: low-overlap / high-cosine and high-overlap pairs, with Jaccard
    low = pick(pairs, pairs["n_co"].between(2, LOW_MAX), N_PAIRS)
    high = pick(pairs, pairs["n_co"] >= HIGH_MIN, N_PAIRS)
    selected = pd.concat([describe_pairs(engine, low, f"low overlap (2-{LOW_MAX} co-rated)"),
                          describe_pairs(engine, high, f"high overlap (>={HIGH_MIN} co-rated)")],
                         ignore_index=True)
    save_csv(selected, OUT / "selected_pairs.csv")

    # Task 6: cosine versus Jaccard
    cj, table = cosine_vs_jaccard(defined)
    save_csv(table.reset_index(), OUT / "cosine_jaccard_contingency.csv")

    # Task 7: high agreement on common items, low overlap relative to complete histories
    agree = defined[(defined["n_co"] >= AGREE_MIN_CO) & (defined["rmsd_co"] <= RMSD_MAX) &
                    (defined["jaccard"] <= JACCARD_MAX)]
    agree = agree.sort_values(["rmsd_co", "jaccard", "target", "candidate"])
    save_csv(agree.head(25), OUT / "high_agreement_low_overlap.csv")
    cj["high_agreement_low_overlap_cases"] = int(len(agree))
    cj["high_agreement_definition"] = (f"n_co >= {AGREE_MIN_CO}, RMSD on co-rated items <= {RMSD_MAX}, "
                                       f"Jaccard <= {JACCARD_MAX}")

    # Q1.4: constructed example and empirical evidence
    shared_u, shared_v = [4.0, 2.0], [4.0, 2.0]
    size_u = size_v = 50
    q14 = {"constructed": {"co_rated_ratings_u": shared_u, "co_rated_ratings_v": shared_v,
                           "n_items_u": size_u, "n_items_v": size_v, "co_rated": 2,
                           "cosine": cosine_of(shared_u, shared_v),
                           "jaccard": 2 / (size_u + size_v - 2)},
           "data_pairs_cosine_1_jaccard_le_0.05": int(((defined["cosine"] > 1 - 1e-12) &
                                                       (defined["jaccard"] <= 0.05)).sum()),
           "data_pairs_cosine_1": int((defined["cosine"] > 1 - 1e-12).sum()),
           "selected_low_overlap_pairs": selected[selected["group"].str.startswith("low")][
               ["target", "candidate", "n_co", "cosine", "jaccard"]].to_dict("records")}

    # Q1.5: reliability of low- versus high-overlap neighbors
    rel = reliability_experiment(engine, pairs, test)
    save_csv(rel, OUT / "q15_reliability_per_target.csv")
    wide = rel.pivot(index="target", columns="group", values="mae")
    low_c, high_c = "low overlap (2-5 co-rated)", "high overlap (>=30 co-rated)"
    q15 = {"targets_included": int(len(wide)), "targets_total": int(len(targets)),
           "mean_mae_low_overlap": float(wide[low_c].mean()),
           "mean_mae_high_overlap": float(wide[high_c].mean()),
           "targets_where_high_overlap_better": int((wide[high_c] < wide[low_c]).sum()),
           "mean_cosine_low_overlap": float(rel[rel["group"] == low_c]["mean_cosine"].mean()),
           "mean_cosine_high_overlap": float(rel[rel["group"] == high_c]["mean_cosine"].mean())}

    # Q1.6: more co-rated items need not raise cosine
    bins = [1, 2, 5, 10, 20, 50, 100, 10 ** 6]
    labels = ["2", "3-5", "6-10", "11-20", "21-50", "51-100", ">100"]
    defined = defined.assign(overlap_bin=pd.cut(defined["n_co"], bins=bins, labels=labels, right=True))
    binned = defined.groupby("overlap_bin", observed=True)["cosine"].agg(
        pairs="size", mean="mean", median="median", std="std").reset_index()
    save_csv(binned, OUT / "cosine_by_overlap_bin.csv")
    spearman_n = float(defined[["n_co", "cosine"]].corr(method="spearman").iloc[0, 1])
    high_pair = selected[selected["group"].str.startswith("high")].iloc[0]
    cum = cumulative_cosine(engine, int(high_pair["target"]), int(high_pair["candidate"]))
    save_csv(cum, OUT / "q16_cumulative_cosine_real_pair.csv")
    u16, v16 = [5.0, 4.0], [5.0, 4.0]
    q16 = {"constructed": {"before": {"u": u16, "v": v16, "cosine": cosine_of(u16, v16)},
                           "after_adding_item_3": {"u": u16 + [5.0], "v": v16 + [1.0],
                                                   "cosine": cosine_of(u16 + [5.0], v16 + [1.0])}},
           "spearman_n_co_vs_cosine": spearman_n,
           "real_pair": {"target": int(high_pair["target"]), "candidate": int(high_pair["candidate"]),
                         "cosine_at_n2": float(cum["cosine"].iloc[0]),
                         "cosine_at_full_overlap": float(cum["cosine"].iloc[-1]),
                         "steps_where_cosine_decreased": int((cum["cosine"].diff() < 0).sum()),
                         "steps_total": int(len(cum) - 1)}}

    save_json({"overlap": overall, "cosine_vs_jaccard": cj, "q14": q14, "q15": q15, "q16": q16},
              OUT / "part2_answers.json")

    # Plots
    n_all, c_all = defined["n_co"].to_numpy(), defined["cosine"].to_numpy()
    low_m, high_m = n_all <= LOW_MAX, n_all >= HIGH_MIN
    mid_m = ~low_m & ~high_m
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.scatter(n_all[mid_m], c_all[mid_m], s=5, alpha=0.25, color="#999999", label=f"{LOW_MAX + 1}-{HIGH_MIN - 1} co-rated")
    ax.scatter(n_all[low_m], c_all[low_m], s=7, alpha=0.35, color="#D55E00", label=f"low overlap (2-{LOW_MAX})")
    ax.scatter(n_all[high_m], c_all[high_m], s=7, alpha=0.5, color="#0072B2", label=f"high overlap (>={HIGH_MIN})")
    ax.set_xscale("log")
    ax.set_title("Raw cosine similarity vs number of co-rated items (30 target users)")
    ax.set_xlabel("Number of co-rated items (log scale)")
    ax.set_ylabel("Raw cosine similarity")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "cosine_vs_corated.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.scatter(defined["jaccard"], defined["cosine"], s=5, alpha=0.2, color="#0072B2")
    ax.set_title("Raw cosine vs Jaccard similarity (pairs with at least 2 co-rated items)")
    ax.set_xlabel("Jaccard similarity of rated-item sets")
    ax.set_ylabel("Raw cosine similarity")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "cosine_vs_jaccard.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.errorbar(range(len(binned)), binned["mean"], yerr=binned["std"], fmt="o-", color="#009E73", capsize=3)
    ax.set_xticks(range(len(binned)))
    ax.set_xticklabels(binned["overlap_bin"].astype(str))
    ax.set_title("Mean raw cosine by overlap size (error bars: one standard deviation)")
    ax.set_xlabel("Number of co-rated items")
    ax.set_ylabel("Raw cosine similarity")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "cosine_by_overlap_bin.png", dpi=200)
    plt.close(fig)

    print(selected[["group", "target", "candidate", "n_co", "cosine", "jaccard", "rmsd_co"]].round(4).to_string(index=False))
    for key, value in {"overlap": overall, "cosine_vs_jaccard": cj, "q14": q14["constructed"],
                       "q14_data": [q14["data_pairs_cosine_1"], q14["data_pairs_cosine_1_jaccard_le_0.05"]],
                       "q15": q15, "q16": q16}.items():
        print(key, value)
    print(binned.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
