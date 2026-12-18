# Author: Mazen Karim Alaaeldin Abdelrahmen | ID: 222200065 | AIE425 Assignment 1 (Track C)
"""Section 2 Part 1, Case study 1: similarity ranking reversal (Q2.1 - Q2.3)."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.cf_engine import CFEngine, SimCache, load_split
from utils.config import CASE1_DIR, METHODS, METHOD_LABELS, save_csv, save_json
from utils.metrics import compare
from utils.verify_similarity import naive_similarity

K = 10
SUBSTANTIAL_MAX_OVERLAP = 5      # at most 5 of 10 shared neighbors, or
SUBSTANTIAL_RANK_SHIFT = 3.0     # shared neighbors move 3+ positions on average
SAME_TOL = 1e-9


def neighbor_lists(engine, caches, targets):
    lists, rows = {}, []
    for user_id in targets:
        for method in METHODS:
            sim_row, n_row = caches[method].get(user_id - 1)
            ids, sims, n_co = engine.top_neighbors(sim_row, n_row, K)
            lists[(user_id, method)] = list(ids + 1)
            for rank, (v, s, n) in enumerate(zip(ids, sims, n_co), start=1):
                rows.append({"user_id": user_id, "method": method, "rank": rank,
                             "neighbor_id": v + 1, "similarity": s, "n_co": n})
    return lists, pd.DataFrame(rows)


def overlap_table(lists, targets):
    rows = []
    for user_id in targets:
        for a, b in itertools.combinations(METHODS, 2):
            A, B = lists[(user_id, a)], lists[(user_id, b)]
            shared = set(A) & set(B)
            shift = np.mean([abs(A.index(v) - B.index(v)) for v in shared]) if shared else np.nan
            rows.append({"user_id": user_id, "method_a": a, "method_b": b,
                         "shared_neighbors": len(shared),
                         "jaccard": len(shared) / len(set(A) | set(B)),
                         "same_position": sum(x == y for x, y in zip(A, B)),
                         "mean_rank_shift": shift})
    table = pd.DataFrame(rows)
    table["substantial_change"] = ((table["shared_neighbors"] <= SUBSTANTIAL_MAX_OVERLAP)
                                   | (table["mean_rank_shift"] >= SUBSTANTIAL_RANK_SHIFT))
    return table


def detailed_breakdown(engine, caches, lists, train, user_id):
    """Write rankings, scores, co-rated ratings and centering values for one target."""
    ratings = {u: dict(zip(g["item_id"], g["rating"])) for u, g in train.groupby("user_id")}
    union = sorted(set().union(*[lists[(user_id, m)] for m in METHODS]))
    score_rows = []
    full_rank = {}
    for method in METHODS:
        sim_row, n_row = caches[method].get(user_id - 1)
        ids = engine.top_neighbors(sim_row, n_row, engine.n_users)[0] + 1
        full_rank[method] = {int(v): r for r, v in enumerate(ids, start=1)}
    for v in union:
        row = {"neighbor_id": v, "neighbor_full_mean": engine.means[v - 1]}
        for method in METHODS:
            sim_row, n_row = caches[method].get(user_id - 1)
            row["n_co"] = int(n_row[v - 1])
            row[f"sim_{method}"] = sim_row[v - 1]
            row[f"rank_{method}"] = full_rank[method].get(int(v), np.nan)
        score_rows.append(row)
    scores = pd.DataFrame(score_rows)
    save_csv(scores, CASE1_DIR / f"breakdown_user{user_id}_neighbor_scores.csv")

    detail = []
    lines = [f"Target user {user_id}: full training mean = {engine.means[user_id - 1]:.4f}", ""]
    for method in METHODS:
        for rank, v in enumerate(lists[(user_id, method)][:3], start=1):
            a, b = ratings[user_id], ratings[v]
            common = sorted(set(a) & set(b))
            mean_u_co = np.mean([a[i] for i in common])
            mean_v_co = np.mean([b[i] for i in common])
            block = []
            for i in common:
                block.append({"selected_by": method, "rank": rank, "neighbor_id": v, "item_id": i,
                              "r_u": a[i], "r_v": b[i],
                              "u_minus_full_mean": a[i] - engine.means[user_id - 1],
                              "v_minus_full_mean": b[i] - engine.means[v - 1],
                              "u_minus_corated_mean": a[i] - mean_u_co,
                              "v_minus_corated_mean": b[i] - mean_v_co})
            detail += block
            sims = {m: naive_similarity(a, b, m)[0] for m in METHODS}
            lines.append(f"[{METHOD_LABELS[method]} rank {rank}] neighbor {v}: n_co={len(common)}, "
                         f"full means u={engine.means[user_id - 1]:.4f} v={engine.means[v - 1]:.4f}, "
                         f"co-rated means u={mean_u_co:.4f} v={mean_v_co:.4f}")
            lines.append("    " + ", ".join(f"{METHOD_LABELS[m]}={sims[m]:.4f}" for m in METHODS))
            lines.append("    item: (r_u, r_v) | " + "; ".join(
                f"{d['item_id']}: ({d['r_u']:.0f}, {d['r_v']:.0f})" for d in block[:15])
                + (" ..." if len(block) > 15 else ""))
        lines.append("")
    save_csv(pd.DataFrame(detail), CASE1_DIR / f"breakdown_user{user_id}_corated.csv")
    lines.append("Top-10 neighbor ranking per method:")
    for method in METHODS:
        lines.append(f"  {METHOD_LABELS[method]}: {[int(v) for v in lists[(user_id, method)]]}")
    (CASE1_DIR / f"breakdown_user{user_id}.txt").write_text("\n".join(lines), encoding="utf-8")


def q21(engine, caches, targets):
    u = {1: 5, 2: 4, 3: 5, 4: 4}
    v = {1: 4, 2: 5, 3: 4, 4: 5}
    constructed = {"u": list(u.values()), "v": list(v.values()),
                   "raw_cosine": naive_similarity(u, v, "raw_cosine")[0],
                   "pearson": naive_similarity(u, v, "pearson")[0]}
    rows = []
    n_pairs = 0
    for user_id in targets:
        raw, n = caches["raw_cosine"].get(user_id - 1)
        pear = caches["pearson"].get(user_id - 1)[0]
        base = (n >= 5) & ~np.isnan(pear)
        n_pairs += int(base.sum())
        with np.errstate(invalid="ignore"):
            hit = np.flatnonzero(base & (np.round(raw, 10) > 0.9) & (np.round(pear, 10) < -0.5))
        rows += [{"user_id": user_id, "neighbor_id": j + 1, "n_co": int(n[j]),
                  "raw_cosine": raw[j], "pearson": pear[j]} for j in hit]
    found = pd.DataFrame(rows).sort_values(["n_co", "pearson"], ascending=[False, True])
    save_csv(found, CASE1_DIR / "q21_raw_high_pearson_negative.csv")
    return {"constructed": constructed, "rule": "n_co>=5, raw cosine>0.9, Pearson<-0.5",
            "pairs_examined_n_co_ge5": n_pairs, "pairs_found": len(found),
            "example": found.iloc[0].to_dict()}


def q22(engine, preds, targets):
    raw, mc = preds["raw_cosine"], preds["mean_cosine"]
    both = raw["pred"].notna() & mc["pred"].notna()
    frame = raw[both][["user_id", "item_id", "rating"]].copy()
    frame["pred_raw"] = raw[both]["pred"]
    frame["pred_mean"] = mc[both]["pred"]
    frame["err_raw"] = (frame["pred_raw"] - frame["rating"]).abs()
    frame["err_mean"] = (frame["pred_mean"] - frame["rating"]).abs()
    frame["user_train_mean"] = engine.means[frame["user_id"] - 1]
    per_user = frame.groupby("user_id").agg(
        n_pairs=("rating", "size"), mae_raw=("err_raw", "mean"), mae_mean=("err_mean", "mean"),
        train_mean=("user_train_mean", "first"), test_mean=("rating", "mean"),
        mean_pred_raw=("pred_raw", "mean"), mean_pred_mean=("pred_mean", "mean")).reset_index()
    per_user["raw_better_by"] = per_user["mae_mean"] - per_user["mae_raw"]
    per_user = per_user.sort_values("raw_better_by", ascending=False)
    save_csv(per_user, CASE1_DIR / "q22_per_user_raw_vs_mean_centered.csv")
    frame["raw_better_by"] = frame["err_mean"] - frame["err_raw"]
    frame = frame.sort_values("raw_better_by", ascending=False)
    save_csv(frame, CASE1_DIR / "q22_per_pair_raw_vs_mean_centered.csv")
    better = per_user[per_user["raw_better_by"] > 0]
    gap = (per_user["test_mean"] - per_user["train_mean"]).abs()
    return {"users_total": len(per_user), "users_raw_better": len(better),
            "users_mean_better": int((per_user["raw_better_by"] < 0).sum()),
            "pairs_total": len(frame), "pairs_raw_better": int((frame["raw_better_by"] > 0).sum()),
            "pairs_mean_better": int((frame["raw_better_by"] < 0).sum()),
            "mean_abs_gap_test_vs_train_mean_raw_better_users": float(gap[better.index].mean()),
            "mean_abs_gap_test_vs_train_mean_other_users": float(gap.drop(better.index).mean()),
            "signed_gap_test_minus_train_raw_better_users": float(
                (better["test_mean"] - better["train_mean"]).mean()),
            "signed_gap_test_minus_train_other_users": float(
                (per_user["test_mean"] - per_user["train_mean"]).drop(better.index).mean()),
            "correlation_signed_gap_vs_raw_advantage": float(np.corrcoef(
                per_user["test_mean"] - per_user["train_mean"], per_user["raw_better_by"])[0, 1]),
            "top_user": better.iloc[0].to_dict(), "top_pair": frame.iloc[0].to_dict()}


def q23(engine, caches, pairs, name):
    rows = []
    for user_id, item_id, rating in zip(pairs["user_id"], pairs["item_id"], pairs["rating"]):
        out = {}
        for method in METHODS:
            sim_row, n_row = caches[method].get(user_id - 1)
            out[method] = engine.predict_one(user_id - 1, item_id - 1, sim_row, n_row, method, K)
        for a, b in itertools.combinations(METHODS, 2):
            (pa, ia, _, _), (pb, ib, _, _) = out[a], out[b]
            if np.isnan(pa) or np.isnan(pb) or list(ia) == list(ib):
                continue
            diff = abs(pa - pb)
            if diff < 0.005:
                r_a = engine.item_raters(item_id - 1)
                lookup = dict(zip(*r_a))
                rows.append({
                    "user_id": user_id, "item_id": item_id, "rating": rating,
                    "method_a": a, "method_b": b, "pred_a": pa, "pred_b": pb, "abs_diff": diff,
                    "exactly_equal": diff <= SAME_TOL,
                    "both_clipped": diff <= SAME_TOL and pa in (1.0, 5.0),
                    "same_neighbor_set": set(ia) == set(ib),
                    "shared_neighbors": len(set(ia) & set(ib)),
                    "neighbors_a": " ".join(str(v + 1) for v in ia),
                    "neighbors_b": " ".join(str(v + 1) for v in ib),
                    "neighbor_ratings_a": " ".join(f"{lookup[v]:.0f}" for v in ia),
                    "neighbor_ratings_b": " ".join(f"{lookup[v]:.0f}" for v in ib)})
    table = pd.DataFrame(rows).sort_values(["abs_diff", "user_id", "item_id"])
    save_csv(table, CASE1_DIR / f"q23_different_order_same_prediction_{name}.csv")
    exact = table[table["exactly_equal"]]
    return {"pairs_searched": len(pairs),
            "comparisons_with_difference_below_0.005": len(table),
            "exactly_equal": len(exact),
            "exactly_equal_both_clipped": int(exact["both_clipped"].sum()),
            "examples": table.head(3).to_dict("records")}


def q23_constructed():
    """All neighbors gave the same rating: any positive weights give the same weighted mean."""
    ratings = np.array([4.0, 4.0, 4.0])
    out = {}
    for name, weights in [("order_A_B_C", [0.9, 0.6, 0.3]), ("order_C_B_A", [0.2, 0.5, 0.8])]:
        w = np.array(weights)
        out[name] = {"weights": weights, "prediction": float((w * ratings).sum() / w.sum())}
    return out


def main():
    CASE1_DIR.mkdir(parents=True, exist_ok=True)
    train = load_split("train")
    targets = load_split("target_users")["user_id"].tolist()
    pairs = load_split("target_test_pairs")
    extended = load_split("extended_test_pairs")
    test = load_split("test")
    engine = CFEngine(train)
    caches = {m: SimCache(engine, targets, m) for m in METHODS}

    lists, neighbors = neighbor_lists(engine, caches, targets)
    save_csv(neighbors, CASE1_DIR / "top10_neighbors.csv")
    overlap = overlap_table(lists, targets)
    save_csv(overlap, CASE1_DIR / "neighbor_overlap_per_user.csv")
    summary = overlap.groupby(["method_a", "method_b"], sort=False).agg(
        mean_shared=("shared_neighbors", "mean"), mean_jaccard=("jaccard", "mean"),
        mean_same_position=("same_position", "mean"), mean_rank_shift=("mean_rank_shift", "mean"),
        users_substantial=("substantial_change", "sum")).reset_index()
    save_csv(summary, CASE1_DIR / "neighbor_overlap_summary.csv")

    # Overlap evidence behind the neighbor lists
    n_stats = neighbors.groupby("method", sort=False).agg(
        median_n_co=("n_co", "median"), mean_n_co=("n_co", "mean"),
        share_n_co_le3=("n_co", lambda s: float((s <= 3).mean())),
        share_sim_equal_1=("similarity", lambda s: float((s >= 1 - 1e-10).mean()))).reset_index()
    save_csv(n_stats, CASE1_DIR / "neighbor_evidence_by_method.csv")

    per_user = overlap.groupby("user_id").agg(total_shared=("shared_neighbors", "sum"),
                                              substantial=("substantial_change", "any"))
    changed = per_user[per_user["substantial"]].sort_values(["total_shared"], kind="mergesort")
    save_csv(changed.reset_index(), CASE1_DIR / "users_with_substantial_change.csv")
    # Two detailed cases: the most changed target, and the next one from another activity level.
    activity = load_split("target_users").set_index("user_id")["activity"]
    first = changed.index[0]
    second = next(u for u in changed.index[1:] if activity[u] != activity[first])
    detailed = [int(first), int(second)]
    for user_id in detailed:
        detailed_breakdown(engine, caches, lists, train, user_id)

    preds = {m: caches[m].predict(pairs, K) for m in METHODS}
    for m, frame in preds.items():
        save_csv(frame, CASE1_DIR / f"predictions_{m}.csv")
    metrics = compare(preds)
    save_csv(metrics, CASE1_DIR / "metrics_target_test.csv")
    ext = {m: SimCache(engine, extended["user_id"], m).predict(extended, K) for m in METHODS}
    save_csv(compare(ext), CASE1_DIR / "metrics_extended_test.csv")

    answers = {"substantial_rule": {"max_shared": SUBSTANTIAL_MAX_OVERLAP,
                                    "min_rank_shift": SUBSTANTIAL_RANK_SHIFT},
               "n_users_substantial": len(changed), "detailed_users": detailed,
               "q21": q21(engine, caches, targets), "q22": q22(engine, preds, targets),
               "q23": q23(engine, caches, pairs, "E"),
               "q23_all_target_test": q23(
                   engine, caches, test[test["user_id"].isin(set(targets))], "all_target_test"),
               "q23_constructed": q23_constructed()}
    save_json(answers, CASE1_DIR / "case1_answers.json")

    print(summary.round(2).to_string(index=False))
    print(n_stats.round(2).to_string(index=False))
    print(f"Users with substantial change: {len(changed)}; detailed: {detailed}")
    print(metrics.round(4).to_string(index=False))
    print(compare(ext).round(4).to_string(index=False))
    for key in ("q21", "q22", "q23", "q23_all_target_test", "q23_constructed"):
        print(key, answers[key])


if __name__ == "__main__":
    main()
