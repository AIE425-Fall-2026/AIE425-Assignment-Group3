# Author: Mazen Karim Alaaeldin Abdelrahmen | ID: 222200065 | AIE425 Assignment 1 (Track C)
"""Step 0: cleaning, train/validation/test splits and the fixed evaluation sets."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.config import DATASET, DATA_DIR, SEED, save_csv, save_json

N_PER_TERTILE = 10
PAIRS_PER_TARGET = 10
N_VALIDATION_USERS = 300
MIN_TRAIN, MIN_TEST = 20, 10
COLUMNS = ["user_id", "item_id", "rating", "timestamp"]


def load_and_clean():
    df = pd.read_csv(DATASET, sep="::", engine="python", names=COLUMNS, encoding="latin-1")
    n_raw = len(df)
    # Duplicate (user, item): keep the latest timestamp.
    df = df.sort_values(["user_id", "item_id", "timestamp"], kind="mergesort")
    df = df.drop_duplicates(["user_id", "item_id"], keep="last")
    n_dup = n_raw - len(df)
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    valid = df["rating"].notna() & df["rating"].between(1, 5)
    n_invalid = int((~valid).sum())
    df = df[valid].reset_index(drop=True)
    log = {"rows_raw": n_raw, "duplicates_removed": n_dup,
           "invalid_removed": n_invalid, "rows_clean": len(df)}
    return df, log


def holdout(df, fraction, seed):
    """Shuffle, reserve `fraction` as held out, then move rows with an unseen user/item back."""
    order = np.random.default_rng(seed).permutation(len(df))
    n_held = int(round(fraction * len(df)))
    shuffled = df.iloc[order]
    held, kept = shuffled.iloc[:n_held], shuffled.iloc[n_held:]
    unseen = ~held["user_id"].isin(set(kept["user_id"])) | ~held["item_id"].isin(set(kept["item_id"]))
    kept = pd.concat([kept, held[unseen]])
    held = held[~unseen]
    keys = ["user_id", "item_id"]
    return (kept.sort_values(keys).reset_index(drop=True),
            held.sort_values(keys).reset_index(drop=True), int(unseen.sum()))


def sample_pairs(test, user, n, rng):
    rows = test[test["user_id"] == user]
    take = min(n, len(rows))
    return rows.iloc[np.sort(rng.choice(len(rows), size=take, replace=False))]


def main():
    df, log = load_and_clean()
    train, test, moved_test = holdout(df, 0.20, SEED)
    train_sub, val, moved_val = holdout(train, 0.20, SEED)

    n_train = train.groupby("user_id").size()
    n_test = test.groupby("user_id").size().reindex(n_train.index, fill_value=0)
    eligible = n_train[(n_train >= MIN_TRAIN) & (n_test >= MIN_TEST)]
    eligible = eligible.reset_index(name="n_train").sort_values(["n_train", "user_id"])
    tertiles = np.array_split(eligible["user_id"].to_numpy(), 3)

    rng = np.random.default_rng(SEED)
    targets = []
    for label, group in zip(["low", "medium", "high"], tertiles):
        for user in sorted(rng.choice(group, size=N_PER_TERTILE, replace=False)):
            targets.append({"user_id": int(user), "activity": label,
                            "n_train": int(n_train[user]), "n_test": int(n_test[user])})
    targets = pd.DataFrame(targets)

    rng = np.random.default_rng(SEED)
    target_pairs = pd.concat([sample_pairs(test, u, PAIRS_PER_TARGET, rng)
                              for u in targets["user_id"]]).reset_index(drop=True)

    # Validation users: the 30 targets plus 270 others that own validation ratings.
    rng = np.random.default_rng(SEED)
    others = np.setdiff1d(val["user_id"].unique(), targets["user_id"].to_numpy())
    extra = np.sort(rng.choice(others, size=N_VALIDATION_USERS - len(targets), replace=False))
    val_users = pd.DataFrame({
        "user_id": np.concatenate([targets["user_id"].to_numpy(), extra]),
        "is_target": [True] * len(targets) + [False] * len(extra)})
    val_eval = val[val["user_id"].isin(set(val_users["user_id"]))].reset_index(drop=True)

    rng = np.random.default_rng(SEED)
    extended = [target_pairs] + [sample_pairs(test, u, PAIRS_PER_TARGET, rng) for u in extra]
    extended = pd.concat(extended).reset_index(drop=True)

    for name, frame in [("train", train), ("test", test), ("val", val), ("train_sub", train_sub),
                        ("target_users", targets), ("target_test_pairs", target_pairs),
                        ("validation_users", val_users), ("val_eval_pairs", val_eval),
                        ("extended_test_pairs", extended)]:
        save_csv(frame, DATA_DIR / f"{name}.csv")

    m, n, nr = df["user_id"].nunique(), df["item_id"].nunique(), len(df)
    profile = {
        **log, "seed": SEED, "users": m, "items": n, "ratings": nr,
        "max_user_id": int(df["user_id"].max()), "max_item_id": int(df["item_id"].max()),
        "density_percent": 100 * nr / (m * n), "sparsity_percent": 100 * (1 - nr / (m * n)),
        "global_mean_rating": float(df["rating"].mean()),
        "rating_counts": {str(int(r)): int(c) for r, c in df["rating"].value_counts().sort_index().items()},
        "test_rows_moved_back": moved_test, "val_rows_moved_back": moved_val,
        "n_train": len(train), "n_test": len(test), "n_train_sub": len(train_sub), "n_val": len(val),
        "pct_train": 100 * len(train) / nr, "pct_test": 100 * len(test) / nr,
        "pct_train_sub": 100 * len(train_sub) / nr, "pct_val": 100 * len(val) / nr,
        "eligible_users": len(eligible),
        "tertile_n_train_ranges": {label: [int(n_train[g].min()), int(n_train[g].max())]
                                   for label, g in zip(["low", "medium", "high"], tertiles)},
        "n_target_users": len(targets), "n_target_pairs": len(target_pairs),
        "n_validation_users": len(val_users), "n_val_eval_pairs": len(val_eval),
        "n_extended_pairs": len(extended),
    }
    save_json(profile, DATA_DIR / "dataset_profile.json")
    for key, value in profile.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
