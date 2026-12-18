# Author: Mazen Karim Alaaeldin Abdelrahmen | ID: 222200065 | AIE425 Assignment 1 (Track C)
"""MAE and RMSE over predicted pairs only, and coverage = |P| / |E|, written from scratch."""
import math

import pandas as pd

NAN = float("nan")


def is_predicted(value):
    return not math.isnan(float(value))


def evaluate(pred_df, mask=None):
    """Metrics on the method's own predicted pairs, or only on the pairs where `mask` is True."""
    truth = pred_df["rating"].tolist()
    preds = pred_df["pred"].tolist()
    use = [True] * len(preds) if mask is None else list(mask)
    n_predicted = sum(1 for p in preds if is_predicted(p))
    abs_sum = sq_sum = 0.0
    count = 0
    for r, p, keep in zip(truth, preds, use):
        if keep and is_predicted(p):
            error = p - r
            abs_sum += abs(error)
            sq_sum += error * error
            count += 1
    return {
        "mae": abs_sum / count if count else NAN,
        "rmse": math.sqrt(sq_sum / count) if count else NAN,
        "n_evaluated": count,
        "n_predicted": n_predicted,
        "n_requested": len(preds),
        "coverage": n_predicted / len(preds),
    }


def compare(named_predictions):
    """Each method on its own predicted subset AND on the subset predicted by all of them."""
    frames = list(named_predictions.values())
    keys = list(zip(frames[0]["user_id"], frames[0]["item_id"]))
    for frame in frames[1:]:
        assert keys == list(zip(frame["user_id"], frame["item_id"])), "different E"
    common = [all(is_predicted(frame["pred"].iloc[row]) for frame in frames)
              for row in range(len(keys))]
    rows = []
    for name, frame in named_predictions.items():
        own, shared = evaluate(frame), evaluate(frame, common)
        rows.append({"method": name, **own, "common_mae": shared["mae"],
                     "common_rmse": shared["rmse"], "n_common": shared["n_evaluated"]})
    return pd.DataFrame(rows)
