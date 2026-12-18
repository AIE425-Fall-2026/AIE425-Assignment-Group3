# Author: Mazen Karim Alaaeldin Abdelrahmen | ID: 222200065 | AIE425 Assignment 1 (Track C)
"""Shared constants, relative paths and small I/O helpers."""
import json
from pathlib import Path

AUTHOR_NAME = "Mazen Karim Alaaeldin Abdelrahmen"
AUTHOR_ID = "222200065"

SEED = 425
MIN_CO = 2                       # minimum co-rated items for any similarity
ZERO_TOL = 1e-12                 # a sum of squares below this is zero variance
METHODS = ["raw_cosine", "mean_cosine", "pearson"]
METHOD_LABELS = {"raw_cosine": "Raw cosine",
                 "mean_cosine": "Mean-centered cosine",
                 "pearson": "Pearson"}
METHOD_COLORS = {"raw_cosine": "#0072B2", "mean_cosine": "#D55E00", "pearson": "#009E73"}
BETAS = [5, 10, 20, 40]
KS = [5, 10, 20, 40]
CLUSTER_KS = [5, 10, 15, 20, 30, 50]

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "ratings.dat"
RESULTS = ROOT / "results"
DATA_DIR = RESULTS / "data"
CASE1_DIR = RESULTS / "case1_similarity"
CASE2_DIR = RESULTS / "case2_discount"
CASE3_DIR = RESULTS / "case3_neighborhood_size"
KMEANS_DIR = RESULTS / "kmeans"
VERIFY_DIR = RESULTS / "verification"
BEST_CONFIG = RESULTS / "best_config_user_based.json"
REPORT_DIR = ROOT / "report"


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def beta_label(beta):
    return "none" if beta is None else str(int(beta))
