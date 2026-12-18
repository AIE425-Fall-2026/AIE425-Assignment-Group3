<!-- Author: Mazen Karim Alaaeldin Abdelrahmen | ID: 222200065 | AIE425 Assignment 1 (Track C) -->
# AIE425 Assignment 1: Neighborhood and Clustering-Based CF

This README covers **Track C** (Member 3): Section 2 Part 1 (user-based CF) and
Section 3 Part 1 (clustering quality versus recommendation quality), plus the shared
preprocessing and CF utilities they use.

## Dataset

MovieLens 1M, GroupLens Research: https://grouplens.org/datasets/movielens/1m/
6,040 users, 3,706 rated items, 1,000,209 ratings (1 to 5).

The project archive supplied for integration includes the MovieLens data files in `dataset/`.
For a fresh checkout, obtain `ml-1m.zip` from
https://files.grouplens.org/datasets/movielens/ml-1m.zip and place `ratings.dat`
(format `UserID::MovieID::Rating::Timestamp`) in `dataset/ratings.dat`. Before pushing a public
GitHub repository, review the dataset source terms and avoid publishing raw files unless permitted.

Citation: F. M. Harper and J. A. Konstan (2015), *The MovieLens Datasets: History and Context*,
ACM TiiS 5(4), Article 19.

## Setup

Python 3.10 or newer. From the repository folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run (in this order)

```powershell
python utils/prepare_data.py
python utils/verify_similarity.py
python section2_neighborhood_cf/user_based/case1_similarity_reversal.py
python section2_neighborhood_cf/significance_weighting/user_based_discount.py
python section2_neighborhood_cf/user_based/case3_neighborhood_size.py
python section3_clustering_cf/kmeans/run_kmeans_cf.py
python section3_clustering_cf/kmeans/verify_kmeans_sklearn.py
python report/build_report.py
python report/check_report.py
```

To demonstrate the code step by step (after the run above):

```powershell
python demo_track_c.py
```

Each step reads what earlier steps saved: case 2 writes the selected β, case 3 writes
`results/best_config_user_based.json`, and the K-means step uses it.

## Files

| Path | Content |
|---|---|
| `utils/config.py` | seed, constants, relative paths, author details |
| `utils/prepare_data.py` | cleaning, splits, target users, evaluation sets |
| `utils/cf_engine.py` | similarities, discounting, neighbor selection, prediction |
| `utils/metrics.py` | MAE, RMSE, coverage, common-subset comparison |
| `utils/verify_similarity.py` | pure-Python reference check (tolerance 1e-9) |
| `section2_neighborhood_cf/` | case studies 1 to 3 |
| `section3_clustering_cf/kmeans/` | own K-means and silhouette, cluster CF, sklearn check |
| `results/` | every reported number (CSV/JSON) and plot (PNG) |
| `report/` | report builder, checker and the Track C `.docx` |
| `demo_track_c.py` | step-by-step demonstration of the functions and results |

`scikit-learn` is used only in `verify_kmeans_sklearn.py`; it produces no reported result.

## Conventions

- All core algorithms are written from scratch in plain Python (loops, `math`, `random`):
  similarities, discounting, neighbor selection, prediction, MAE/RMSE/coverage, features,
  z-scores, K-means (k-means++), silhouette and the elbow rule. pandas only reads and saves
  tables, numpy only stores finished results and samples the data splits, matplotlib draws plots.

- Seed 425 everywhere.
- Missing ratings are never 0. Undefined similarities and predictions are NaN and excluded.
- Minimum co-rated items: 2. Only positive similarities are used as neighbors.
- Running times depend on the machine, so timing values change between runs. Rebuild the report
  after re-running any experiment.

## Other parts and integration

Track A contributes Section 1 Part 1 and Section 3 Part 3; Track B contributes Section 1 Part 2
and Section 3 Part 2; Track D contributes Section 2 Part 2 (item-based CF) and Section 3 Part 4
(final engineering decision). The root `README.md` documents the full A/B/C/D run order, and
`README_TrackD.md` documents the item-based method and its integration with the common test set.
