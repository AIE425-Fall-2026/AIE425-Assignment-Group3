<!-- Author: Ali Abdelhameed Abdo | ID: 223105892 | AIE425 Assignment 1 (Track A) -->
# Track A (Member 1): Section 1 Part 1 and Section 3 Part 3

This repository already contains Track A.

## Run (after Member 3's steps `prepare_data.py` and `run_kmeans_cf.py`)

```powershell
python section1_statistical_analysis/part1_rating_distribution.py
python section3_clustering_cf/complexity/complexity_analysis.py --stage select    # ~1 min
python section3_clustering_cf/complexity/complexity_analysis.py --stage offline   # ~4 min
python section3_clustering_cf/complexity/complexity_analysis.py --stage main      # ~1 min
python section3_clustering_cf/complexity/complexity_analysis.py --stage alt       # seconds
python report/build_report_track_a.py
```

No new dependencies (numpy, pandas, matplotlib, python-docx from requirements.txt). scipy is not used.
Dataset: `dataset/ratings.dat` and `dataset/movies.dat` (MovieLens 1M; see `README_TrackC.md`).
The provided project archive includes the data files; review the source terms before publishing them
in a public GitHub repository.

## What each part does

| Script | Content |
|---|---|
| `part1_rating_distribution.py` | Tasks 1-8, Q1.1-Q1.3: counts, sparsity, distribution shape, popularity concentration, strict/moderate/generous raters, activity vs average, same-average users |
| `complexity_analysis.py` | Tasks 1-10, Q3.9-Q3.12: comparison counts, memory, measured timings, imbalance, effect of K, offline vs online cost |

`--stage select` chooses the boundary-relaxation setting on validation data (`results/complexity/relaxed_selected.json`).
To force another setting, edit that JSON (`relaxed_clusters`, `relaxed_added`) and rerun `offline` and `main`.

## Outputs
- `results/section1_part1/`: tables (CSV), plots (PNG), `part1_answers.json` (every number quoted in the report)
- `results/complexity/`: `theoretical_comparisons.csv`, `timing_and_accuracy.csv`, `memory_estimates.csv`, `offline_costs.csv`, `alt_clusterings_same_K.csv`, plots
- `report/AIE425_Assignment 1_TrackA_Report.docx` (and PDF)

## Conventions
- Seed 425. Missing ratings are never 0. Same split, engine, k, beta and K-means labels as Member 3 (checked: the global and strict-cluster MAE/RMSE/coverage reproduce `results/kmeans/cluster_cf_results.csv` exactly).
- Timings are medians of 5 repetitions after a warm-up and depend on the machine; theoretical counts do not.
- The boundary-relaxed method is re-implemented here on Member 3's engine (see INTEGRATION_NOTES.md).
