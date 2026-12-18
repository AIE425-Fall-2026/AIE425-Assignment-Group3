<!-- Author: Amr Ussama Nour-eldin Mohamed | ID: 223105975 | AIE425 Assignment 1 (Track B) -->
# Track B (Member 2): Section 1 Part 2 and Section 3 Part 2

This repository already contains Track B's folders. Track B's scripts use Member 3's final engine through the adapter `utils/trackb_compat.py` (added by Track A; Member 3's `cf_engine.py` is unchanged).

## Run (after his steps `prepare_data.py` and `run_kmeans_cf.py`)

```powershell
python section1_statistical_analysis/part2_co_rating_evidence.py
python section3_clustering_cf/neighbor_preservation/neighbor_preservation.py
```

Dependencies: numpy, scipy, pandas, matplotlib (scipy is now listed in requirements.txt).

## Inputs reused from Track C
- `results/data/*.csv` (split, 30 target users, official 300 test pairs)
- `utils/cf_engine.py`, `utils/metrics.py`
- `results/kmeans/cluster_assignments.csv`, `user_features.csv`, `k_selection.json`, `predictions_global.csv`, `predictions_K*.csv`
- `results/best_config_user_based.json` (mean-centered cosine, beta=40, k=40)

## Outputs
- `results/section1_part2/`: co-rating counts, selected pairs, Jaccard, plots, `part2_answers.json` (Q1.4 to Q1.6)
- `results/neighbor_preservation/`: NP@10, five lowest users, relaxation comparison, `q35` to `q37` evidence (Q3.5 to Q3.8)
- `verification_against_trackC.json`: our global and strict-cluster predictions match his files (max difference 1e-15)
