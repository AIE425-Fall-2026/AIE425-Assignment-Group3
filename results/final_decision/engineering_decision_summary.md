# Final Engineering Decision

Recommended configuration for a high-query-volume deployment: global item-based CF with adjusted cosine, beta=40, k=10, provided that item-item similarities are precomputed and cached offline. On the shared 300-pair test set it achieves MAE=0.7202, RMSE=0.9212, and coverage=99.67%. Compared with global mean-centered user CF, its MAE is +0.0018, its RMSE is -0.0050, and coverage is lower by 0.33 percentage points. Once the target-item similarity rows exist, the measured prediction phase is 3.7x faster (0.053s vs 0.194s for the 300-pair batch); the dense float64 matrix estimate is 104.8 MiB vs 278.3 MiB. However, the measured first-build-plus-predict batch is 4.8x the user-based batch time, so this choice depends on amortizing the offline similarity build across repeated requests. If offline precomputation is not available, or minimum MAE and complete coverage are the overriding objectives, keep global mean-centered user-based CF (beta=40, k=40) as the safer default.

## Quantitative findings

- Strict K=5 clustering is the fastest measured batch (0.345s) and cuts the global user-based comparison count by 76.9%, but its MAE is worse by 0.0121 and coverage falls from 100.00% to 99.00%.
- Boundary relaxation improves strict K=5 MAE by 0.0078 and raises coverage to 99.33%, but its batch time increases from 0.345s to 0.846s and its comparisons increase from 41,854 to 122,610.
- Item-based CF has near-full coverage (99.67%) and lower RMSE than global user CF by 0.0050, but it uses 5.3x as many target-specific similarity comparisons in this workload and takes longer before its similarity rows are cached.

## Dataset-specific conclusions

- MovieLens 1M with 6,040 users, 3,706 items, 1,000,209 ratings, and 95.53% sparsity.
- The β=40, k=10 item-based choice, the reported errors, and the K=5 clustering trade-off are specific to seed 425 and this fixed split.
- The item test evaluation uses the 300 official target pairs and 260 unique target items; only 299 pairs received an item-based prediction.

## General design lessons

- Item-item similarities can be precomputed and reused across many users, moving cost from query time to offline maintenance.
- Significance weighting is important when similarity scores are supported by small overlaps.
- Clustering can discard useful neighbors across cluster boundaries; boundary relaxation trades some of its savings to recover them.
- A lower MAE or a lower comparison count alone is not sufficient: coverage, RMSE, latency, memory, and update cost must also be considered.
