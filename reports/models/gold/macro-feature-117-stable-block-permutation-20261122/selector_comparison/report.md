# Permutation selector comparison

Legacy uses one chronological training ranking window and row-wise grouped-window permutation. Stable-block averages ranks from four chronological training-only windows and circular block shifts. Both select 30 features per horizon and reuse the same model configurations and frozen train/validation/test/backtest chronology.
The later backtest is 365 days but was previously inspected in this repository; results are exploratory. The compared metric rows include only models that completed in both selectors.

## Feature-set stability

| Horizon | Shared selected | Jaccard | Mean top-30 frequency across stable folds |
|---:|---:|---:|---:|
| H1 | 14/30 | 0.304 | 0.500 |
| H5 | 15/30 | 0.333 | 0.483 |
| H20 | 12/30 | 0.250 | 0.517 |

## Paired metrics at 5 bps per side

| Split | Horizon | Common models | Stable higher net return | Median Δ net return | Median Δ RMSE |
|---|---:|---:|---:|---:|---:|
| backtest | H1 | 30 | 12/30 | -2.20% | -0.000001 |
| backtest | H5 | 30 | 12/30 | -5.45% | 0.000431 |
| backtest | H20 | 40 | 12/40 | -16.44% | -0.000050 |
| test | H1 | 30 | 6/30 | -10.22% | 0.000032 |
| test | H5 | 30 | 8/30 | -6.92% | 0.000006 |
| test | H20 | 40 | 4/40 | -12.68% | 0.004582 |
