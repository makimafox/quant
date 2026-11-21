# Leakage-safe Gold feature importance research

## Design and boundary

This run uses the frozen 117-feature dataset and development boundary at original row **2064**. Every target is `log(close[t+h] / close[t])`, with `t + h < 2064`. Three chronological outer folds per horizon are horizon-purged. Feature selection, missingness-policy choice, representative selection, and clustering use only fold training history and nested inner folds. Feature-set ablations use common outer validation timestamps. No holdout outcomes or previous holdout predictions were used.

Correlations are re-estimated inside each outer training fold using average linkage on `1 - abs(Pearson r)`, with a 0.90 correlation threshold and at least 30 paired values. Ridge preprocessing is fitted on training rows. AutoGluon uses native missing-value handling and an inner chronological tuning tail. Block permutation moves contiguous blocks together; cluster permutation moves member columns together. Importance is predictive sensitivity, not causal evidence.

The registered feature definitions are lagged or use past windows, so no additional feature-window embargo beyond target-horizon purging was applied. Actual source publication, data-vintage, and bar-completion times remain unverified; therefore the dataset contract alone does not prove point-in-time availability.

## Forecast results

Mean Ridge outer-fold RMSE:

| Feature set | H1 RMSE | H5 RMSE | H20 RMSE |
|---|---:|---:|---:|
| `all_features` | 0.016662 | 0.056401 | 0.102904 |
| `cluster_representatives` | 0.016358 | 0.051555 | 0.079737 |
| `gold_macro_cot` | 0.009415 | 0.022686 | 0.050168 |
| `gold_market` | 0.009134 | 0.021003 | 0.042096 |
| `gold_only` | 0.009037 | 0.020426 | 0.041624 |
| `gold_silver` | 0.010545 | 0.023366 | 0.048085 |
| `stable_features` | 0.008914 | 0.019764 | 0.038422 |

Global classification: **NO_DEMONSTRATED_IMPROVEMENT**. Fold metrics and paired moving-block comparisons are in `forecast_metrics_by_fold.csv`, `paired_subset_comparisons.csv`, and `feature_subset_oof_comparison.csv`. Outer results were not reused for selection.

Selected and baseline comparisons:

| Horizon | Model | Feature set | Mean outer-fold RMSE |
|---|---|---|---:|
| H1 | `autogluon` | `all_features` | 0.008920 |
| H1 | `autogluon` | `stable_features` | 0.008870 |
| H1 | `historical_mean_return` | `all_features` | 0.008858 |
| H1 | `ridge` | `all_features` | 0.016662 |
| H1 | `ridge` | `stable_features` | 0.008914 |
| H1 | `zero_return` | `all_features` | 0.008861 |
| H5 | `autogluon` | `all_features` | 0.019509 |
| H5 | `autogluon` | `stable_features` | 0.019730 |
| H5 | `historical_mean_return` | `all_features` | 0.019420 |
| H5 | `ridge` | `all_features` | 0.056401 |
| H5 | `ridge` | `stable_features` | 0.019764 |
| H5 | `zero_return` | `all_features` | 0.019476 |
| H20 | `autogluon` | `all_features` | 0.037942 |
| H20 | `autogluon` | `stable_features` | 0.038225 |
| H20 | `historical_mean_return` | `all_features` | 0.037876 |
| H20 | `ridge` | `all_features` | 0.102904 |
| H20 | `ridge` | `stable_features` | 0.038422 |
| H20 | `zero_return` | `all_features` | 0.038429 |

## Importance and missingness

Development training contains 1,115 all-feature complete rows out of 2,063; 110 features have missing values in that training prefix. The earliest complete-case date is 2018-11-07. The recent saved complete-case run has 1,406 observations across its full timeline; this nested development-only subset contains fewer because it ends before the inspected boundary. Fold-level availability, group coverage, policy comparisons, cluster membership, and missingness distribution shifts are in the companion CSV files.

Paired complete-case validation RMSE by missingness policy:

| Horizon | Policy | Mean paired RMSE |
|---|---|---:|
| H1 | `autogluon_native_missing` | 0.009157 |
| H1 | `complete_case` | 0.018477 |
| H1 | `train_only_median_imputation` | 0.016856 |
| H5 | `autogluon_native_missing` | 0.019536 |
| H5 | `complete_case` | 0.037592 |
| H5 | `train_only_median_imputation` | 0.056154 |
| H20 | `autogluon_native_missing` | 0.037812 |
| H20 | `complete_case` | 0.069127 |
| H20 | `train_only_median_imputation` | 0.101995 |

Top Ridge importance summaries:

- H20 `gold_momentum_5`: mean ΔRMSE 0.00380887; positive in 100% of folds; `POTENTIALLY_USEFUL`.
- H20 `gold_ema20_distance`: mean ΔRMSE 0.00273304; positive in 100% of folds; `POTENTIALLY_USEFUL`.
- H20 `gold_momentum_accel_5v20`: mean ΔRMSE 0.00215962; positive in 100% of folds; `POTENTIALLY_USEFUL`.
- H20 `silver_silver_gold_beta_120d`: mean ΔRMSE 0.00151259; positive in 100% of folds; `POTENTIALLY_USEFUL`.
- H20 `gold_downside_variance_share_20`: mean ΔRMSE 0.00143162; positive in 100% of folds; `POTENTIALLY_USEFUL`.
- H5 `gold_downside_variance_share_20`: mean ΔRMSE 0.0013684; positive in 100% of folds; `POTENTIALLY_USEFUL`.
- H5 `gold_sp500_momentum_20_lagged`: mean ΔRMSE 0.000706314; positive in 100% of folds; `POTENTIALLY_USEFUL`.
- H1 `gold_downside_shock_z`: mean ΔRMSE 0.000434979; positive in 100% of folds; `POTENTIALLY_USEFUL`.
- H5 `gold_silver_ratio_z252_lagged`: mean ΔRMSE 0.000399755; positive in 100% of folds; `POTENTIALLY_USEFUL`.
- H5 `market_vix_zscore_252d`: mean ΔRMSE 0.00033349; positive in 100% of folds; `POTENTIALLY_USEFUL`.
- H5 `gold_momentum_5`: mean ΔRMSE 0.000312619; positive in 100% of folds; `POTENTIALLY_USEFUL`.
- H1 `silver_silver_gold_neutral_shock_robust_z_60d`: mean ΔRMSE 0.000239467; positive in 100% of folds; `POTENTIALLY_USEFUL`.
- H1 `gold_directional_balance_20`: mean ΔRMSE 0.000236083; positive in 100% of folds; `POTENTIALLY_USEFUL`.
- H1 `silver_silver_return_shock_robust_z_60d`: mean ΔRMSE 0.000230903; positive in 100% of folds; `POTENTIALLY_USEFUL`.
- H1 `gold_downside_variance_share_20`: mean ΔRMSE 0.000124314; positive in 100% of folds; `POTENTIALLY_USEFUL`.

The inspected period beginning at row 2064 remains excluded. Source publication timing and rights were not independently verified. Candidate subsets should be frozen and assessed prospectively.

## Reproducibility

Seed 1729; 5 synchronized block-permutation repeats; block length 20; 300 moving-block bootstrap replicates. Ridge alpha is 10. AutoGluon used `medium_quality_faster_train` with a five-second time limit for each of 63 configurations; all 63 completed. Input, output, and module hashes are recorded in `manifest.json`; exact original row partitions are in `nested_split_manifest.json`.
