# Gold pipeline diagnosis

Classification: **EXPLORATORY; execution and source clocks remain blocked**.

This report reads the saved research run and frozen feature dataset. It does not fit models or select features. The existing holdout was previously inspected, so all holdout diagnostics are descriptive and must not drive feature or threshold selection.

## Findings

- **VERIFIED — row alignment:** prediction origins, prior-observation feature labels, H-step target dates, origin closes, and future closes were checked against the frozen dataset; see `backtest_audit.csv`.
- **VERIFIED — complete-case input:** model fitting used 1406 rows from 2018-11-07 onward, with no feature imputation. The source X matrix is preserved; the exact null-free model matrix is `complete_case_features.csv`.
- **VERIFIED — attribution defect fixed:** the saved pipeline's previous long/short table summed simple trade returns, which do not add to compounded portfolio return. The pipeline now emits additive log-return contributions; `return_attribution.csv` reconstructs ending equity to numerical precision. The original saved run artifacts are preserved.
- **BLOCKED — point-in-time availability:** one-row lag is confirmed, but source publication/bar-completion clocks are absent. The feature observation date is a row label, not proof the full data was available then.
- **SUPPORTED — forecasting quality:** inspect `forecast_diagnostics.csv` and `forecast_calibration_bins.csv`. Prediction dispersion/correlation and always-positive accuracy distinguish actual signal from upward drift.
- **SUPPORTED — feature bloat/drift risk:** Ridge all-feature RMSE is worse than Gold-only at all horizons; see `ridge_feature_group_comparison.csv`. This compares Ridge variants only and is not permission to select features from the inspected holdout.
- **SUPPORTED — trade accounting:** trade-level long/short log contributions plus transaction and financing log costs reconstruct portfolio log return; see `return_attribution.csv` and reconstruction error.
- **INCONCLUSIVE — feature usefulness/stability:** `feature_diagnostics.csv` records missingness and train/holdout distribution shift; `redundant_feature_pairs.csv` records training-only |correlation| >= 0.9. Holdout shift is descriptive only. Persisted importance does not cover all walk-forward folds, so importance stability is not established.
- **BLOCKED — executable performance:** close fills, 5 bps/side and zero financing are assumptions; XAUUSD contract and broker costs are not authenticated.

## Forecast summary

|   horizon |        n |   forecast_std_ratio |   forecast_correlation |   directional_accuracy |   always_positive_accuracy |   autogluon_return_rmse |   zero_return_rmse |
|----------:|---------:|---------------------:|-----------------------:|-----------------------:|---------------------------:|------------------------:|-------------------:|
|    1.0000 | 290.0000 |               0.0671 |                 0.0660 |                 0.5138 |                     0.5276 |                  0.0136 |             0.0137 |
|    5.0000 | 287.0000 |               0.2706 |                 0.0153 |                 0.5226 |                     0.5331 |                  0.0304 |             0.0292 |
|   20.0000 | 275.0000 |               0.1998 |                -0.2078 |                 0.4800 |                     0.5273 |                  0.0591 |             0.0563 |

The clearest forecast limitation is weak conditional signal: H5 correlation is near zero, H20 correlation is negative, and H20 directional accuracy is slightly below the always-positive baseline. Prediction volatility is also only about 6%, 18%, and 21% of realized volatility at H1, H5, and H20.

## Underperformance drivers

|   horizon |   long_gross_log |   short_gross_log |   cost_log |   missed_positive_benchmark_log_while_flat |   exposure |   net_log_return |
|----------:|-----------------:|------------------:|-----------:|-------------------------------------------:|-----------:|-----------------:|
|    1.0000 |           0.0547 |            0.0601 |    -0.2471 |                                     1.6975 |     0.4796 |          -0.1323 |
|    5.0000 |           0.0387 |           -0.0518 |    -0.0450 |                                     1.7373 |     0.4403 |          -0.0581 |
|   20.0000 |           0.1437 |           -0.2847 |    -0.0200 |                                     0.5087 |     0.8065 |          -0.1610 |

At H1, round-trip transaction-cost contribution is large relative to market gains, and a substantial sum of positive buy-and-hold log returns occurred while the strategy was flat. At H5, short trades have negative aggregate gross contribution while long contribution is small; costs deepen the loss. H20 stays exposed nearly all the time and is closer to buy-and-hold, but still has slightly lower risk-adjusted performance in the saved run.

The cost scenario reinforces the H1 turnover finding: at zero assumed cost H1 cumulative return is about 85.8%; it falls to 23.3% at 5 bps per side and −18.2% at 10 bps. H5 remains negative even at zero cost, supporting forecast/signal weakness rather than fees alone. See `autogluon_cost_sensitivity.csv`.

Ridge RMSE, Gold-only versus all 117 features:

|   horizon |   all_features |   gold_only |
|----------:|---------------:|------------:|
|    1.0000 |         0.0201 |      0.0136 |
|    5.0000 |         0.0542 |      0.0298 |
|   20.0000 |         0.0974 |      0.0617 |


## Feature summary

Features: 117. Features with any missing values: 110. Pairs with training absolute correlation >= 0.90: 14. Highest holdout KS distances are in `feature_diagnostics.csv`; this is a shift screen, not evidence of leakage. Importance across horizons is in `importance_across_horizons.csv` and comes from tuning rows only.

## Attribution

See `return_attribution.csv` for gross long and short contributions, transaction-cost drag, financing drag, exposure, missed positive buy-and-hold log returns while flat, and reconstruction against ending equity. Exposure while flat is zero-return cash in this simulation; it earns no cash yield.

## Validation caveats and next experiments

1. Obtain source publication and bar-completion timestamps; rebuild point-in-time features and repeat walk-forward evaluation. The feature code uses backward as-of joins, but COT release timing can fall back to a report-date delay proxy, so row lags do not establish real availability.
2. Separate model selection from signal-threshold selection with nested chronological validation; current model training and threshold selection share the inner tuning block.
3. Evaluate forecast direction against the horizon-specific always-positive baseline and use calibrated forecast/risk estimates; do not interpret majority-class accuracy as predictive skill.
4. Add broker-specific spread, slippage, commission, swap, and contract sizing once sourced; then rerun the same fixed protocol.
5. Freeze this inspected holdout. Use a later untouched period or prospective paper trading for the next claim of generalization.

## Reproducibility

Dataset: `data/processed/gold-model-dataset-all-features` (2580 rows, 117 features); source SHA-256 `6f10ff764f2359b78c7d79b450420a155381c68743e560ba23344d1744d01140`.
Saved run: `reports/models/gold/research_complete_case_final2_20261118`; predictions: 25920.
Code SHA-256: `cc63a859126be448851a620ded02778255d625026f6495e286aaeab73ec99884`.
Audit results: 189 VERIFIED, 0 FAILED, 2 BLOCKED.

Reproduce with:

```bash
PYTHONPATH=src python -m quant.models.diagnostics --dataset data/processed/gold-model-dataset-all-features --research-output reports/models/gold/research_complete_case_final2_20261118 --output reports/models/gold/diagnostics_complete_case_20261118
```
