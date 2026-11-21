# Stable-30 AutoGluon optimization

## Result

Conclusion: **AUTOG_BETTER_OR_EQUAL_RIDGE_ALL_HORIZONS**.

The 30 features are ranked separately for each horizon and outer fold using only the two saved inner-fold permutation-importance results. The saved source file hash is checked before selection. Ridge and AutoGluon are evaluated on the same original timeline rows in each fold.

AutoGluon uses a chronological tuning tail purged by the forecast horizon. It selects its best model on that tail, then `refit_full=True` retrains the selected model on all fit and tuning rows. The horizon-sized gap between those blocks stays purged, so Ridge uses a few more rows from outer training; this is conservative for AutoGluon. Outer-validation targets are excluded from feature selection and tuning.

## Paired results

| Horizon | AutoGluon RMSE | Ridge RMSE | AutoGluon better folds | Worst fold AutoGluon − Ridge |
|---|---:|---:|---:|---:|
| H1 | 0.008942 | 0.009783 | 3/3 | -0.000138 |
| H5 | 0.020034 | 0.026927 | 3/3 | -0.001215 |
| H20 | 0.038514 | 0.042382 | 3/3 | -0.001537 |

Fold-level paired RMSE, paired squared-error improvements, and moving-block confidence intervals are in `paired_metrics_by_fold.csv`. This is an iterative development comparison on the existing development folds; the prior phase's outer results have been inspected, so these results are not presented as a new untouched final test.

## Reproducibility and limitations

AutoGluon preset: `medium_quality_faster_train`; time limit: 60 seconds per fold; 9 fold fits; seed 1729. The inspected period beginning at row 2064 remains excluded. Source release/vintage times and executable trading costs remain unverified.
