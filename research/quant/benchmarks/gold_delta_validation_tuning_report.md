# Validation tuning of Gold delta models

This exploratory experiment tunes linear delta, random Fourier kernel delta, and the neural Gated DeltaNet-2 forecasting model on the frozen [Gold 117-feature contract](gold_117_feature_contract.json). It preserves the eight-observation lookback, 117-feature order, train/validation/evaluation partitions and common sample IDs. **The holdout was previously examined**, and these results do not establish out-of-sample trading performance or a statistically significant improvement.

## Search and protocol

For each horizon, the search evaluates 8 linear-delta configurations (learning rate 0.01, 0.1, 0.5, 1.0 crossed with L2 weight decay 0 or 0.001); 36 kernel-delta configurations (64 or 128 Fourier features, bandwidth 0.5, 1 or 2, learning rate 0.03, 0.1 or 0.3, and L2 0 or 0.001); and four neural configurations (hidden/key/value dimensions 16/8/8 or 32/16/16, crossed with Adam rate 0.001 or 0.0003). The neural lookback stays at eight because it is frozen in the benchmark. Neural training uses up to eight epochs and chooses an epoch using validation loss. One seed, 1729, is used.

The metric for choosing every candidate is validation RMSE, independently for each model and horizon. All selections are completed before evaluation targets are accessed. The online candidates are evaluated prequentially on the validation block: each label is used only once its horizon has elapsed. For final evaluation the selected online model starts again from the training partition; validation labels are not carried forward. During evaluation, online models update only with matured evaluation labels; the neural model is fixed. All models use the same timestamps and targets, but these update policies differ. L2 here means shrinkage of non-intercept online weights on each update; the previous fixed baseline used no L2.

## Evaluation RMSE

| Model | h=1 before → tuned | h=5 before → tuned | h=20 before → tuned |
|---|---:|---:|---:|
| Linear delta | 0.015498 → 0.014966 | 0.033607 → 0.031500 | 0.083568 → 0.061343 |
| Kernel delta | 0.015532 → 0.015089 | 0.035476 → 0.032553 | 0.074002 → 0.065933 |
| Neural DeltaNet-2 | 0.019106 → 0.016044 | 0.044021 → 0.033655 | 0.109141 → 0.065948 |
| Zero-return reference | 0.015029 | 0.031863 | 0.063169 |

All three tuned configurations have lower RMSE than their own earlier fixed configurations on this already-inspected holdout. Linear delta is slightly below zero-return RMSE at each horizon. These differences are descriptive, and model comparisons do not isolate architecture from the differences in online updating.

## Selected settings

- Linear delta: learning rate 0.01 and L2 0.001 for all three horizons.
- Kernel delta: h=1 and h=5 use 128 features, bandwidth 1, learning rate 0.03 and L2 0; h=20 uses 64 features, bandwidth 0.5, learning rate 0.03 and L2 0.001.
- Neural DeltaNet-2: hidden/key/value dimensions 32/16/16, learning rate 0.0003, and selected epoch 2 for all three horizons.

Validation results for every candidate, fitted-state artifacts, evaluation predictions, metrics and hashes are in the [tuning run](../../../reports/figures/2026-11-20_gold_delta_validation_tuning_verified/). A separate validation pass checked that each recorded configuration minimizes the saved validation RMSE. The benchmark verifier checked the tuned and earlier runs against their contract, ordered sample IDs, target values, dates, hashes and recomputed scores. The first tuning run is retained; the verified rerun adds the standard prediction-hash field and reproduces the same predictions.

Reproduce with:

```sh
MPLCONFIGDIR=/private/tmp/quant_mpl python -m quant.models.tune_gold_delta \
  --output reports/figures/<new-run-directory> --epochs 8
```

The searches are small and use a single validation block and seed. The previously inspected evaluation period cannot serve as an untouched confirmatory test; repeated selection can overfit the validation block. The appropriate next experiment is a pre-specified expanding-window, multi-seed comparison followed by evaluation on a genuinely untouched period, with dependence-aware uncertainty.
