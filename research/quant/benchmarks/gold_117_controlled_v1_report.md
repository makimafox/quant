# Gold 117-feature controlled benchmark, v1

The eight-model comparison below passed the controlled-run verifier. It uses the existing real snapshot and identical ordered 117-feature, eight-observation windows and target IDs for every feature-dependent model at a given horizon. Zero return is an exempt reference. It is an exploratory, previously inspected holdout with unverified source clocks and is not evidence of live trading performance.

## Contract and input

[Contract](gold_117_feature_contract.json) SHA-256 `9d2c36890ec77401f566fb7ce1b770cbcf925e048557bd256f12666d5872ceeb`; [registry](gold_117_feature_registry.json) SHA-256 `fe7f2204a11254ced98ada3af29e96da86a1a0d1bddfd2a735f6015939b60343`. The snapshot contract, X, y, metadata, split, and canonical timeline are individually pinned by hash. The feature builder's one-Gold-observation lag does not authenticate source availability. Every feature is numeric and has at least one finite training observation. Shared train-only per-feature median imputation and population standardization are saved in the run's `preprocessing.json`; no feature is dropped. Sequence boundaries stay within their partition, and training and validation labels end strictly before the next partition.

| Horizon | Train windows | Validation windows | Evaluation windows |
|---:|---:|---:|---:|
| 1 | 1643 | 405 | 509 |
| 5 | 1639 | 401 | 505 |
| 20 | 1624 | 386 | 490 |

Each target is `log(close[t+h]/close[t])` on the canonical timeline. Sample IDs are the canonical origin positions, individually recorded in the contract and prediction artifact. The verifier checks hashes, dates, sample identity, target values, completeness and scores before this report is used.

## Controlled results

| Model | h1 RMSE / MAE | h5 RMSE / MAE | h20 RMSE / MAE |
|---|---:|---:|---:|
| Zero return | 0.015029 / 0.010864 | 0.031863 / 0.024299 | 0.063169 / 0.050140 |
| Ridge | 0.058986 / 0.038400 | 0.133408 / 0.093935 | 0.239304 / 0.203630 |
| Online RLS | 0.021545 / 0.015665 | 0.051563 / 0.039495 | 0.140772 / 0.109501 |
| Linear delta | 0.015498 / 0.011285 | 0.033607 / 0.025260 | 0.083568 / 0.069487 |
| Kernel delta | 0.015532 / 0.011251 | 0.035476 / 0.026269 | 0.074002 / 0.058222 |
| Neural Gated DeltaNet-2 | 0.019106 / 0.012928 | 0.044021 / 0.029497 | 0.109141 / 0.072410 |
| Nadaraya–Watson | 0.015020 / 0.010853 | 0.032439 / 0.024602 | 0.061796 / 0.049132 |
| AutoGluon LightGBM | 0.015017 / 0.010848 | 0.031670 / 0.023942 | 0.061895 / 0.049490 |

These results show the outcome of this fixed exploratory configuration, not a causal estimate of architecture quality. The original six are worse than zero return by RMSE; the two added models are close to the baseline, with small improvements for some horizons. No statistical significance is claimed. The neural model is offline and selects its epoch on validation; Ridge is offline, while the three online learners may use prior evaluation targets after maturity. Their adaptation regimes and complexity therefore differ. Historical pilot numbers are not included here because their classical models received only one observation.

## Model details and budgets

The sequence model receives an 8×117 matrix; all classical feature-dependent models receive the same values flattened in time-major then registry order to 936 columns. Ridge and RLS each have 937 regression coefficients including an intercept; Ridge uses alpha 10 with an unpenalized intercept and RLS uses initial precision 1. RLS additionally stores a 937×937 covariance matrix. Linear delta has 937 weights and learning rate 0.1 normalized by input energy. Kernel delta uses a fixed 936×128 Gaussian random projection, 128 random phases and 129 learned coefficients; the random projection is an architecture transformation of the complete flattened input, not column selection. Neural Gated DeltaNet-2 has 3,105 learned parameters and was trained for at most five epochs with Adam at 0.001, gradient clipping and seed 1729; validation selected epochs 3, 3 and 1 for h1, h5 and h20. Nadaraya–Watson selects bandwidth from 8, 16, 32 and 64 on validation, retaining all training windows. AutoGluon fits a LightGBM model with an identity feature generator, validates that all 936 input columns survive in order, and uses a 20-second fit limit per horizon; tree and instance-based parameter counts are not directly comparable to neural weights. Hardware, software versions and measured durations are in the run manifests; classical recorded time includes model fitting but excludes online evaluation, so it is not directly comparable to the neural fit-and-prediction time.

## Reproduction and verification

```sh
MPLCONFIGDIR=/private/tmp/quant_mpl python -m quant.models.gold_benchmark \
  --output reports/figures/<new-run-directory> --epochs 5
MPLCONFIGDIR=/private/tmp/quant_mpl python -m quant.models.gold_benchmark_verify \
  reports/figures/<new-run-directory>
MPLCONFIGDIR=/private/tmp/quant_mpl python -m quant.models.gold_benchmark_extra \
  --output reports/figures/<new-extra-run-directory> --time-limit 20
MPLCONFIGDIR=/private/tmp/quant_mpl python -m quant.models.gold_benchmark_verify \
  reports/figures/<new-extra-run-directory> --model-set extra
```

The evaluated artifacts are under [final controlled run](../../../reports/figures/2026-11-20_gold_117_controlled_v1_final/). `results.csv` records each model, version, contract/registry identity, counts, seed, parameters, configuration, regime and predictions hash; `predictions.csv` contains each common sample and target. The additional two models are recorded in the [final extra-model run](../../../reports/figures/2026-11-20_gold_117_controlled_extra_v1_final/), whose manifest fingerprints its saved AutoGluon files. Their prediction sample IDs and realized values independently passed the same verifier. The first extra run was retained but superseded because its learner seed was recorded incorrectly. The first core run was retained separately: its Ridge intercept was mistakenly penalized and it is superseded, not silently overwritten.

## Limits and outstanding integration

The benchmark integrates the six requested models plus the existing Nadaraya–Watson and AutoGluon return models. GRU/MLP forecasting implementations were not found; classifiers, volatility models and quantile forecasts have different targets and are not ranked here. This is one seed and one configuration per architecture, with no dependence-aware interval or independent audit. The comprehensive [model-input audit](gold_model_input_audit.md) records native differences. Future models can register via `quant.models.gold_benchmark_adapters.ModelRegistry`; registration checks declared feature order, count and lookback, supplies only canonical arrays, withholds evaluation labels, validates prediction identities, and can save a hashed result. Adapter code still needs review: an input-boundary check cannot prove that an arbitrary model uses every value internally. Experiments outside this contract remain separate native-model results.
