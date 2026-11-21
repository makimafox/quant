# Gold feature correlation, permutation selection, and model results

## Executive summary

This report links three distinct steps in the Gold forecasting workflow: descriptive correlation analysis of the frozen 117-feature registry; training-only permutation ranking and top-30 selection per horizon; and refitting/evaluating 40 classical, delta, and attention-hybrid models on those selected inputs.

The correlation analysis found 14 unique feature pairs with absolute Pearson correlation at least 0.90. It did not remove features. The later permutation run selected 30 features independently for h=1, h=5, and h=20, using the same feature set across all models at each horizon. The selected sets had 12 features in common across all three horizons. A follow-up AutoGluon portfolio run decomposed nine individual candidates and the weighted ensemble at each horizon; its results are recorded separately below.

Across the 40 models, the lowest evaluation RMSE was 0.01496 for Delta Rule at h=1, 0.03100 for GDN at h=5, and 0.05731 for neural GDN-2 at h=20. These are below the zero-return reference at each horizon (0.01503, 0.03186, and 0.06317). The differences are exploratory: the holdout has been examined in previous work, source-clock availability is unverified, model settings were reused from full-feature Optuna searches rather than retuned, and no statistical significance is claimed.

## Evidence and status

- Correlation analysis: [report](../../../reports/figures/gold_feature_correlation/2026-11-18_phase_feature_correlation_02/report.md), [manifest](../../../reports/figures/gold_feature_correlation/2026-11-18_phase_feature_correlation_02/manifest.json), [high-correlation pairs](../../../reports/figures/gold_feature_correlation/2026-11-18_phase_feature_correlation_02/high_correlation_pairs.csv).
- Frozen forecasting data contract: [contract](gold_117_feature_contract.json), [ordered feature registry](gold_117_feature_registry.json), and [controlled benchmark report](gold_117_controlled_v1_report.md).
- Permutation-selected model run: [manifest](../../../reports/figures/gold_permutation_top30_v4/manifest.json), [settings](../../../reports/figures/gold_permutation_top30_v4/settings.json), [results](../../../reports/figures/gold_permutation_top30_v4/results.csv), [predictions](../../../reports/figures/gold_permutation_top30_v4/predictions.csv), [selected feature IDs](../../../reports/figures/gold_permutation_top30_v4/selected_features.json), [h=1 importance](../../../reports/figures/gold_permutation_top30_v4/permutation_importance_h1.csv), [h=5 importance](../../../reports/figures/gold_permutation_top30_v4/permutation_importance_h5.csv), and [h=20 importance](../../../reports/figures/gold_permutation_top30_v4/permutation_importance_h20.csv).
- AutoGluon candidate decomposition: [manifest](../../../reports/figures/gold_autogluon_candidates_v1/manifest.json), [candidate metrics](../../../reports/figures/gold_autogluon_candidates_v1/candidate_metrics.csv), [per-sample candidate predictions](../../../reports/figures/gold_autogluon_candidates_v1/candidate_predictions.csv), [validation leaderboards](../../../reports/figures/gold_autogluon_candidates_v1/leaderboards.csv), and [fitted model summary](../../../reports/figures/gold_autogluon_candidates_v1/fit_summary.json).

The permutation run used the frozen `gold-117-controlled-v1` contract (SHA-256 `9d2c36890ec77401f566fb7ce1b770cbcf925e048557bd256f12666d5872ceeb`) and the registered feature order (SHA-256 `fe7f2204a11254ced98ada3af29e96da86a1a0d1bddfd2a735f6015939b60343`). Its saved manifest fingerprints predictions, results, trial provenance, selected features, rankings, checkpoints, and AutoGluon artifacts. The final output was independently checked for artifact hashes, 120 model/horizon rows, canonical sample IDs, targets, dates, and RMSE reconstruction.

## 1. Correlation analysis

The correlation study covered 117 candidate features over 2,063 chronological development rows from 2016-11-07 through 2024-11-03. Saved evaluation rows were excluded. Its primary estimates are pairwise-complete Pearson correlations; an alternate complete-case policy used 1,115 rows. Undefined values remain undefined. The alternate policy changes both sample coverage and missingness handling, so differences between policies are not attributable to missingness alone.

Key findings in that study:

- 14 unique pairs had `|r| >= 0.90`; the report identified 1 pair unique to the pairwise policy and 3 unique to complete-case.
- Average-linkage clustering on `1 - |r|`, cut at 0.10, produced 12 multi-feature clusters.
- 321 feature pairs differed by at least 0.10 correlation units across the two policies.
- No feature had fewer than 30 nonmissing training observations under that analysis.
- Repeated transformations and overlapping lookbacks produced several redundant groups. For example, `gold_momentum_20` and `gold_directional_balance_20` had `r=0.954`; `gold_directional_balance_20` and `gold_downside_variance_share_20` had `r=-0.944`; and `silver_silver_vix_correlation_60d` and `silver_silver_vix_beta_60d` had `r=0.937`.

This correlation work was descriptive. It did not rank features against forecast targets, and it did not directly determine which columns the models used. Correlation is not predictive importance or causal evidence. The later permutation stage was a separate supervised selection step.

## 2. Forecasting data and split contract

The controlled forecasting run uses 117 numeric registered features, shared train-fitted median imputation and standardization, and an eight-observation input window. Each target is the forward log return `log(close[t+h] / close[t])` on the canonical observation timeline. Windows stay within their chronological partition; training and validation targets are purged at boundaries so they mature before the next partition.

| Horizon | Training windows | Validation windows | Evaluation windows |
|---:|---:|---:|---:|
| 1 | 1,643 | 405 | 509 |
| 5 | 1,639 | 401 | 505 |
| 20 | 1,624 | 386 | 490 |

The correlation study's 2,063 rows and the model run's window counts refer to different units and eligibility rules: the first counts chronological raw development rows, while the latter counts horizon-aligned eight-row windows after split purging.

## 3. Permutation feature selection

For each horizon independently, the selector operated only on that horizon's training windows:

1. Split training windows chronologically: first 80% for fitting a `Ridge(alpha=100)` ranking model and last 20% for importance measurement.
2. Purge a number of fit samples equal to the forecast horizon before the ranking block, preventing selector-fit labels from overlapping the ranking period.
3. For each registered feature, permute that feature's complete eight-step history across ranking windows. Repeat five times and measure the increase in ranking-block RMSE relative to the unpermuted ranking baseline.
4. Rank by mean RMSE increase and retain the top 30 features. The same selected set is used by all 40 models for that horizon; no evaluation samples participate.

The selector's exact settings and per-feature mean/dispersion are in the run artifacts. This is a common, Ridge-derived feature ranking, not a separate importance ranking from each of the 40 candidate models. Top 30 was fixed for this experiment; feature count was not selected by validation.

| Horizon | Selector-fit rows | Purged rows | Ranking rows | Selector baseline RMSE |
|---:|---:|---:|---:|---:|
| 1 | 1,313 | 1 | 329 | 0.01342 |
| 5 | 1,306 | 5 | 328 | 0.03286 |
| 20 | 1,279 | 20 | 325 | 0.06562 |

### Highest-ranked features

| Horizon | Top five by permutation RMSE increase |
|---:|---|
| 1 | `gold_downside_variance_share_20`; `silver_silver_gold_correlation_120d`; `gold_cpi_mom_pct`; `gold_ohlc_close_location`; `gold_rsi_14` |
| 5 | `gold_downside_variance_share_20`; `silver_silver_gold_correlation_120d`; `gold_cpi_mom_pct`; `gold_vix_z252_lagged`; `silver_silver_vix_correlation_60d` |
| 20 | `gold_ema20_distance`; `silver_silver_gold_correlation_120d`; `gold_vix_z252_lagged`; `gold_cpi_mom_pct`; `gold_realized_volatility_60` |

The three selected lists overlap pairwise by 20 features (h=1/h=5), 14 (h=1/h=20), and 18 (h=5/h=20); 12 features are common to all three. Selection does not eliminate all redundancy: 4 of the 14 `|r| >= 0.90` pairs had both features selected at h=1, 5 at h=5, and 1 at h=20. This is expected because the selector ranks predictive contribution for its reference model and does not impose a correlation-redundancy constraint.

The run retains the frozen 117-column registry shape for model compatibility, setting the 87 unselected standardized columns to zero (the training-fitted standardized mean). HMM fitting uses a compact matrix containing the 30 selected features, avoiding degenerate covariance dimensions from constant excluded columns. All other feature-dependent models receive the same selected information; kernel and neural transformations operate after this mask.

## 4. Model fitting and information sets

The run refits 40 models at all three horizons, producing 120 model/horizon evaluation results. It includes classical regression and online learners, the Delta Rule/GDN/KDA/GDN-2 family, kernel and linear variants, HMM-conditioned models, and full-attention combinations with the delta, kernel, linear, and HMM paths. Exact model identifiers are listed in `results.csv`.

Each model reuses the best hyperparameters from its completed full-117-feature Optuna study. Those settings were not retuned after feature selection, so the experiment measures a top-30 feature refit at previously selected settings rather than each model's best attainable top-30 configuration. Neural models train on the training partition and use validation for early stopping (maximum 50 epochs, patience 5). The selected checkpoint is restored. HMM state count and other parameters come from the corresponding earlier Optuna selection; compact selected-feature fits use deterministic initial seeds and accept a fit only when its final likelihood change is within the HMM tolerance. The AutoGluon row in the 40-model table comes from the earlier Optuna configuration restricted to LightGBM. A separate follow-up fit used AutoGluon's `default` model portfolio, retained every leaderboard candidate, and scored each candidate separately; its protocol and decomposition are given in Section 6.

Online RLS, linear delta, kernel delta, and HMM + online delta update only after evaluation labels mature. Neural DeltaNet and attention hybrids remain fixed during evaluation. Thus the evaluation inputs and timestamps align, but update opportunities differ by model family. The zero-return baseline has no features and is a comparator; it is not retrained by feature selection.

## 5. Evaluation results

RMSE below is in return units; lower is better. MAE, validation RMSE after selection, selected configurations, selected epoch, feature IDs, and source trial number are in [results.csv](../../../reports/figures/gold_permutation_top30_v4/results.csv).

| Model | h=1 RMSE | h=5 RMSE | h=20 RMSE |
|---|---:|---:|---:|
| attention_delta_rule | 0.01511 | 0.03156 | 0.06045 |
| attention_deltanet2 | 0.01511 | 0.03154 | 0.06094 |
| attention_gdn | 0.01511 | 0.03158 | 0.06105 |
| attention_hmm_delta_rule | 0.01500 | 0.03207 | 0.06124 |
| attention_hmm_deltanet2 | 0.01498 | 0.03162 | 0.06112 |
| attention_hmm_gdn | 0.01499 | 0.03205 | 0.06123 |
| attention_hmm_kda | 0.01499 | 0.03200 | 0.06131 |
| attention_kda | 0.01511 | 0.03155 | 0.06101 |
| attention_kernel_delta_rule | 0.01498 | 0.03127 | 0.06092 |
| attention_kernel_deltanet2 | 0.01499 | 0.03137 | 0.06051 |
| attention_kernel_gdn | 0.01497 | 0.03131 | 0.06082 |
| attention_kernel_kda | 0.01498 | 0.03136 | 0.06127 |
| attention_linear_delta_rule | 0.01500 | 0.03140 | 0.05815 |
| attention_linear_deltanet2 | 0.01520 | 0.03187 | 0.06278 |
| attention_linear_gdn | 0.01506 | 0.03180 | 0.06166 |
| attention_linear_kda | 0.01500 | 0.03133 | 0.05815 |
| autogluon | 0.01501 | 0.03184 | 0.06222 |
| delta_rule | **0.01496** | 0.03106 | 0.05763 |
| gdn | 0.01498 | **0.03100** | 0.05794 |
| hmm | 0.01501 | 0.03174 | 0.06221 |
| hmm_delta | 0.01505 | 0.03164 | 0.06767 |
| hmm_delta_rule | 0.01496 | 0.03187 | 0.05794 |
| hmm_deltanet2 | 0.01497 | 0.03117 | 0.05887 |
| hmm_gdn | 0.01498 | 0.03126 | 0.05923 |
| hmm_kda | 0.01496 | 0.03136 | 0.05840 |
| kda | 0.01499 | 0.03103 | 0.05754 |
| kernel_delta | 0.01503 | 0.03172 | 0.06166 |
| kernel_delta_rule | 0.01504 | 0.03123 | 0.05990 |
| kernel_deltanet2 | 0.01504 | 0.03118 | 0.05951 |
| kernel_gdn | 0.01509 | 0.03118 | 0.05995 |
| kernel_kda | 0.01508 | 0.03120 | 0.05967 |
| linear_delta | 0.01503 | 0.03164 | 0.06368 |
| linear_delta_rule | 0.01526 | 0.03122 | 0.06233 |
| linear_deltanet2 | 0.01523 | 0.03127 | 0.06177 |
| linear_gdn | 0.01522 | 0.03148 | 0.06237 |
| linear_kda | 0.01522 | 0.03243 | 0.06178 |
| nadaraya_watson | 0.01501 | 0.03168 | 0.06177 |
| neural_deltanet2 | 0.01503 | 0.03107 | **0.05731** |
| online_rls | 0.01527 | 0.03208 | 0.06603 |
| ridge | 0.01501 | 0.03162 | 0.06048 |
| Zero-return reference | 0.01503 | 0.03186 | 0.06317 |

The h=1 winner's RMSE is 0.49% below zero return; h=5 is 2.70% below; h=20 is 9.28% below. These are descriptive differences on the existing holdout, not a significance test. The best model differs by horizon, and the same 30-feature experiment has not established a universally best model.

For context, the best full-feature RMSEs in the preceding tuned run were 0.01498 at h=1 (linear delta), 0.03161 at h=5 (linear delta), and 0.06039 at h=20 (HMM + online delta). The selected-feature winners are slightly lower, but both searches reuse a repeatedly examined holdout and the selected-feature models reused settings tuned on all 117 features. This comparison is not a controlled estimate of the effect of feature selection alone.

## 6. AutoGluon candidate decomposition

The earlier `autogluon` row in the 40-model table used a search configuration that supplied only the `GBM` family, which is why that saved predictor contained LightGBM alone. To answer the broader portfolio question, a separate follow-up used AutoGluon 1.6.1 with `hyperparameters="default"`, a 120-second fit limit per horizon, the same horizon-specific top-30 inputs, and the same frozen train/validation/evaluation windows. No evaluation rows were used to fit or choose the portfolio. AutoGluon retained nine individual candidates and its weighted ensemble for each horizon. This is a new candidate comparison, not a replacement of the earlier Optuna-selected `autogluon` result in the 40-model table.

| AutoGluon candidate | Type | h=1 RMSE | h=1 MAE | h=5 RMSE | h=5 MAE | h=20 RMSE | h=20 MAE |
|---|---|---:|---:|---:|---:|---:|---:|
| LightGBMXT | Tree | 0.015000 | 0.010790 | 0.031888 | 0.024276 | 0.062118 | 0.049450 |
| LightGBM | Tree | 0.015004 | 0.010850 | 0.031793 | 0.024151 | 0.067013 | 0.055631 |
| LightGBMLarge | Tree | 0.015015 | 0.010839 | 0.031821 | 0.024076 | 0.061825 | 0.049108 |
| CatBoost | Tree | 0.015017 | 0.010838 | 0.031923 | 0.024247 | 0.061822 | 0.049256 |
| XGBoost | Tree | 0.015015 | 0.010833 | 0.031690 | 0.023990 | 0.065237 | 0.052783 |
| RandomForestMSE | Tree | 0.015221 | 0.011046 | 0.032377 | 0.024882 | 0.064244 | 0.051546 |
| ExtraTreesMSE | Tree | **0.014983** | 0.010811 | 0.032230 | 0.024711 | 0.063412 | 0.051042 |
| NeuralNetTorch | Neural | 0.015270 | 0.010970 | **0.031633** | **0.023976** | 0.061725 | 0.048587 |
| NeuralNetFastAI | Neural | 0.015041 | 0.010778 | 0.031702 | 0.024017 | **0.061502** | **0.049222** |
| WeightedEnsemble_L2 | Ensemble | 0.014990 | **0.010757** | 0.031778 | 0.024158 | 0.065599 | 0.053381 |

Within this follow-up, the best individual candidate by evaluation RMSE was ExtraTreesMSE at h=1, NeuralNetTorch at h=5, and NeuralNetFastAI at h=20. The weighted ensemble did not have the lowest evaluation RMSE at any horizon; at h=20 it was worse than all nine individual candidates. This difference between validation leaderboard ordering and evaluation scores is a reminder that validation selection does not guarantee holdout wins.

The follow-up portfolio does not contain a linear or logistic candidate. The earlier project-level Ridge result is a separate scikit-learn baseline, not an AutoGluon member. Logistic regression is a classification estimator and was not applicable to this continuous-return regression target. The full candidate predictions, model files, validation leaderboards, and checksums are linked above.

## 7. Limitations and conclusion

- The correlation analysis and the permutation run are separate artifacts with different observation units and eligibility mechanics; correlation results are contextual diagnostics, not a filtering stage for this run.
- Permutation importance can divide or obscure importance among correlated features. One Ridge selector supplies a common ranking to every model; rankings may differ with model class, seed, ranking block, horizon, or market regime.
- Top 30 was predeclared for this run but not compared with alternative feature counts. The original Optuna parameters were selected using 117 features and were reused without retuning.
- Evaluation has 509, 505, and 490 samples per horizon. Repeated exploration of the same holdout means uncertainty and generalization are not established; no block-bootstrap comparison or multiple-comparison correction was performed here.
- The source feature builder lags features by one Gold observation, but source clocks and point-in-time availability remain unverified. These results are not evidence of deployable trading performance.

**Conclusion:** top-30 permutation selection produced encouraging benchmark RMSEs for some models, especially GDN-2 at h=20, and the same selected set makes within-horizon model comparisons straightforward. It does not yet establish that feature selection improves forecasting, because model settings were not retuned after selection and the holdout is not fresh. The next experiment should compare predeclared feature counts (for example 15, 30, 60, and all 117) inside nested chronological training/validation folds, retune each model within those folds, then evaluate once on a new untouched chronological period after source timing is verified.
