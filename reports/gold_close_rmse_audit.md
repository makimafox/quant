# Gold Close RMSE audit

Audit date: 2026-11-23  
Primary source run: `reports/models/gold/ab-suite-2026-11-23-skip-delta-capped-v1/runs/baseline`  
Status: retrospective exploratory audit; underlying source timing remains unverified.

## Executive summary

**Verdict: `SCALING_OR_UNIT_ERROR`.** The suspicious value near `0.01` is not a Gold close-price error in USD/oz. The 2026-11-23 leaderboard and plot source `return_rmse`, whose target is a forward log return. The H1 Autogluon value is `0.015167` (dimensionless log-return units), which was displayed as a small decimal and can be mistaken for a price metric. The model does not train on raw future Close. It predicts `ln(Close[t+h] / Close[t])`; the corresponding price forecast is reconstructed as `Close[t] * exp(predicted_log_return)`.

On the saved held-out real-data predictions, the reconstructed Autogluon close-price RMSE is **$65.12/oz (H1), $136.93/oz (H5), and $271.34/oz (H20)**. Compared on the exact same rows against last-close persistence, it is marginally better at H1 and H5, and worse at H20. The large price-level R² values mainly reflect the strong common trend in price levels and should not be read as proof of strong forecast skill.

This audit re-scored the existing saved model predictions against the exact snapshot timeline and verified target returns for every held-out sample. It did not refit the 51 saved model fits. The real snapshot and empirical predictions are present locally; the stricter Phase 83 price tournament separately remains marked `EMPIRICAL_EXECUTION_BLOCKED` because source/model/target eligibility evidence is incomplete. No synthetic data were used for the empirical scores below.

## Pipeline trace

| Stage | Code / evidence | Verified behavior and risks |
|---|---|---|
| Raw Gold prices | Run artifact `training/benchmark_timeline.csv`; constructed by `src/quant/models/gold_benchmark_data.py::_canonical_inputs` | Canonical ordered observations with `observation_date` and `gold_close`; 2,573 rows, 2016-12-01 through 2026-11-19. Gold prices are USD/oz in this dataset. Snapshot hash recorded below. |
| Feature engineering | `src/quant/models/gold_benchmark_data.py::load_benchmark`; `src/quant/models/gold_macro/training.py::_load_expanded_batches` | Model uses windows shaped `(n, 8, selected_features)` (8 observations, selected count 30); features are shifted by one Gold observation before model windows are formed. Feature preprocessing (imputation/standardization) uses training fit rows; see `gold_benchmark_data.py` and `gold_macro/training.py`. No target Close column is passed as a model input. Source release/bar availability is still not independently established. |
| Target | `src/quant/models/gold_benchmark_data.py::load_benchmark` | `target[i] = log(closes[i+h] / closes[i])`, for h = 1, 5, 20; target is a dimensionless forward log return, not Close, Close difference, or normalized Close. |
| Split | Run `training/settings.json`; canonical split in saved run | Chronological split: train begins at 0, validation at 1643, evaluation at 2056, exclusive end 2573. The split protocol records horizon purging; held-out evaluation prediction rows start at sample ID 2063 after window warmup. Test dates run through 2026-11-19. |
| Scaling | `src/quant/models/gold_benchmark_data.py`; `src/quant/models/gold_macro/training.py`; `src/quant/models/gold_permutation_feature_run.py::predict_one` | In this suite, StandardScaler is used for features, not the raw-price target. Neural model targets are divided by a training standard-deviation scale and `predict_one` multiplies predictions back by that scale. Saved `autogluon` model predictions are in log-return units; there is no Close-price inverse scaler to apply. Price reconstruction is exponential return inversion. |
| Model prediction | `src/quant/models/gold_macro/training.py::run`; saved `training/predictions.csv` | `actual` and `prediction` are forward log returns. The saved run reports H1 Autogluon return RMSE = 0.0151670885164; the RMSE formula is square-root mean squared aligned residual. |
| Price scoring | `src/quant/models/pipeline.py` and `src/quant/eda/features/benchmark/evaluation.py::compute_price_metrics` | Price metrics reconstruct actual and predicted levels from the origin close and log return. Independent audit recomputed prices directly from the canonical run timeline and scored the same prediction IDs. |

### Horizon and target alignment

For each saved test prediction, the audit checked:

```text
saved actual == log(timeline.gold_close[sample_id + horizon]
                    / timeline.gold_close[sample_id])
saved observation_date == timeline.observation_date[sample_id]
```

Both checks passed for every model row at all horizons. Autogluon alignment checks had maximum absolute return difference **0** at H1 (N=509), H5 (N=505), and H20 (N=490). The timeline index, not the filtered feature-row offset, defines the target horizon.

Representative H1 rows:

| Input date | Input close USD/oz | Target date | Target close USD/oz | Horizon |
|---|---:|---|---:|---:|
| 2024-11-28 | 2650.350 | 2024-12-01 | 2638.955 | 1 |
| 2024-12-01 | 2638.955 | 2024-12-02 | 2643.885 | 1 |
| 2024-12-02 | 2643.885 | 2024-12-03 | 2650.220 | 1 |

Full real-observation target/prediction exports and first/last/extreme-error samples are under `reports/gold_close_rmse_audit/`.

## Findings

| Classification | Finding | Evidence / severity |
|---|---|---|
| `VERIFIED_CORRECT` | The reported `return_rmse` is calculated on forward log returns and uses the usual RMSE formula. | `src/quant/evaluation/metrics.py::forecasting_metrics`; independent recomputation from saved predictions matches the reported H1 `0.0151670885164`. This is correct for return forecasts, not USD price scoring. |
| `CONFIRMED_BUG` (reporting) | The figure/report naming could be read as if RMSE described close price even though the source field is `return_rmse`. | `scripts/plot_gold_all_models_equity_rmse.py` now labels curves `return RMSE` and names log-return RMSE in both chart headings. The original generated figure files were preserved as the pre-fix result record; the separate audit plots show price forecasts in USD/oz. No model or evaluation behavior was changed. |
| `VERIFIED_CORRECT` | The saved training prediction `actual` values align to true future close returns at the stated horizons. | Matched all saved test predictions against the run's canonical timeline; zero max difference and matching origin date at H1/H5/H20. |
| `VERIFIED_CORRECT` | Last Close and zero-return baselines are identical in quoted-price units. | Both predict the origin Close, so one unique persistence baseline is reported. |
| `VERIFIED_CORRECT` | In the 2026-11-23 report, `base_rmse == return_rmse` for the no-online-update baseline run is expected. | `base_rmse` comes from `base_prediction` before online correction; with `online_update_policy=none`, `prediction == base_prediction`. It does not mean the model was compared to zero return. |
| `POTENTIAL_RISK` | Historical point-in-time feature availability is not fully verified. | Run and data contracts classify the result as exploratory/unverified; macro/COT release times and market bar close availability are not proven. The feature shift and chronological split alone do not establish source-clock leakage freedom. |
| `NOT_VERIFIED` | A clean, independently eligible Phase 83 benchmark execution. | `research/quant/phase83/agents/models/model_tournament_configuration.json` explicitly says empirical execution, fitting, scoring, and predictions were blocked by eligibility. This audit scores the existing authorized real snapshot's saved predictions instead. |
| `VERIFIED_CORRECT` | No test-label fitting or target/feature scaling confusion was found in the traced saved run path. | Train/validation/evaluation are chronological, target scalers are not shared with feature scalers, and price reconstruction occurs in USD/oz after predictions. This is limited to inspected code/artifacts and does not certify upstream data timing. |

## Benchmark results

Autogluon is the representative existing model row because it is present for all three horizons in the original run. All metrics use the identical held-out sample IDs for the model and baselines within each horizon. The original return RMSE and reconstructed price metrics are both shown to make the units explicit.

| Model | Horizon | Original return RMSE (log-return units) | RMSE (USD/oz) | MAE (USD/oz) | R² (price level) | N |
|---|---:|---:|---:|---:|---:|---:|
| Last Close / zero return | 1 | — | 65.1775 | 44.5142 | 0.991389 | 509 |
| Autogluon | 1 | 0.0151671 | 65.1191 | 44.4582 | 0.991405 | 509 |
| Training mean price | 1 | — | 2296.0348 | 2185.9626 | -9.685813 | 509 |
| Last Close / zero return | 5 | — | 139.3675 | 101.5215 | 0.959967 | 505 |
| Autogluon | 5 | 0.0323124 | 136.9271 | 99.5848 | 0.961357 | 505 |
| Training mean price | 5 | — | 2305.1983 | 2197.4424 | -9.952370 | 505 |
| Last Close / zero return | 20 | — | 266.4629 | 205.4259 | 0.842774 | 490 |
| Autogluon | 20 | 0.0642394 | 271.3446 | 211.2716 | 0.836960 | 490 |
| Training mean price | 20 | — | 2341.4751 | 2242.9694 | -11.140345 | 490 |

Training mean price is the mean canonical Gold Close strictly before the evaluation boundary (excluding the horizon purge). Price-level R² is supplied per request, but price levels are strongly trended; compare forecast errors with persistence instead of interpreting that R² as standalone evidence of skill. Other saved models' matched-sample price scores are in `reports/gold_close_rmse_audit/benchmark_metrics.csv`.

### Prediction-level inspection

The required first 20, last 20, largest 20, and smallest 20 absolute-error rows were exported for each horizon. At H1, first prediction (2024-11-28 → 2024-12-01) forecast $2651.22 vs actual $2638.96 (absolute error $12.27). The last H1 prediction (2026-11-18 → 2026-11-19) forecast $3626.36 vs actual $3538.19 (error $88.18). The largest H1 error was $471.25 (2026-01-28 → 2026-01-29); the smallest was $0.016 (2025-03-03 → 2025-03-04). Predictions are neither copied from the target nor near-perfect over the full held-out window; the H1 sample prediction values differ materially from actual prices.

Actual-vs-predicted and residual plots:

- `reports/gold_close_rmse_audit/actual_vs_predicted_residual_h1.png`
- `reports/gold_close_rmse_audit/actual_vs_predicted_residual_h5.png`
- `reports/gold_close_rmse_audit/actual_vs_predicted_residual_h20.png`

Prediction CSVs include `input_date`, `target_date`, `horizon`, input/actual/predicted USD closes, absolute and squared errors, and persistence-baseline errors. Separate files hold first/last/largest/smallest samples.

## Scaling and metric audit

- Return RMSE is `sqrt(mean((prediction - actual) ** 2))`, on finite, aligned 1D return arrays (`src/quant/evaluation/metrics.py::forecasting_metrics`).
- Price reconstruction is `origin_close * exp(log_return)` (`src/quant/eda/features/benchmark/evaluation.py::reconstruct_price_levels`). The audit independently reconstructs using canonical future closes and saved predicted returns.
- Features are standardized using training-only statistics in the relevant preprocessing code. The audited target is not a standardized close. For neural models the target is scaled by the training target standard deviation and model output is multiplied by that scale in `predict_one`; the saved forecast is back in log-return units.
- R² and MAE/RMSE were recalculated from vectors of exactly equal lengths; no broadcasting, NaN mask, or cross-horizon aggregation is used in the audit script.
- Existing unit tests cover manually computed price RMSE and horizon target alignment. No implementation calculation bug was confirmed, so no production metric code was changed.

## Leakage and integrity limits

Verified: chronological split; saved setting records horizon purging; model windows consume 8 observations; base features are shifted by one Gold observation; target closes map exactly to canonical indices; test predictions correspond to evaluation rows, not train labels; feature preprocessing fits on training rows. The target `Close[t+h]` is not included as an input column, and predictions are saved separately from actual values.

Not proven: point-in-time publication/availability of macro and COT observations, exact market bar end times, executable Gold prices, or all upstream source clocks. Therefore no claim of fully leakage-free economic evaluation or production-grade out-of-sample forecasting is made. The held-out period is a retrospective exploratory block and has already been examined in the research process.

## Commands and verification record

Commands executed:

1. `python scripts/audit_gold_close_rmse.py` — completed; emitted matched-sample USD metrics, prediction exports, inspection slices, and three plots from the existing real snapshot and saved predictions.
2. `pytest -q tests/eda/test_phase83_price_tournament_runner.py tests/eda/test_phase85_temporal_alignment.py tests/eda/test_phase85_model_execution.py` — collection failed because the default Python did not have `quant` on its import path.
3. `PYTHONPATH=src pytest -q ...` — collection failed because the default Python environment lacked SQLAlchemy.
4. `.venv/bin/pytest -q ...` — collection failed because repository root was missing from import path (`research` module not found).
5. `PYTHONPATH=.:src .venv/bin/pytest -q tests/eda/test_phase83_price_tournament_runner.py tests/eda/test_phase85_temporal_alignment.py tests/eda/test_phase85_model_execution.py` — **23 passed** in 1.14s.

The five test files were not changed; existing tests already cover manual price metric calculations, distinct return/price units, and target alignment over H1/H5/H20. No training command was rerun because the original saved predictions suffice to reproduce the reported return RMSE and the raw-price metrics, while the strict Phase 83 protocol marks independent empirical execution ineligible.

Source artifact fingerprints:

- `training/predictions.csv`: `41aaac814cafacca7e9a6cc98d8ab6c511d9958b348373175e39846aafeca6b5`
- `training/benchmark_timeline.csv`: `6eba5775ad1def3d911f94927c535bf1bf5f83deccbf85920413892efe3eee56`

## Final verdict

`SCALING_OR_UNIT_ERROR`

The value near 0.01 is a valid RMSE **in forward log-return units**, not in USD/oz. The target is genuinely future close expressed as a log return and correctly indexed to the canonical timeline. Converting saved forecasts back into quoted close levels yields RMSEs in tens to hundreds of USD/oz. The model offers only small gains over last-close persistence at H1/H5 and loses at H20. The main confirmed problem is ambiguous reporting/interpretation of return RMSE as a close-price RMSE; no model target-alignment or RMSE formula bug was found.
