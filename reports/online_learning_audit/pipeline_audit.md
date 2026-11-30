# Gold online-learning pipeline audit — execution graph

Status: investigation in progress. This is a reconstruction of the saved run, not an independent sign-off.

```text
Raw source snapshot -> Gold/Silver/market feature builders -> frozen dataset X.csv,
metadata.csv, canonical_timeline.csv, development_split.json
  -> _canonical_inputs: verify and align feature rows onto Gold timeline
  -> load_benchmark: frozen timeline boundaries and train-fitted median/scaling;
     construct 8-observation windows and log(close[t+h]/close[t])
  -> per-horizon train-only permutation ranking (internal chronological split)
  -> selected 30-feature mask; other positions zero in 117-dimensional windows
  -> fit each base model using training and validation-selected settings
  -> predict the entire evaluation batch (four base models run matured-label
     online updates inside their own batch prediction functions)
  -> for each saved base forecast sequence, replay sequential residual updates
     from prior evaluation labels matured at or before the forecast origin
  -> online forecast = saved base forecast + current residual prediction
  -> serialize per-row predictions, per-model RMSE/MAE, and manifests.
```

The provisional graph's sequence differs: training data have already been materialized before this runner executes; splitting boundaries are defined on the canonical timeline, and preprocessing is fitted on training rows before windows are formed. Feature selection is an additional training-only step. Base forecasts are generated as complete arrays first, not by the residual loop invoking the base model per event. Four base forecasters internally process matured evaluation labels in chronological order. The residual loop consumes the persisted historical base forecasts; its learner is separate for each model and horizon. This is prequential residual adaptation on the frozen evaluation partition, not rolling retraining or an expanding-window refit of the batch models. Offline model hyperparameters were chosen by prior Optuna validation runs; the selected-feature refit uses validation for neural early stopping. The prior holdout has already been inspected and is not an untouched confirmatory test.

Key source entry points:

- `src/quant/models/unified_research_pipeline.py:_canonical_inputs` (line 127): loads and validates canonical timeline and original feature-row identities.
- `src/quant/models/gold_benchmark_data.py:load_benchmark` (line 69): verifies contract and registry hashes, computes train-only median/mean/scale, reconstructs canonical windows, horizon targets and splits.
- `src/quant/models/gold_permutation_feature_run.py:permutation_ranking`, `apply_mask`, `fit_one`, `predict_one`, `run` (lines 51, 90, 194, 224, 254): common per-horizon selected mask, model dispatch and base output.
- `src/quant/models/gold_optuna_early.py:MODELS` (line 36), `gold_full_attention_optuna.py:MODELS` (line 22), and `gold_attention_classical_optuna.py:MODELS` (line 26): 40-model registry.
- `src/quant/models/gold_optuna.py:rls_forecast`, `fit_model`; `tune_gold_delta.py:features_for`, `online_forecast`; `hmm_delta.py:regime_delta_forecast`: existing online base models.
- `src/quant/models/gold_online_pipeline.py:online_residual_forecast`, `run` (lines 21, 54): normalized LMS on saved residuals, serialization and manifest.
- `src/quant/models/metrics.py:forecasting_metrics` (line 9): reported metrics.
- `src/quant/models/gold_optuna.py:SEED` (line 33), the seeded permutation generator, seeded neural trainers, and runtime version records govern reproducibility; exact deterministic parity remains to be independently checked.

Feature construction enters through `src/quant/models/gold_dataset.py:build_model_feature_matrix` and `build_gold_model_dataset`, using the Gold feature builder `src/quant/features/gold.py:build_gold_features` and the project Silver and market feature builders. Model family formulas and replay evidence are recorded in `algorithm_validation.md`. All saved outputs must be treated as exploratory, with source availability and bar-close times unverified.

### Source-availability implementation versus frozen evidence

The feature builder contains conservative *code-level* timing rules: cross-market rows are treated as available one calendar day after their source observation and expire after four days; DFII10 and DFF are delayed one day and expire after ten days; CPI month labels are delayed 45 days and expire after 75 days; COT uses a source release/availability column plus one day when present, otherwise a seven-day report-date proxy, and expires after 21 days. The model matrix then shifts the full feature row by one Gold observation. CPI is explicitly marked `latest_vintage_not_first_release` in the builder. These rules describe intended joins, not verified historical release times or vintage reconstruction.

The frozen dataset `metadata.csv` retains only row-level `feature_observation_date`, `timing_status`, and `feature_known_at_status`; it does not retain per-source availability dates, publication timestamps, bar-close timestamps, or first-release vintage identifiers. Every row is labelled `UNVERIFIED_OBSERVATION_LABEL` / `ONE_GOLD_OBSERVATION_LAG_SOURCE_CLOCKS_UNVERIFIED`. In the actual shared selected panel, h=1 uses 10 Gold-native, 17 cross-market/Silver, and 3 macro-derived features; h=5 uses 10, 15, 4, and one COT-derived feature; h=20 uses 12, 13, and 5. Thus source-clock uncertainty affects selected predictors at every horizon. The implementation's delays reduce obvious same-date leakage risk, but the artifacts cannot prove point-in-time availability or eliminate revision leakage. See `feature_timing_evidence.csv` and `feature_timing_summary.json` for the frozen row checks and selected feature IDs.
