# Phase 19 — Offline Training and Online Model Plan

**Decision:** `EMPIRICAL_TUNING_BLOCKED_SOURCE_USE`  
**Run:** [`2026-11-07_12-09-56_phase19_training`](../../reports/figures/2026-11-07_12-09-56_phase19_training/)  
**Classification:** `UNVERIFIED_EXPLORATORY_REAL`; not independently validated; not for trading.

## Offline result

No empirical observations were loaded, no model was fit, and no hyperparameter configuration was scored. The project checkpoint records that the warehouse's XAUUSD lineage is TradingView-labeled, that the warehouse has no license/permission fields, and that separate ML-use authorization remains unresolved. Warehouse storage and the research setting do not resolve this evidence gap. The Phase 19 runner therefore stopped before calling any data loader. There are no Phase 19 predictions, losses, selected parameters, metrics, or figures; historical Phase 15.3 outcomes remain historical and are not Phase 19 evidence.

The frozen candidate matrix reuses the twelve Phase 15.3 feature IDs (`abs_return`, `squared_return`, `parkinson_variance`, `garman_klass_variance`, `rogers_satchell_variance`, `log_range`, `log_body`, `log_gap`, `realized_variance_5`, `realized_variance_20`, `volatility_of_variance_20`, `ewma_variance_094`) and the existing daily HAR proxies (`daily_variance_1`, `daily_variance_mean_5`, `daily_variance_mean_20`). No feature formula or source was added. Targets remain cumulative forward squared log returns for horizons 1, 5, and 20 native observations; origin information ends at completed observation t, and the target begins at t+1. The frozen development label cutoff remains exclusive at 2024-11-20 UTC.

The reusable training primitive is `quant.models.offline_volatility_training.select_and_fit_outer_fold`. It uses the declared five Ridge alpha values and fifteen ElasticNet alpha/l1-ratio combinations. Median imputation and standardization are fit by each fold's own pipeline. Hyperparameters are chosen by pooled inner-fold QLIKE on log variance targets, then refit on the outer training partition. The calling experiment owns chronological fold indices and must supply interval-purged nested folds. The runner is `PYTHONPATH=src python -m quant.eda.phase19_offline_training --freeze-and-gate`; its implemented command writes only a frozen protocol, source gate, blocked run summary, and hashes. It has no empirical-data bypass.

The planned paired comparison uses fixed EWMA(0.94), exact `(horizon, fold, origin, target_end)` matching, and candidate-minus-EWMA QLIKE. An improvement would require a negative paired mean, a familywise interval wholly below zero, and no single-fold-only effect. That criterion was not evaluated. Phase 15.3 remains the latest matched variance benchmark; Phase 19 selected no feature or model.

## Online design (not executable)

### Frozen-model inference

1. Read only the existing warehouse through its established access layer after a completed daily update.
2. Validate symbol and schema, unique date key, OHLC constraints, feature IDs/version, missingness limits, and strictly advancing input watermark. Reject stale, duplicate, incomplete, or out-of-contract inputs.
3. Apply the exact saved preprocessing and model artifact. Emit prediction metadata containing model version, feature-registry version, input watermark, forecast origin, horizon, target definition, and prediction. Keep output internal and research-only.
4. Record each input snapshot identity, code/configuration hash, model artifact hash, and result status for replay and rollback.

### Retraining and monitoring

Online learning is deferred. A future offline retrain can use only an immutable warehouse snapshot and a predeclared cadence. A row can enter training only after every target observation through t+h is present and its availability is established; overlapping immature labels must never update model weights. Compare a candidate with the frozen prior model and EWMA on matured, exact-key observations before version promotion. Monitor feature missingness and distribution drift, data-watermark lag, prediction validity, and mature-label QLIKE. Disable or roll back a version on schema/source changes, stale or incomplete inputs, invalid forecasts, broken lineage, or a predeclared sustained loss deterioration. Keep the prior artifact available for rollback.

The current warehouse provides date-grain rows and does not authenticate bar-close, known-at, or revision clocks. Thus a completed daily update, safe inference origin, and label maturity cannot yet be operationally established. The design must not be deployed until those clocks, source-use permission, immutable snapshot/version semantics, and operational ownership are documented. No service, schedule, trading signal, or broker connection was created in this phase.

## Verification record

- Metadata-only run summary confirms zero observations loaded, zero fits, zero scored configurations, and no prediction or metric files.
- The run's manifest covers its frozen protocol, source-gate record, and run summary; it contains no data or score artifacts.
- The Python modules compile, the runner's explicit freeze-and-gate command completed, and the fixed grid has 20 configurations.
- No tests were added or run, and no empirical input file or warehouse observation query was used.
- Source and timing limitations remain: `UNVERIFIED_EXPLORATORY_REAL`, not independently validated, not Verified PIT, and not for trading.
