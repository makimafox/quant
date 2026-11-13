# Phase 19.1 — Warehouse Training Pipeline

**Decision:** `EMPIRICAL_TUNING_BLOCKED_SOURCE_USE`  
**Run:** [`2026-11-07_22-04-55_phase19_1_training`](../../reports/figures/2026-11-07_22-04-55_phase19_1_training/)  
**Classification:** exploratory design; no Phase 19.1 empirical result.

## Decision and source gate

The warehouse source-use gate ran before any warehouse loader was imported or called. The source evidence available in the project still identifies XAUUSD as TradingView-labeled (`market_prices`, daily interval); the warehouse has no permission fields, and the project notes do not contain separate permission covering model training and testing. No scoped, hash-verified authorization record was present. Required evidence is written provider permission, institutional license terms, or qualified review that explicitly covers ML training/testing of this source, recorded with its scope and evidence-file hash in `docs/source_use/xauusd_ml_authorization.json`.

Accordingly, **no warehouse observations were loaded** and no empirical fitting, tuning, predictions, or metrics were produced. The user's approval to execute Phase 19.1 does not alter the unresolved source-use evidence. No synthetic result below is a market result. Earlier Phase 15.3 findings and limitations remain unchanged.

## Implemented pipeline

`src/quant/eda/phase19_offline_training.py` provides one command:

```sh
PYTHONPATH=src python -m quant.eda.phase19_offline_training --run
```

It reads the authorization and project lineage notes first. Without scoped, hash-verified evidence, it writes the frozen protocol, source-gate result, blocked run summary and artifact manifest, then performs software-only verification using generated bars labeled `SYNTHETIC_TEST`. The gated empirical branch uses the established `quant.data.warehouse.load_market_prices` access layer and validates XAUUSD source/provider/interval, unique chronological dates, and finite positive coherent OHLC before building targets or fitting.

The experiment reuses the Phase 15.3 fixed 12-feature panel and three existing daily HAR proxies. It predicts cumulative forward squared log returns for h=1/5/20 native observations, with information through the assumed completed origin bar t and target starting at t+1. The frozen development label boundary is exclusive at 2024-11-20 UTC. The source date labels are not authenticated event/availability clocks, so the result would remain exploratory and would not establish Verified PIT.

For each horizon and outer fold, Ridge tunes the five declared alpha values; ElasticNet tunes those five alphas crossed with three l1 ratios (15 configurations). Both use median imputation and standardization fit only on the current training fold, regress log variance, and map predictions back to positive variance with the fixed clipping limits. Inner-fold QLIKE selects settings; outer folds estimate development-sample performance. The fixed EWMA(0.94) baseline is recursed through the same origin. Predictions are paired by horizon, outer fold, origin, and target endpoint. Candidate-minus-EWMA QLIKE, RMSE/MAE, fold deltas, coefficient nonzero frequencies, configuration outcomes, and six-comparison familywise moving-block-bootstrap intervals are implemented. Any development-sample improvement requires a negative paired mean, the longest registered block's familywise interval entirely below zero, and a negative effect in at least two outer folds; otherwise it is `INCONCLUSIVE`.

When permission is available, the code freezes exact outer/inner indices and purges, data fingerprint, protocol and code fingerprints before fitting. The blocked run cannot include empirical fold geometry because even reading those observations is gated. No local feature/label CSV, external source, or synthetic fallback enters the empirical path.

## Software-only verification

The canonical run reports `SYNTHETIC_TEST`, 2,694 matched fixture rows checked across horizons 1/5/20 and three outer folds per horizon. It persists only a verification checklist, not synthetic predictions, QLIKE values, selected models, or market metrics. The fixed 20-configuration grid, fold-local preprocessing, target-end alignment, matched key uniqueness, positive forecasts, paired bootstrap path, and freeze-before-fit sequence were exercised.

Six focused tests passed:

- source gate blocks before warehouse loading;
- fixed grid and train-only imputation;
- outer and inner purging of overlapping labels;
- feature invariance to perturbations after the forecast origin;
- end-to-end synthetic alignment and matching checks;
- deterministic paired block bootstrap.

Compilation and `git diff --check` also pass. No pre-existing or unrelated files were reset or cleaned.

## Online plan remains design-only

Frozen inference would read the same warehouse only after a completed daily update, validate schema and watermark, apply versioned preprocessing/model files, and log model version, feature version, input watermark, origin, horizon and output. It should reject stale, duplicate, missing, or out-of-contract inputs. Monitor missingness/drift, data latency, prediction validity, and QLIKE only after labels mature.

Retraining stays offline and predeclared. Train only on immutable warehouse snapshots after the full target horizon is available; compare each candidate against the frozen model and EWMA before any version change, retain rollback artifacts, and disable on broken lineage, invalid inputs/forecasts, or sustained predeclared deterioration. No service, schedule, broker, signal, deployment or automatic promotion was created. Date-grain observations and unauthenticated completion/known-at/revision clocks make online operation non-executable until those contracts and source-use permission are established.
