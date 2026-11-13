# Phase 83 — Gold Forecasting Tournament

## Result

Phase 83 completed parallel market, macro, and COT/cross-asset feature work on a single repeatable-read, read-only warehouse cohort, `787:787:`. The catalog contained one non-system schema and five relations. All five relation hashes match the Phase 80 source hashes; no raw rows were persisted, downloaded, or written back.

The existing model execution gate remains `INELIGIBLE`. The source-use authorization hash is unchanged and permits descriptive statistics, feature engineering, and reproducibility only. No independently eligible model source was found among the five relations. PIT availability, target construction permission, model-operation permission, and an unexposed evaluation interval remain unmet in the existing evidence. Phase 83 therefore has **no empirical forecasts, scores, baseline comparison, feature ablation, or model winner** for horizons 1, 5, and 20.

The Phase 72 runner was called in dry-run mode for all three horizons. Every run stopped before calling a data supplier, constructing targets, fitting, or scoring. The existing runner now has the Phase 83 price-return adapters and quoted-price MAE/RMSE path, covered by synthetic software tests; these were not used for empirical scoring. No `walk_forward_predictions.parquet` was created; a status artifact records why.

## Parallel feature results

- **Market (12,706 source rows; five instruments):** three trailing transformations were implemented and tested: 20-return downside/upside semivariance ratio, 20-transition sign persistence, and top-two absolute-return share. All are descriptive. The semivariance ratio is deferred from the XAU tournament because it has same-cohort Pearson `r=-0.852` (`n=2,562`) with the existing 20-row momentum feature. The other two remain candidates pending operation eligibility; low descriptive correlations do not show predictive contribution.
- **Macro (6,380 rows; CPIAUCSL, DFF, DFII10):** three new features were built with prior-only windows or exact-date matching: 12-month CPI inflation, prior-60-native-row level z-scores, and an exact-date DFII10-minus-DFF spread. Coverage is source-specific and sparse for real yields. Observation dates are not release or first-availability clocks, so these features remain excluded from prediction-time inputs.
- **COT (522 GOLD reports):** commercial net/OI pressure change over four reports and a speculative net/OI robust extreme against the preceding 52 reports were added. Report/publication timing remains unknown.
- **Cross-asset (2,582 common market dates):** a trailing 60-common-return XAU/XAG correlation regime was built. Exact common date labels do not verify synchronized availability at a prediction cutoff.

Outputs stay family-local. The derived composite table has partial lineage and no independent model-use permission; the daily view duplicates that table. Neither entered candidate inputs. No Phase 82 matrix from snapshot `783:783:` or `787:787:` was joined; Phase 83 transformations were recomputed against the newly inventoried `787:787:` relations.

## Evaluation design

The frozen protocol uses the target `y(t,h)=ln(C[t+h]/C[t])`, horizons 1/5/20, and reconstructs price as `C[t] * exp(y_hat)`. Price MAE is the primary rank metric. Models are grouped into random walk, training mean, regularized linear, random forest, and boosted trees (LightGBM 4.7.0). Walk-forward splits are chronological, expanding, horizon-purged/embargoed, and require train-only preprocessing. The eight ablation groups include no engineered features, each requested family combination, full eligible, and development-selected subsets. Feature selection is nested within development folds and uses inner-validation price MAE; model rankings and uncertainty were not computed because the gate blocked execution.

The protocol was written after descriptive candidate screening but before any model outcomes. That timing is recorded explicitly. The existing runner’s final-test exposure requirement remains in force; previously examined dates cannot be described as an untouched holdout. This is forecast evaluation, not a trading-strategy or profitability backtest.

## Verification and artifacts

Focused feature, target, snapshot, runner, split/purge, preprocessing, adapter, metric, selection, and hash checks are recorded in `research/quant/phase83/software_verification.json`. The Phase 83 adapter and price reconstruction path passed synthetic software tests; no synthetic tournament scores were produced. Selection groups and nested-selection rules are specified, but the nested tournament itself was not executed. The independent audit records artifact hashes and limitations.

The only figure is a descriptive candidate-coverage/redundancy figure. No predictive figure was generated. The Phase 83 reproducibility manifest covers input evidence, source hashes, feature matrices, code, tests, protocol, and report; audit artifacts are explicitly excluded to prevent circular hashes.

## Resume condition

Resume empirical work only when the existing operation-specific target/model gates pass for a named source and its prediction-time availability is supported, and when the required evaluation exposure condition is met. Do not weaken the existing gates. Once eligible, run the implemented adapters through the existing benchmark runner and preprocessing/split utilities; do not create a second training framework.
