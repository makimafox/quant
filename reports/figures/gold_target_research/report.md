# Gold target and forecast calibration research

## Run status

**Classification: `BLOCKED_BY_VALIDATION`.** This phase has not run on the Gold dataset. Phase 86 records the mixed-source cohort as `RESTRICTED` and says no common source-specific authorization covers target construction, model training, or evaluation. Phase 87 consequently records no eligible predictive dataset. This restriction is a source-rights control; it is separate from source timing. No Point-in-Time Data Validation was performed, and source timing remains `SOURCE_TIMING_UNVERIFIED` as requested.

No Gold rows were loaded for this phase. No targets, predictions, model scores, calibration fits, or empirical metrics were produced. The existing Stable-30 report is a prior exploratory result and is not evidence for the target variants in this phase.

## Implemented analysis primitives

`src/quant/models/target_research.py` now provides source-agnostic helpers for H-step raw returns, lagged ex-ante volatility normalization, direction labels, future realized volatility, persistence/rolling/EWMA volatility baselines, frozen purged inner walk-forward folds, raw-unit forecast inversion, regression/classification/volatility/quantile metrics, calibration mappings, training-derived volatility regimes, development-only distribution/autocorrelation tables with deterministic CSV output, regime-level return metrics, and strict temporal-partition assertions. The historical-mean return baseline must be supplied from training data; the scorer does not derive it from evaluation labels.

Focused synthetic contract tests passed: **9 passed**. These tests verify helper behavior only; they are not an empirical Gold experiment and do not satisfy the target, calibration, nested-selection, regime, or figure deliverables.

## Required evidence to resume empirical work

The current project authorization records require source-to-row provenance and source-specific written permission covering transformation, target construction, model training, testing/evaluation, selection/ablation, and retention for every source in the mixed cohort. They also identify unresolved TradingView/FRED restrictions, Yahoo rights/lineage, and CFTC retrieval/reuse/attribution evidence. Until that record is reconciled into the source-scoped registry, the empirical artifacts listed in `manifest.json` remain unavailable.

## Protocol retained for the next eligible run

- Targets: raw log return, ex-ante volatility-normalized return, direction, future realized volatility, and return quantiles at H1/H5/H20.
- Strict development boundary: each target must satisfy `origin + horizon < 2064`.
- Use chronological nested folds and horizon-aware purging; fit preprocessing, target parameters, model selection, and calibration using training partitions only.
- Keep the previously inspected holdout out of target selection and calibration. Report historical folds as exploratory.
- Compare only within task on aligned origins, against task-appropriate simple baselines; report fold-level metrics and dependence-aware paired uncertainty where feasible.
- Keep predictive performance primary. Any sign-based trading diagnostics remain optional and exploratory.

