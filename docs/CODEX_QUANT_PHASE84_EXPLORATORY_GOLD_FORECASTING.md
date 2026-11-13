# Phase 84 — Exploratory Gold Forecasting

## Research result

Phase 84 completed a fresh, read-only inventory and built descriptive feature families on one warehouse cohort (`787:787:`). It did **not** produce empirical forecasts or model-comparison results. The existing runner rejected all three horizons before the data supplier was called because the structured operation/target authorization is unresolved and required execution gates remain unsatisfied. No targets, model fits, scores, predictions, ablations, importance, or error analyses were created. No gate or authorization logic was changed.

The owner statement in `EDA_MISSION.md` says that PostgreSQL ML training, testing, and evaluation are already authorized. The structured record `research/features/data_use_authorization.json`, however, lists only feature engineering, descriptive statistics, and reproducibility analysis, and the Phase 74/82 controls still mark target/model operations unresolved. The existing benchmark runner consumes those controls and has no exploratory override for exposed history or unknown PIT. Phase 84 preserves that conflict rather than treating one record as a silent override.

## Warehouse and cohort

One repeatable-read, read-only transaction (`transaction_read_only=on`) inventoried all five research-relevant relations in the `public` schema. The Phase 84 source hashes match the preceding Phase 80 hashes. No source rows were persisted, no external data were downloaded, and no warehouse writes or ingestion were performed.

| Relation | Rows | Phase 84 treatment |
|---|---:|---|
| `public.market_prices` | 12,706 | Descriptive features for XAUUSD, XAGUSD, DXY (`DX-Y.NYB`), S&P 500 (`^GSPC`), and VIX (`^VIX`); not used for model fitting. |
| `public.macro_indicators` | 6,380 | Descriptive features for CPIAUCSL, DFF, and DFII10; publication/vintage timing is not in the source rows. |
| `public.cot_positioning` | 522 | GOLD positioning features; report dates do not establish publication availability. |
| `public.quant_daily_features` | 2,068 | Inventoried, excluded from model inputs: derived composite has partial lineage, carried fields, and no independent model-use grant. |
| `public.view_gold_eda_daily` | 2,068 | Inventoried, excluded from model inputs: derived view duplicates composite features and carries source values across dates. |

The three raw source tables' structured authorization covers descriptive and feature-engineering work. The two derived relations have no independent model-use authorization. Three macro transforms (CPI YoY, prior-window level z-scores, and exact-date real-yield-minus-fed-funds spread) were reused from the Phase 83 descriptive matrix only after its `787:787:` snapshot and raw macro relation hash matched this Phase 84 inventory. No prior model-result matrix or mismatched cohort was joined. No alternate model-eligible warehouse dataset was found.

## Feature work and temporal assumptions

The family workers built **129 aligned feature columns** over **2,582 XAUUSD origin dates**: 85 market columns (17 each across five symbols), 25 macro columns, 12 COT columns, and 7 cross-asset columns. Two aligned matrices preserve the primary and sensitivity lag scenarios. Every feature is marked `predictive_eligible=false`; neither matrix contains a forward target, price label, or model prediction.

The merge is backward as-of on assumed availability dates, so it does not carry future rows into earlier origins. The primary date assumptions are: XAU features are available after the origin bar closes by task definition; other market/cross-asset bars lag one calendar day; daily macro series lag one day; CPIAUCSL lags 45 days; and COT lags six days. The sensitivity scenario uses two days, 60 days, and eight days respectively. These are explicit assumptions, not reconstructed PIT. CFTC describes the usual COT report as using the prior Tuesday's positions and publishing Friday, with holiday delays; BLS publishes CPI on a scheduled monthly release calendar. The warehouse contains no per-row release/first-availability timestamps, so these official schedules do not validate the stored rows' actual publication times. [CFTC release schedule](https://www.cftc.gov/MarketReports/CommitmentsofTraders/ReleaseSchedule/index.htm), [CFTC report overview](https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm), [BLS CPI release schedule](https://www.bls.gov/schedule/news_release/cpi.htm).

The current aligned matrix has zero rows complete across all 129 features. This is a descriptive missingness result, not a reason to globally select features using evaluation-period data. For example, the DFF shock-scale feature has no finite values in the full cohort, leaving zero all-feature complete DFF rows, and the stored-versus-recomputed COT share is constant. Both remain in the registry. The frozen protocol requires availability decisions and imputation to be learned from each training fold only; evaluation support is never consulted. If a group cannot meet the common-origin/schema contract, that group is reported unavailable rather than silently changing the comparison dates.

The descriptive XAU matrix shows overlap among market summaries (for example, same-snapshot correlations include realized volatility 20 vs. 60 of about 0.81 and momentum 20 vs. directional balance 20 of about 0.71). These are redundancy diagnostics only; no predictive contribution is implied.

## Frozen experiment package

The target contract is `ln(close[t+h] / close[t])` for `h = 1, 5, 20`, with quoted-price reconstruction `close[t] * exp(predicted_return)`. `price_MAE` is the primary ranking metric. Configured models are last-close/random-walk, training mean, Ridge, Elastic Net, Random Forest, and LightGBM through the existing runner; XGBoost is not allowlisted by the current adapter factory. The protocol uses four expanding chronological outer folds, horizon-aware purge/embargo, three nested chronological development folds, train-only preprocessing, and the eight requested feature-family groups.

The protocol treats all historical rankings as exploratory, does not claim an untouched holdout, reserves Holm adjustment for any future inferential claims, and specifies paired block resampling within each fold without crossing fold boundaries. Unsupported-feature decisions are fold-local. This package remains **planned-only** because the existing controls block target construction and training.

## Results artifacts and figures

`model_leaderboard.json`, `walk_forward_metrics.json`, `feature_ablation.json`, `feature_importance.json`, `forecast_error_analysis.json`, and `robustness_uncertainty.json` explicitly contain no empirical result values. `walk_forward_predictions.parquet` was not created; the status artifact explains why. No synthetic scores were used to select real-market features.

The current Phase 84 figure is descriptive: feature availability under the primary date assumptions and market-feature redundancy. PNG, SVG, and PDF exports are under `reports/figures/phase84/` with a 300-DPI PNG. An initial export from the 125-column intermediate matrix was removed after four same-source macro candidates were added; the final `_v3` outputs use the 129-column matrix with clearer heatmap labels, and the figure manifest records that supersession. No model leaderboard, prediction-vs-actual, error, ablation, or importance figure was generated because no empirical experiment ran.

## Smallest change needed to run the tournament

No current warehouse relation satisfies the existing runner's operation requirements. The smallest viable input is a gold-price source/cohort with hash-bound authorization for target generation, model training, and evaluation; source timing evidence that passes the existing PIT gate (or another control-approved source timing contract); and an evaluation interval that passes the runner's existing unexposed-test requirement. A newly captured prospective cohort could supply a genuinely unexposed interval, but it still needs operation-specific authorization and enough labeled observations for the frozen folds, purge/embargo, and 20-observation horizon. Reconcile the broader owner statement into the structured authorization through the existing review path; do not change the runner or gate to force a pass.

## Reproducibility and audit

The single-snapshot inventory, source relation hashes, family-local matrices and manifests, explicit lag scenarios, experiment specification, dry-run output, figure exports, and report are included in `research/quant/phase84/reproducibility_manifest.json`. The independent review is recorded in `research/quant/phase84/independent_audit.json` and reports its scope and limitations.
