# Phase 82 — Parallel XAUUSD Price Forecast Research

## Outcome

Phase 82 completed one bounded, parallel feature iteration across market, macro, and COT/cross-asset research. The warehouse was inventoried using the verified Phase 80 read-only snapshot `787:787:` and every connected relation received a disposition. Candidate feature code and descriptive outputs were produced where the existing authorization scope allowed them.

**No empirical price forecast, model score, feature ablation, or winning model/feature set is reported.** The Phase 74 operation-specific gate remains `INELIGIBLE`: predictive-use permission and target-construction permission are unverified, historical point-in-time availability is not established, and no untouched evaluation interval is certified. The Phase 82 guarded runner stops before loading observations or creating targets. This is the unmet eligibility condition for empirical modeling.

## Parallel workstreams

- **Market:** Three causal trailing transformations were implemented on read-only `public.market_prices` at snapshot `787:787:`. Candidate availability and correlation screening are descriptive. The volatility-scaled five-row momentum and non-overlapping range-expansion candidates were retained for future eligible evaluation. The trend-volatility interaction was deferred after a same-snapshot correlation of `-0.946` with the existing 20-row directional-balance feature. These screens establish neither predictive value nor causality.
- **Macro:** Three transformations were built from the archived feature matrix at snapshot `783:783:`. The output remains separate; it was not merged with `787:787:`. Observation dates and ingestion timestamps do not verify release, revision, or first-availability times. The shock-scaled candidate has sparse coverage (126 nonmissing rows across the candidate input).
- **COT and cross-asset:** COT positioning transformations and silver-minus-gold relative return/momentum features were produced from the hash-verified `787:787:` cohort. COT report/ingestion timestamps do not establish public availability. Cross-asset exact-date alignment is descriptive and does not establish synchronized availability. No COT-market feature join was made.
- **Model protocol:** Five model family groupings and chronological evaluation settings were frozen. LightGBM 4.7.0 was present and selected for the boosted-tree family; XGBoost imported as 3.3.0 but had no distribution metadata, so it was not selected. The guarded entry point was run and stopped at the eligibility gate. It did not load data, construct a target, fit a model, or score forecasts. Existing price-task adapter gaps are recorded in the model configuration. The pure target helper is useful for synthetic software verification, but its caller-supplied synthetic classification is not provenance or authorization; any future empirical path must check eligibility before loading observations or calling target construction.
- **Independent review:** See `research/quant/phase82/agents/audit/independent_review.json` and `research/quant/phase82/independent_audit.json` for the final review and any required follow-up.

## Frozen forecasting protocol

For completed close `C_t`, each horizon target is `y_(t,h) = ln(C_(t+h)/C_t)` for `h ∈ {1, 5, 20}` and reconstructed price is `C_t exp(y_hat_(t,h))`. Predictions are defined after the completed native bar at `t`; the current warehouse timestamps do not verify that decision-time availability. Any future empirical run must use identical chronological origins across models, purge and embargo overlapping target intervals, fit preprocessing and selection within each training fold, and report price/return MAE and RMSE, directional accuracy, bias, baseline-relative improvement, fold stability, effective sample sizes, and dependence-aware uncertainty.

Feature-family ablation is frozen in `research/quant/phase82/research_protocol.json`. It must not be interpreted causally. The final holdout cannot be tuned and cannot be described as untouched without independently verified exposure history.

## Warehouse coverage and snapshots

A Phase 82 read-only PostgreSQL catalog query at `787:787:` enumerated every non-system schema, relation kind, and relation name; the warehouse has only the `public` schema and five relations. The inventory includes all five relations: `public.market_prices`, `public.macro_indicators`, `public.cot_positioning`, `public.quant_daily_features`, and `public.view_gold_eda_daily`. Raw source relations are available for descriptive/feature work only under the recorded owner attestation. The derived table is excluded because lineage, availability, and operation permission are incomplete; the view is a duplicate projection and is not an independent cohort. Relation hashes, row counts, date ranges, instrument/series coverage, and column metadata are retained in `research/quant/phase82/warehouse_inventory.json`.

Market and COT/cross-asset candidates use snapshot `787:787:`. Macro candidate features use the separately identified `783:783:` matrix. No cross-snapshot integration or silent pooling was performed. The artifacts preserve both snapshot identities and hashes.

## Research decision

There is no eligible model per horizon, no best feature set, no empirical baseline comparison, and no supported feature-family contribution estimate. These fields are explicitly null in the model leaderboard and ablation artifacts. The one descriptive figure is documented in `reports/figures/phase82/figure_manifest.json`; it shows market-candidate coverage and same-snapshot correlations only.

No second model-selection iteration was started because eligibility did not change. Resume empirical work only after operation-scoped rights, target construction permission, historical availability/PIT evidence (or a properly authorized prospective capture), and evaluation interval integrity all pass the existing gates. Do not treat the current owner attestation as a substitute for those records.

## Reproducibility

The market candidate builder, macro builder, COT/cross-asset builder, model configuration, guarded entry point, target helpers, feature matrices, diagnostics, and exports are listed or hash-bound in `research/quant/phase82/reproducibility_manifest.json`. The Phase 82 software verification run passed 102 focused tests, covering target formula/reconstruction using synthetic fixtures and reused feature, alignment, split, purge/embargo, leakage, preprocessing, metric-contract, ablation-integrity, and hash-verification checks. The production reproducibility manifest verified 47 listed artifacts with zero mismatches. Synthetic software checks are not empirical forecasts.
