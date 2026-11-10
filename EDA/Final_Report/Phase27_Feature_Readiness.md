# Phase 27 — Feature and Contract Readiness

**Decision: `FEATURE_PROTOCOL_READY_FOR_BOUNDED_OFFLINE_STUDY`.** A single fixed, exploratory ^GSPC realized-variance study is sufficiently specified for a future bounded offline phase. This is a protocol draft, not authorization or execution of Phase 28. No feature search, model fit, target materialization, QLIKE calculation, ledger mutation, or live forecast occurred in Phase 27. `prospective_forecast_readiness=BLOCKED_UNVERIFIED_CLOCKS`.

## Readiness by asset and target

The matrix contains 595 asset × feature-family × target × horizon rows, with independent engineering, experiment, prediction-validation, and prospective-eligibility flags. Engineering counts below are applicable feature families per target/horizon; they indicate reproducible transforms, not predictive evidence.

| Asset | Forward log return h=1/5/20 | Cumulative realized variance h=1/5/20 | Elevated-risk state h=5 | Experiment-ready status |
|---|---|---|---|---|
| XAUUSD | 6 engineering-ready families per horizon; reused development history | 7 per horizon; reused development history | 1 for the historical XAU risk contract | No new experiment; Phases 9–20 negative/inconclusive and no untouched sample |
| XAGUSD | 5 per horizon; predictive eligibility quarantined | 6 per horizon; predictive eligibility quarantined | No frozen contract | None; preserve the unresolved 2026-01-29 source anomaly |
| ^GSPC | 5 per horizon | 6 per horizon | Not specified | **Yes:** fixed four-feature panel for variance h=1/5/20 only; exploratory row-clock assumption |
| ^VIX | 5 per horizon as own-index feature transforms | 6 per horizon as own-index transforms | Not specified | None; choose/justify the target semantics first. Own-index variation is not underlying realized volatility |
| DX-Y.NYB | 5 per horizon | 6 per horizon | Not specified | None; no asset-specific protocol frozen |

All 595 matrix rows have `predictively_validated=false` and `prospective_forecast_eligible=false`. Six rows are `experiment_ready=true`: the two matrix families covering the same fixed ^GSPC variance panel at three horizons. The feature panel is `squared_return = r[t]^2`, `realized_variance_5 = mean(r[t-4:t]^2)`, `realized_variance_20 = mean(r[t-19:t]^2)`, and `volatility_of_variance_20 = population_std(r[t-19:t]^2)`. These definitions have historical XAU analogues; the ^GSPC experiment is a bounded cross-asset transfer, not a newly discovered feature family. `future_high_risk_state_h5_XAUUSD` remains a historical-only target, not a Phase 28 candidate.

Return and variance targets are specified over native stored rows: `r_i=log(C_i/C_(i-1))`; `R[t,h]=sum(r[t+j], j=1..h)`; `RV[t,h]=sum(r[t+j]^2, j=1..h)`, for h=1/5/20. A horizon counts subsequent observations, not calendar days. These are contracts only; Phase 27 did not calculate or query future labels. QLIKE is documented as `log(max(f,1e-12)) + y/max(f,1e-12)` for finite `y >= 0` and positive finite forecast variance `f`; comparisons require matched asset, horizon, origin, target interval, and sample.

## Phase 28 candidate and limits

The draft in `reports/figures/2026-11-09_01-12-39_phase27_feature_readiness/phase28_preregistration_candidate.md` fixes one ^GSPC close-only four-feature panel, one Ridge candidate, fixed EWMA(0.94) baseline, three horizons, chronological outer folds, inner-only alpha selection, label-interval purge, matched origins, and a single stopping rule. Its one-sided uncertainty rule uses the Bonferroni 98.333333% upper percentile for each of the three co-primary horizon comparisons, giving a familywise 95% upper-bound procedure. It explicitly forbids feature search, fallback models, repeat runs, and horizon selection after results. Phase 28 remains unstarted.

^GSPC has already been inspected in Phases 22–23; its 2,513-row history through 2026-11-05 is reused development history, not independent validation. The assumed after-close origin is unauthenticated. Provider identity/interval, session, timezone, bar completion, availability, revision, and database commit clocks are missing. Macro/COT publication and vintage times are unknown. XAGUSD stays quarantined. Phase 26 remains `FIX_INGESTION_BUG_PENDING_VERIFICATION`.

## Audit results and changes

- Inventory: 60 formula/source-deduplicated feature identities in JSON and CSV; 60 feature contracts with stable formula/config hashes and canonical full-contract hashes.
- History mapping: 94 mapping links and zero unmapped definitions in the indexed Phase 20 history. Phase 21–26 are reconciled as no new predictive feature searches. Earlier ledgers are family-level where no complete row-level formula index exists; see `historical_dedup_audit.json` limitations.
- Lineage: 106 nodes and 194 edges; every edge endpoint resolves. Derived wide data and the gold view are not independent sources. Cross-source, macro, COT and date-label availability limits are explicit.
- Current PostgreSQL aggregate snapshot: `774:774:`, read-only repeatable-read. Market rows total 12,706 across five symbols; macro 6,380; GOLD COT 522 weekly rows; derived features 2,068. No raw observations or label rows were persisted. DFII10 null count is 110 in the latest snapshot; an earlier checkpoint recorded 111, so the historical discrepancy is retained as unresolved.
- Minimal repairs: `src/quant/eda/multisource_features.py` now rejects missing/invalid matched-source observation dates and malformed/nonfinite matched returns before strict-prior VIX feature alignment. `src/quant/eda/target_research.py` now exposes explicit cumulative future realized variance alongside the existing square-root volatility target, avoiding variance/volatility unit ambiguity. Existing volatility output is preserved. Regression tests were added in `tests/eda/test_multisource_features.py` and `tests/eda/test_phase12_foundations.py`.
- Other audited registry limits remain gated: `weekday_sin/cos` are labeled as UTC but use the input index timezone when built, so they are disabled; `range_ratio` is disabled and does not perform full OHLC validation itself; recursive EMA/EWMA definitions may be emitted but the fixed-window PIT readiness auditor cannot certify their full history. These are excluded from the ^GSPC Phase 28 panel.
- Readiness evidence: [feature inventory](../../reports/figures/2026-11-09_01-12-39_phase27_feature_readiness/feature_inventory.json), [feature contracts](../../reports/figures/2026-11-09_01-12-39_phase27_feature_readiness/feature_contracts.json), [readiness matrix](../../reports/figures/2026-11-09_01-12-39_phase27_feature_readiness/feature_readiness_matrix.csv), [target contracts](../../reports/figures/2026-11-09_01-12-39_phase27_feature_readiness/target_contracts.json), [timing audit](../../reports/figures/2026-11-09_01-12-39_phase27_feature_readiness/timing_and_alignment_audit.json), [lineage graph](../../reports/figures/2026-11-09_01-12-39_phase27_feature_readiness/feature_lineage_graph.json), [dedup audit](../../reports/figures/2026-11-09_01-12-39_phase27_feature_readiness/historical_dedup_audit.json), and [contract test report](../../reports/figures/2026-11-09_01-12-39_phase27_feature_readiness/contracts_test_report.json).

Focused synthetic/in-memory contract tests: 40 passed. Full repository suite: 523 tests run, zero failures/errors, one skipped. `compileall` and `git diff --check` passed. Artifact validation verified all 60 full-contract hashes, 94 history links, zero unmapped indexed definitions, 106/194 lineage nodes/edges with valid endpoints, 595 unique matrix rows, six experiment-ready rows, and zero predictive-validation flags. See the run's `manifest.json` for file hashes and provenance. These checks prove implementation/report consistency, not alpha or PIT.

## Ledger safety

Phase 21 remains unchanged. The read-only SHA-256 of `reports/figures/2026-11-08_18-42-00_xauusd_phase21_forward/forecast_ledger.sqlite` matches the anchored `657f679a5f9380b6643669a954674d9cc6937deb0a1e22585953b124cd509d72`; the saved independent audit records a valid six-record chain ending `289edc7321db52a1bea2c53cfc97596ab27bc807f21d07ee82e70218547cfa63`, three pending forecasts, and no matured/scored targets. Phase 24 has no ledger file; no ledger was created. The Phase 21 and 24 entries were not edited, opened for writing, matured, or scored.

## Next bounded milestone

Only after protocol review, run one isolated Phase 28 offline study using a frozen read-only ^GSPC PostgreSQL snapshot, exact source digest, and the draft’s fixed folds/purge/feature/model/baseline/uncertainty gates. Keep its label calculations out of the Phase 21/24 ledgers. Do not present the reused history as independent validation or Verified PIT; prospective work remains held until source and clock evidence is available.
