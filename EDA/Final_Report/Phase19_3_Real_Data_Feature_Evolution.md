# Phase 19.3 — Real-Data Feature Evolution and Model Benchmarking

## Current continuation — PostgreSQL research run (2026-11-08)

**Decision:** `STOP_NO_G1_FEATURE_SELECTED` (1 of 3 generations evaluated). The project owner confirmed that PostgreSQL warehouse use for academic research, ML training, testing, and evaluation was authorized. This is recorded as owner-provided authorization, not independently verified vendor documentation. The earlier source-gated run below remains historical and is superseded as an execution blocker.

- PostgreSQL-only, read-only repeatable-read snapshot: 2,076 XAUUSD daily rows, 2016-11-06 through 2024-11-19, exclusive cutoff 2024-11-20; canonical SHA-256 `0e3488d253902f3dde22d898d68abdef498277b3f01db46c9785388ee097d350`. No raw observations were persisted.
- G1 evaluated 54 candidate/family/horizon/outer-fold combinations. Zero passed every frozen inner-fold gate; the maximum train-only parent correlation gate passed 0/54. The paired inner QLIKE comparisons and familywise moving-block bootstrap bounds are preserved as tuning diagnostics.
- G2 and G3 were not run because no G1 candidate passed the frozen advancement rules. No candidate was selected, so no outer candidate-vs-reference comparison exists; matched outer parent and EWMA forecasts and QLIKE losses are retained.
- The protocol was frozen and checksummed before row access. It uses the five Phase 19.2 parent features, epsilon `1e-12`, Ridge-first family ties, 3 outer / 2 inner expanding purged folds, and the frozen exclusive cutoff. The separate 15-feature Phase 19.1 panel was not substituted.
- Reproducibility rerun matched six core artifacts byte-for-byte and all 13 manifest entries verify. Focused Phase 19 suites passed 17 tests; full repository suite passed 360 tests with 1 skipped.
- PIT/bar-availability timing remains unverified. Results are exploratory and development-only, not independently validated, and not a trading claim.

Canonical continuation run: [`2026-11-08_13-32-04_xauusd_phase19_3_real`](../../reports/figures/2026-11-08_13-32-04_xauusd_phase19_3_real/); detailed results: [`phase19_3_report.md`](../../reports/figures/2026-11-08_13-32-04_xauusd_phase19_3_real/phase19_3_report.md).

## Historical source-gated attempt (superseded)

**Decision:** `BLOCKED_SOURCE_RIGHTS`  
**Generations empirically evaluated:** 0 / 3  
**Canonical run record:** [`2026-11-08_13-02-12_xauusd_phase19_3_evolution`](../../reports/figures/2026-11-08_13-02-12_xauusd_phase19_3_evolution/)

## Decision

No real-data model was trained, tuned or scored in Phase 19.3. The XAUUSD warehouse series is labeled `tradingview`; project documentation still lacks scoped permission for ML training and testing; `docs/source_use/` is absent; and the warehouse schema contains no permission fields. The source gate therefore stopped before observation access. No empirical predictions, metrics, candidate outcomes or figures were created. Synthetic results were used only to check software behavior and are not market evidence.

The missing evidence is written provider permission or an institutional license/review that explicitly covers ML training **and** testing on TradingView-labeled XAUUSD. The reviewed scope and evidence reference must be recorded in `docs/source_use/xauusd_ml_authorization.json` with a hash-verified evidence file. A machine-readable approval record alone is not an independent legal determination; the underlying permission must be reviewed.

## Stage 0–1 preflight

The protocol audit recovered all nine Phase 19.2 candidates and the frozen 3-generation × 3-candidate maximum. The model families remain Ridge and ElasticNet with their fixed Phase 19.1 grids, evaluated against fixed EWMA(0.94) and the current parent model, using QLIKE, h=1/5/20, nested expanding folds and interval-overlap purging. Generation choice belongs inside each outer-training partition; outer validation is scored once only after that procedure is frozen.

The source/lineage evidence is aggregate metadata from the Phase 18 audit only: `market_prices` reports XAUUSD / `tradingview` / `1d`, 2,582 grouped observations from 2016-11-06 through 2026-11-05. The table key is `(symbol, trade_date)` and `trade_date` is date-grain. This phase made no warehouse query, read no row values, and created no row-level snapshot fingerprint. Completed-bar, known-at, label-availability, timezone and revision clocks remain unauthenticated; Verified PIT remains NO-GO.

### Discrepancies recorded before any scoring

- The frozen Phase 19.2 JSON writes `epsilon` symbolically, while the implementation constant is `1e-12`. This run records `1e-12` as the implementation-preserving value for any future protocol; it did not change a candidate formula or affect a score because none was calculated.
- Exact ties between model families resolve through current Ridge-first iteration order. This report makes Ridge-before-ElasticNet the explicit deterministic tie rule for a future frozen run.
- Correction recorded in the continuation: the frozen Phase 19.2 protocol and code both declare the same five-feature parent tuple. The earlier preflight's reference to a 15-feature Phase 19.2 panel was mistaken; the distinct 15-feature panel belongs to Phase 19.1. The Phase 19.2 runner still lacked authorized outer-fold orchestration, which the Phase 19.3 continuation implemented.
- The existing source-gate test does not vary authorization state, and its mocked warehouse loader is not reached in the blocked path. Static call-path review and repeated blocked dry runs verify the current no-load branch, but do not prove the authorization-positive path.

## Preserved research history

Phase 11 G1 selected no feature and stopped G2/G3. Phase 15.3 remains the fair-cutoff continuous-variance reference and reported fixed EWMA(0.94) with the lowest pooled QLIKE for h=1, 5 and 20. Phase 19.1 performed no empirical fitting, and Phase 19.2 recorded all nine candidates as not run due to the source gate. Phase 19.3 adds no result that changes those decisions.

## Engineering verification

- The focused Phase 19.2 synthetic suite passed: **9 tests**. It covers the candidate budget, causal feature perturbation, inner-only selection, training-only imputation, key matching, target consistency and purging checks.
- Additional synthetic adversarial checks rejected shuffled dates, duplicate date labels and incoherent OHLC. A generated horizon-5 nested split had 3 outer and 6 inner folds; every training/evaluation label-interval pair was disjoint.
- Two repeated Phase 19.2 blocked command runs reported zero observations loaded and zero empirical scores. Their six manifest-listed artifact maps were byte-identical; all payload sizes and hashes verified. Canonical hash of the sorted-key artifact map: `88590cf01c5af3cda8f766d9bc996845defa33696192408df138e23e59e62497`.
- The full repository suite was not run. Full discovery may invoke broader local-data cleaning or subprocess paths, and safety of every such path was not established. No tests or checks in this phase read warehouse observations or local market rows.
- The Phase 19.3 run directory contains the source gate, metadata-only eligibility record, frozen candidates/protocol, blocked generation ledger, preflight discrepancy audit, dry-run evidence and SHA-256 manifest. No metrics or predictions are present.

## Stop and next gate

Stop evolution at generation 0. Do not proceed to G1, G2 or G3 until source-use permission is confirmed and the Phase 19.2 outer-fold orchestration and parent-panel discrepancies are resolved in a reviewed, frozen execution protocol. Any later result remains exploratory on the repeatedly inspected development sample and cannot establish independent validation, profitability, trading readiness or Verified PIT.
