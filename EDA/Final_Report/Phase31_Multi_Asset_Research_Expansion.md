# Phase 31 — Multi-Asset Research Expansion

**Decision: `CONDITIONAL_PROTOCOLS_TIMING_OR_QUALITY_PENDING`.** No candidate cleared every source identity, information-clock, immutable sample/fold, and independent-review gate, so this phase creates **zero draft protocols**. DXY native cumulative variance is the only potentially distinct candidate, and remains conditional on source identity and timing evidence. No model fitting, tuning, predictive feature search, new target scoring, QLIKE comparison, protected holdout access, or forecast commitment occurred.

This is a read-only evidence collection. PostgreSQL was read once under a stable `REPEATABLE READ, READ ONLY` transaction, snapshot `777:777:`. No raw rows were persisted. Gate 0 reused the indexed Phase 9–30 reports and artifacts; no historical results were rerun. The existing dirty worktree was preserved.

## 1. Executive summary

- The current market inventory matches the preceding Phase 23 inventory counts and extends through **2026-11-05**. The Phase 31 inventory-only run verified the read-only transaction and stable snapshot. Market OHLC checks report zero duplicate keys, null/nonfinite/nonpositive or internally incoherent rows for the five configured symbols. These structural checks do not authenticate provider identity, instrument semantics, session, close, or availability clocks.
- **Metals:** XAGUSD's 2026-01-29 close-log return remains `−0.3050536542944089`, unresolved and quarantined for predictive approval. Phase 22/23 already covered silver descriptive returns, event sensitivity, and native variance feasibility. No silver protocol is eligible.
- **Equity/VIX:** A VIX input for ^GSPC future variance could be a new asset-target pairing, but VIX lag families were already explored against XAUUSD in Phase 14.1 and failed their frozen gates. The current ^GSPC/^VIX clocks, VIX units, and strict-prior row eligibility remain unverified. No protocol is eligible.
- **DXY/macro:** A native DX-Y.NYB variance target is a distinct asset-target pairing, with prior target arithmetic but no DXY predictive model protocol. Current rows have no provider symbol or source interval. It is conditional for a future explicitly date-label, exploratory baseline-only design; it is not PIT-safe or prospective. CPI, DFF and DFII10 predictive joins remain blocked by absent release/publication and vintage clocks.
- **COT:** GOLD COT supports descriptive summaries only. Report dates are not authenticated release timestamps; revisions, timezones, holiday behavior, and daily alignment are not documented.
- The skeptical review returned no protocol PASS. Silver, VIX-to-S&P, macro predictive use and predictive COT are blocked; DXY is conditional. No evidence supports an untouched holdout, authenticated PIT or prospective forecast readiness.

## 2. Evidence inventory and snapshot

| Evidence | Exact path | Finding / identity | Status |
|---|---|---|---|
| Current inventory output | `reports/figures/2026-11-09_14-38-36_phase23_comprehensive_multiasset_eda/warehouse_inventory.json` | PostgreSQL snapshot `777:777:`; `REPEATABLE READ, READ ONLY`; stable before/after; no protected labels; no raw rows saved | Verified for the scope of this transaction |
| Current inventory run manifest | `reports/figures/2026-11-09_14-38-36_phase23_comprehensive_multiasset_eda/manifest.json` | Includes source-code digest and market/macro/COT/derived snapshot fingerprints | Verified artifact identity; hashes do not prove source correctness |
| Phase 23 report | `EDA/Final_Report/Phase23_Comprehensive_MultiAsset_EDA.md:7-40` | Prior inventory, descriptive results, anomaly and historical dedup summary | Historical documentary evidence |
| Phase 27 feature audit | `EDA/Final_Report/Phase27_Feature_Readiness.md:1-50` | 60 indexed feature identities; 94 history mappings; no predictive validations; timing/feature limitations | Historical documentary evidence |
| Phase 28.1/28.2 | `EDA/Final_Report/Phase28_1_Protocol_Reconciliation.md`; `EDA/Final_Report/Phase28_2_GSPC_Variance_Execution.md` | Frozen ^GSPC variance protocol/result; not independent holdout evidence | Historical results preserved; not rerun |
| Phase 29.2 / Phase 30 | `EDA/Final_Report/Phase29_2_Independent_Evidence_Certification.md`; `EDA/Final_Report/Phase30_Model_Failure_Attribution.md` | Arithmetic/bootstrap certification and subsequent descriptive attribution, with source/PIT limits | Historical results preserved; not rerun |

### Current PostgreSQL inventory

The exact snapshot inventory and source fingerprints are in the current inventory artifact above. Counts and labels below are observed database values, not authenticated market sessions or publication times.

| Table / series | Symbol or ID | Rows | Date range | Missingness / quality |
|---|---|---:|---|---|
| `market_prices` | XAUUSD | 2,582 | 2016-11-06–2026-11-05 | 0 duplicate keys; 0 null, nonfinite, nonpositive or incoherent OHLC rows |
| `market_prices` | XAGUSD | 2,582 | 2016-11-06–2026-11-05 | Same structural checks; unresolved 2026-01-29 extreme return retained |
| `market_prices` | `^GSPC` | 2,513 | 2016-11-07–2026-11-05 | Same structural checks; source/provider symbol and interval not supplied |
| `market_prices` | `^VIX` | 2,515 | 2016-11-07–2026-11-05 | Same structural checks; source/provider symbol and interval not supplied |
| `market_prices` | `DX-Y.NYB` | 2,514 | 2016-11-07–2026-11-05 | Same structural checks; source/provider symbol and interval not supplied |
| `macro_indicators` | CPIAUCSL | 118 | 2016-12-01–2026-09-01 | 1 null value |
| `macro_indicators` | DFF | 3,653 | 2016-11-05–2026-11-05 | 0 null values |
| `macro_indicators` | DFII10 | 2,609 | 2016-11-07–2026-11-05 | 110 null values |
| `cot_positioning` | GOLD | 522 | 2016-11-08–2026-11-03 | 0 null cells; weekly report-date rows |
| Derived `quant_daily_features` | — | 2,068 | 2016-11-07–2026-11-05 | 45 columns, 0 null cells; derived, not independent data |
| Derived `view_gold_eda_daily` | — | — | — | Derived view, not independent evidence |

Snapshot fingerprints: market prices `61b369a709af982b021368ba9d991955b9f8e0c98f1aadf0e6d3e0012f38fb60`; macro `a71fdcdf195a63c8a5f34f4aa4f365e3af689b5bc07891601ee37561039e64ed`; COT `bcbfe64ecf67f89fbd84b027582c79afaa14a2374c9be3d6aadd7929263f691c`; derived features `f4400d2af147228539b0bd51feca9bfbc10d0b03e22af236f496049712365a17`. These are fingerprints of serialized query results, not proof of source correctness or historical availability. The new snapshot matches Phase 23's documented counts; no independently untouched history is established.

## 3. Four workstream findings

### A — Metals: XAUUSD / XAGUSD

**Finding: descriptive feasibility only; predictive protocol blocked.** Current rows and structural OHLC checks are summarized in the inventory table. Phase 23's event audit identifies the smallest XAGUSD close-log return as `−0.3050536542944089` on 2026-01-29 (simple return `−0.262916174382`); neighboring OHLC checks pass but neither prove nor disprove a source/session/timestamp error. Retain the raw event and `UNRESOLVED_SOURCE_OUTLIER` status. A disclosed event-return omission sensitivity changed sample SD `0.0208165→0.0199324`, skew `−1.9673→−0.8629`, and excess kurtosis `26.6070→10.8186`; this is not a corrected series or a mask choice. Same-date XAU/XAG return correlation was `0.783427` on `n=2,581`, descriptive only. Evidence: `reports/figures/2026-11-08_19-52-01_phase23_comprehensive_multiasset_eda/xagusd_extreme_event.json`, `xagusd_target_outlier_sensitivity.json`, and `EDA/Final_Report/Phase23_Comprehensive_MultiAsset_EDA.md:17-21,27-28`.

The nearest prior claims already cover XAG OHLC/return distributions, native squared-return target feasibility, the XAU/XAG same-date association, and the event sensitivity; the Phase 27 readiness matrix explicitly quarantines XAG predictive eligibility (`EDA/Final_Report/Phase27_Feature_Readiness.md:9-12`). No asset-specific structural silver mechanism is isolated. Required next evidence: authenticated instrument/provider, source/session identity and event-bar timestamps, completion/availability and revision history, then a separately frozen anomaly policy and sample/fold assessment. **No draft protocol.**

### B — Equity and implied volatility: ^GSPC / ^VIX

**Finding: a potentially distinct asset-target pairing is timing-blocked.** The current snapshot has 2,513 ^GSPC and 2,515 ^VIX rows. Phase 23 reports same-date return correlation `−0.728` (`n=2,512`); this is descriptive and does not synchronize closes. The Phase 28.1/28.2 target is unannualized cumulative squared ^GSPC close-log returns over the next 1/5/20 native observations; the executed panel uses ^GSPC's own close features, not VIX (`EDA/Final_Report/Phase28_1_Protocol_Reconciliation.md:11-18`; `EDA/Final_Report/Phase28_2_GSPC_Variance_Execution.md:21-23`).

Phase 14.1 already tried strict-prior VIX return lags 1–3 and VIX-return × trailing XAU RV20 interactions for XAU return/volatility targets. Its date-prior and four-calendar-day maximum-age rules were assumptions; it ran 18 configurations and passed 0/54 frozen development gates. Evidence: `reports/figures/2026-11-06_15-22-26_xauusd_phase14_1_multisource_exploratory/{protocol.json,alignment_audit.json,development_gates.csv,run_summary.json}`. Thus only the asset/target pairing is new; the VIX feature family is not. Current provider ticker, interval, instrument/methodology, units, timezone/session/close, finalization/publication, revision and availability are missing or unverified. No strict-prior matched count was calculated in this phase. **No draft protocol.**

### C — Dollar, rates, inflation

**Finding: DXY own-native variance is the only conditional candidate; macro predictors are blocked.** Current DXY inventory is 2,514 rows with no checked OHLC issue rows; source label is `yfinance`, while provider symbol and interval are `not_supplied`. Phase 23 calculated native future squared-return origin counts `2,513 / 2,509 / 2,494` for h=1/5/20; those counts are arithmetic feasibility, not fold power or prediction evidence (`reports/figures/2026-11-08_19-52-01_phase23_comprehensive_multiasset_eda/target_feasibility.json`; `Phase23_Comprehensive_MultiAsset_EDA.md:33-35`). No DXY-specific model protocol, fold contract or result was found in the indexed history. This is a new asset-target pairing, not a demonstrated mechanism.

A baseline-only offline design might be considered later under an explicit historical date-label assumption, with no PIT/confirmatory/prospective claim. Before even a draft, source instrument/provider/interval, session/close/completion and data identity plus exact DXY fold/purge/warmup boundaries need a defensible contract. CPIAUCSL (118 rows, 1 null), DFF (3,653, 0 null), and DFII10 (2,609, 110 null) remain descriptive: observation dates are not release/publication timestamps, and no historical vintage/revision availability is recorded. Do not forward-fill or treat same-date values as known. Evidence: current inventory; `reports/figures/2026-11-08_19-52-01_phase23_comprehensive_multiasset_eda/macro_cot_capability.json`; `EDA/Final_Report/Phase17_New_Evidence_Readiness.md:30-32,43,53-54`; `Phase20_Research_Reset.md:32-34,39`. **DXY conditional; macro predictive protocol blocked; no draft protocol.**

### D — Positioning and regimes: GOLD COT

**Finding: descriptive only; predictive protocol blocked.** Current inventory has 522 GOLD report-date rows (2016-11-08–2026-11-03), zero null cells and weekly labels. Phase 23 reports 11 numeric fields with 522 finite values each and 521 consecutive report-row differences. No publication timestamp, release timezone, vintage/revision identifier, or authenticated report-as-of/availability clock exists. A report date or assumed one-week lag is not proof of knowledge at a daily forecast cutoff. Evidence: `reports/figures/2026-11-08_19-52-01_phase23_comprehensive_multiasset_eda/macro_cot_capability.json`, `macro_cot_descriptive_summary.json`, and `EDA/Final_Report/Phase23_Comprehensive_MultiAsset_EDA.md:29-31`.

COT appeared in prior source-pair readiness work, but no timing-valid predictive comparison passed. Descriptive concentration/distribution summaries are within prior Phase 23 scope; no COT predictive protocol is eligible without actual release, holiday, revision/vintage, timezone and alignment evidence. **No draft protocol.**

## 4. Prior-hypothesis overlap and ranking

The Phase 9–20 dedup record contains 46 feature definitions grouped into eight families, four target transformations and outcome summaries; Phase 27 maps 94 historical links with zero unmapped definitions in its indexed history. Those summaries show repeated XAU return/momentum, distribution/risk, OHLC/range, cross-source VIX/macro/COT, variance, regime and downside-gap/body/range work. Phase 19.6 had 24/54 identities non-comparable, while 0/30 comparable identities met its frozen continuation conjunction (`Phase23_Comprehensive_MultiAsset_EDA.md:37-40`; `Phase19_6_Failure_Attribution.md`). Phase 21–23 added ledger/description/readiness work, not a new predictive feature search. Phase 27/28 and Phase 29/30 results are indexed without being repeated here.

A compact candidate-to-prior mapping is saved in `prior_hypothesis_dedup_matrix.csv`. In brief:

| Rank | Track/candidate | Pre-outcome feasibility score | Gate | Rationale |
|---:|---|---:|---|---|
| 1 | C — DXY native cumulative variance | 10/15 | Conditional | Distinct native target pairing and enough rows for design arithmetic; missing provider/interval identity, clocks and folds prevent a complete protocol. |
| 2 | B — strict-prior VIX → ^GSPC variance | 9/15 | Blocked | Target pairing differs, but VIX family overlaps Phase 14.1 and information timing/units are not verified. |
| 3 | A — XAG native risk / XAU-XAG association | 8/15 | Blocked | Already described in Phases 22/23; unresolved event is an absolute gate. |
| 4 | D — GOLD COT predictive input | 6/15 | Blocked | Release/vintage clocks absent; only descriptive work supported. |

Scores use only the fixed feasibility rubric (novelty, source/target feasibility, information-set defensibility, sample/fold sufficiency, falsifiability/interpretability), each 0–3. They do not use predictive outcome scores. Absolute blocks override totals. Full per-dimension scores and justification are in `candidate_ranking.json`. **Selected: zero protocols.**

## 5. Information-clock and provenance gaps

The current inventory explicitly lacks `available_at`, `published_at`, `completed_at`, `bar_start_time`, `is_complete`, `session_id`, `vintage_id`, `revised_at`, and `source_access_log`; `ingested_at` is ingestion metadata, not authenticated historical availability. Per-source consequences and evidence are recorded in `time_availability_gap_register.json`.

Observed labels (TradingView/OANDA, yfinance, FRED, CFTC) are not independent provider authentication. Date labels do not establish bar completion or same-time knowledge. The `777:777:` snapshot and serialized source fingerprints provide current snapshot identity only; no historical access log establishes an untouched sample. No prediction targets were built or labels scored for this phase.

## 6. Independent reviewer readiness

The independent skeptical review did not draft protocols or query PostgreSQL. Results:

| Candidate | Review | Blocker |
|---|---|---|
| XAGUSD native variance / XAU-XAG | `BLOCKED` | Unresolved event and missing source/session clocks; same-date association is descriptive. |
| Strict-prior VIX → ^GSPC variance | `BLOCKED` | Product identity/units, strict-prior availability clocks and eligible counts missing; overlaps prior VIX feature family. |
| DXY native variance | `CONDITIONAL` | Could be exploratory only after exact source identity, timing, data key, fold/purge and warmup contract; no reviewer PASS or draft now. |
| Macro predictors / predictive COT | `BLOCKED` | Publication/release, timezone, revision/vintage and as-of clocks absent. |

Reviewer evidence and per-candidate findings are in `independent_gate_a_review.json`. No untouched holdout or PIT claim is supported. A future DXY proposal needs a separate Gate A review after its source and fold contract is complete.

## 7. Phase 29 quarantine and historical results

Phase 29.1 preserved an 11-artifact quarantine index at `reports/figures/2026-11-09_12-42-54_phase29_1_qlike_provenance_audit/phase29_quarantine_index.json`. It records one incident-only `score_reconciliation.json`; status-only stubs `tail_sensitivity.json`, `paired_loss_attribution_by_horizon.csv` (3 rows, 30 blank metric cells), `fold_horizon_diagnostics.csv` (9 rows, 90 blank metric cells), and `numerical_audit.json`; three non-empirical figures; and three post-gate derivative summaries (`cross_asset_evidence_matrix.json/.md`, `future_hypothesis_registry.json`). All are preserved and `downstream_use=BLOCKED` in the index. Phase 30's source index used approved certified Phase 28.2 evidence, excluding the quarantined summaries. Do not feed any of these 11 outputs into candidate discovery; cite the pre-existing source reports/artifacts directly. The quarantine inventory is preserved unchanged; use explicit status-only exclusion rules in future runs.

## 8. Repository and preservation status

- At entry, `HEAD=9e5454c07abad349c7e9669c8c08474fc9e5a970` and `git status --short` had 445 entries. This pre-existing dirty state was retained; this phase did not reset, clean, reformat or commit it.
- The inventory-only run created its new run bundle and persisted no raw rows. Phase 31's report and run bundle are new outputs. No source code, frozen protocol, historical result, manifest or ledger file was edited by this phase.
- No Phase 21/24 ledger was opened or read/written. The existing Phase 27 report records Phase 21's prior anchored SHA-256 as `657f679a5f9380b6643669a954674d9cc6937deb0a1e22585953b124cd509d72` and a six-record chain; this was not reverified now because the Phase 31 brief prohibits ledger reads. Phase 24's report says no ledger file was present at that prior check; this was not re-opened. Current byte integrity therefore remains unverified by this phase.
- Historical manifests were read as documentary evidence; this phase did not alter them. Matching hashes authenticate bytes only, not mathematical or market-data correctness.
- Focused pure/synthetic contracts: `tests/eda/test_phase23_comprehensive.py` passed **6/6** using global pytest with `PYTHONPATH=src`; the project venv lacked pytest. `compileall` for the inspected Phase 23 CLI/module and `git diff --check` passed. Full repository tests were not run. Exact commands/results are in the Phase 31 run folder’s `validation.json`.

## 9. Missing evidence ranked by severity

1. **Critical for any predictive information set:** authenticated instrument/provider identity, session/calendar/timezone and close semantics, completed-bar/availability timestamps, revision/vintage behavior and data access history for market series.
2. **Critical for silver:** explain/resolve XAGUSD 2026-01-29 source anomaly using source evidence, preserving original row and separate sensitivity cases.
3. **Critical for VIX and DXY candidates:** VIX product units/methodology and ^GSPC/VIX synchronization; DXY provider symbol/interval/session/source identity.
4. **Critical for macro/COT prediction:** actual release/publication instant, timezone, vintage/revision, holiday and availability history; report/observation dates alone are insufficient.
5. **Required before any separate protocol:** exact candidate data fingerprint/access scope, row-key definition, origin/target maturity semantics, warmup, outer/inner folds, purge/embargo and non-overlap counts; independently checked without outcome shopping.
6. **Independent validation:** no untouched holdout or complete access log is evidenced. Do not describe reused rows as independent or confirmatory.

## 10. Minimum next action

Ask the data owner/provider pipeline for an auditable source-identity and clock record for `DX-Y.NYB` (provider instrument ID, interval, session/calendar/timezone, close and bar-completion time, historical availability/revision policy, and access history). If that evidence is available, freeze a DXY row-key/fold/purge contract and assess eligible counts under explicit `EXPLORATORY_OFFLINE` date-label assumptions; then obtain an independent Gate A PASS before creating any separately versioned draft. If those records cannot be produced, defer DXY and keep the terminal decision conditional or stop; do not substitute assumed PIT or a new predictive search.

## 11. Evidence-backed decision

`CONDITIONAL_PROTOCOLS_TIMING_OR_QUALITY_PENDING`. The current database snapshot verifies coverage and descriptive source fields only. No proposal can presently claim a defensible historical information set, an independent holdout, or prospective readiness. The only plausible future protocol is DXY native variance under a deliberately limited exploratory date-label contract, subject to source and fold evidence first. No Phase 21/24 ledger action and no Phase 21/24 byte recheck occurred.

## Evidence pointers

The machine-readable report companions are in `reports/figures/2026-11-09_14-45-00_phase31_multi_asset_research_expansion/`: `warehouse_inventory_snapshot.json`, `prior_hypothesis_dedup_matrix.csv`, `four_track_feasibility.json`, `time_availability_gap_register.json`, `candidate_ranking.json`, `research_decision.json`, `independent_gate_a_review.json`, and `run_manifest.json`. The report is `EDA/Final_Report/Phase31_Multi_Asset_Research_Expansion.md`.
