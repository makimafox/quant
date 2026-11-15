# Phase 28.1 — ^GSPC Protocol Reconciliation

**Decision: `PHASE28_PROTOCOL_READY_FOR_BOUNDED_OFFLINE_EXECUTION`.** Independent Gate A review and final package check passed. Protocol SHA-256: `a6bdecf41d55ce99dbeb06a177936fd8c785b846269469743a8179fc53b447ef`. No Phase 28 modeling was performed.

## Panel and amendment

The Phase27 candidate has exactly four unique model inputs: `squared_return`, `realized_variance_5`, `realized_variance_20`, and `volatility_of_variance_20`. The six ready rows in the matrix are two feature families (`return_magnitude_predictor`, `variance_state_or_har_summary`) × three horizons (1, 5, 20); they do not identify six input columns. The matrix contains no stable row-ID column, so the crosswalk records selectors and leaves `readiness_row_ids` empty. All four definitions are retained; none was added or selected based on performance. See `feature_panel_crosswalk.json` and `feature_count_reconciliation.json`.

Amendment A1 changes only (a) the four-versus-six interpretation, (b) the inner split boundary to use `M=b_j-h` after the outer purge, and (c) explicit source fingerprint serialization/validation. All feature formulas and statistical choices are inherited unchanged from the Phase27 candidate. Historical Phase27/XAU lineage is preserved; v2 maps these candidate features to ^GSPC close.

## Target and information set

At assumed after-close origin t, `r[t]=ln(C[t]/C[t-1])`; the four inputs use only ^GSPC close through t. Historical PIT, provider identity, completion clocks, and session semantics remain unverified. Target for h∈{1,5,20} is `RV[t,h]=sum(j=1..h, r[t+j]^2)`: cumulative unannualized realized variance over subsequent native observations, not square-root volatility. Warmup is 20 native returns; keep missing warmup rows, use common complete rows, and fit standardization only on each training partition. No VIX/cross-asset inputs are used.

## Source and folds

Four metadata-only PostgreSQL transactions used `REPEATABLE READ, READ ONLY`, database `quant_warehouse`, snapshot `777:777:`, the same snapshot `777:777:` in all four transactions (02:32, 02:34:58, 02:39:13, and 02:55:10 UTC; the latest transaction time was `2026-11-09T02:55:10.097312Z`). It selected schema tuples, ordered ^GSPC date keys, duplicate/provenance aggregates, and a NULL-close count only. There were 2,513 unique keys from 2016-11-07 through 2026-11-05; zero close NULLs; date-key SHA-256 `db306fe4d60067d9d00f85968c5cdee9c90dbb904728ad79a90159cd5eb43bf1`. Provenance is yfinance-labeled with provider symbol, interval, and exchange not supplied. This fingerprint proves key identity only. The exact current schema is frozen as ordered `(ordinal_position,column_name,data_type,is_nullable)` tuples, compared field-by-field with no schema hash. Before any future feature/target derivation, execution must validate that schema and key fingerprint, then validate positive finite closes and compute the exact ordered-close SHA-256 serialization frozen in `source_fingerprint_contract.json`. That value digest has not been computed in Phase28.1.

Outer fold boundaries use floor(.50/.67/.84*N_h), expanding windows, and an h-origin purge. Exact outer date labels and counts are below; all 18 inner fold date ranges/counts and target endpoint date keys are in `fold_contract.json`. Amendment A1 defines inner parent `M=b_j-h`; each inner split purges h origins, ensuring tuning target windows mature before outer validation starts. Overlapping target windows among validation origins are retained; train-to-validation target overlap is prohibited.

| h | Fold | Train origins and date range | Purge date(s) | Validation origins and date range | Target endpoint dates |
|---:|---:|---|---|---|---|
| 1 | 1 | 1,245; 2016-12-06–2021-11-15 | 2021-11-16 | 423; 2021-11-17–2023-07-26 | 2021-11-18–2023-07-27 |
| 1 | 2 | 1,668; 2016-12-06–2023-07-25 | 2023-07-26 | 424; 2023-07-27–2025-04-03 | 2023-07-28–2025-04-04 |
| 1 | 3 | 2,092; 2016-12-06–2025-04-02 | 2025-04-03 | 399; 2025-04-04–2026-11-04 | 2025-04-07–2026-11-05 |
| 5 | 1 | 1,239; 2016-12-06–2021-11-05 | 2021-11-08–12 | 422; 2021-11-15–2023-07-21 | 2021-11-22–2023-07-28 |
| 5 | 2 | 1,661; 2016-12-06–2023-07-14 | 2023-07-17–21 | 423; 2023-07-24–2025-03-28 | 2023-07-31–2025-04-04 |
| 5 | 3 | 2,084; 2016-12-06–2025-03-21 | 2025-03-24–28 | 399; 2025-03-31–2026-10-29 | 2025-04-07–2026-11-05 |
| 20 | 1 | 1,216; 2016-12-06–2021-10-05 | 2021-10-06–2021-11-02 | 420; 2021-11-03–2023-07-07 | 2021-12-02–2023-08-04 |
| 20 | 2 | 1,636; 2016-12-06–2023-06-07 | 2023-06-08–2023-07-07 | 421; 2023-07-10–2025-03-12 | 2023-08-07–2025-04-09 |
| 20 | 3 | 2,057; 2016-12-06–2025-02-11 | 2025-02-12–2025-03-12 | 396; 2025-03-13–2026-10-08 | 2025-04-10–2026-11-05 |

## Frozen study plan and limits

The Phase27 plan remains one Ridge family with per-horizon alpha grid {0.1,1,10}, selected on inner QLIKE; EWMA(0.94) is the fixed baseline. QLIKE is `log(max(f,1e-12))+y/max(f,1e-12)`. Paired delta is Ridge minus EWMA. Inference is 10,000 within-fold circular moving-block bootstrap replicates, seed 2701, 98.333333% one-sided UCB per each of three co-primary horizons. Continue only if all pooled mean deltas and UCBs are below zero. No empirical scoring occurred here.

Gate A actions: target reads 0; target labels constructed 0; model fits/tuning 0; QLIKE 0; forecast commitments 0; PostgreSQL writes 0; protected holdout access 0. Independent Gate A review passed the protocol contract and package check after verifying the exact schema comparison, value-digest serialization, corrected fold contract, four IDs versus six rows, one-run/no-search budget, and protocol SHA-256. The complete review history is in `independent_gate_a_review.md`.

Synthetic-only contract tests: 10 passed, 0 failed. See `test_results.json` and `test_protocol_contract.py`. The Phase21 SQLite ledger remains 98,304 bytes with SHA-256 `657f679a5f9380b6643669a954674d9cc6937deb0a1e22585953b124cd509d72`; saved chain head `289edc7321db52a1bea2c53cfc97596ab27bc807f21d07ee82e70218547cfa63`; three pending and zero matured/scored. Phase24 ledger remains absent. The worktree was broadly dirty before this run; no unrelated changes were reset or staged.

**Next authorized step after independent PASS:** a separate Phase28 execution under `phase28_protocol_v2.json`, beginning with exact schema/key/source and value-digest validation. This reconciliation does not authorize model fitting.
