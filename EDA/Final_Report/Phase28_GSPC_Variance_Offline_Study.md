# Phase 28 — ^GSPC Variance Offline Study

**Decision: `BLOCKED_PROTOCOL_INCOMPLETE`.** Gate A stopped the study before any Phase 28 PostgreSQL query, target construction, model fit, fold evaluation, or score calculation. This is a protocol-completeness block, not a negative model result and not a blanket point-in-time restriction.

## Gate A finding

The Phase 28 objective requires confirmation of a fixed **six-row feature panel** with exact identifiers and transformations, and directs the study to stop if those rows are ambiguous ([objective §1.4–§2](/Users/taechin_kittikraisak/Documents/GitHub/quant/docs/CODEX_QUANT_PHASE28_GSPC_VARIANCE_MODEL_STUDY.md:26)). The actual Phase 27 candidate instead explicitly says its panel contains four definitions: `squared_return`, `realized_variance_5`, `realized_variance_20`, and `volatility_of_variance_20` ([draft lines 7, 16–23](/Users/taechin_kittikraisak/Documents/GitHub/quant/reports/figures/2026-11-09_01-12-39_phase27_feature_readiness/phase28_preregistration_candidate.md:7)).

The six `experiment_ready` records in the Phase 27 matrix are not six feature definitions. The matrix row grain is asset × feature-family × target × horizon; the six ^GSPC records are two family categories (`return_magnitude_predictor`, `variance_state_or_har_summary`) each repeated for h=1/5/20. The matrix has no feature-identifier column ([readiness matrix](/Users/taechin_kittikraisak/Documents/GitHub/quant/reports/figures/2026-11-09_01-12-39_phase27_feature_readiness/feature_readiness_matrix.csv)). An independent read-only Gate A reviewer reached the same conclusion. The reproduced static check is [protocol_gate_audit.json](../../reports/figures/2026-11-09_09-12-18_phase28_gspc_variance_offline/protocol_gate_audit.json); blocker details are in [protocol_issue_list.json](../../reports/figures/2026-11-09_09-12-18_phase28_gspc_variance_offline/protocol_issue_list.json).

Do not infer that two features should be added, select them based on past scores, or reinterpret the matrix categories as feature IDs. The controlling requirement and candidate panel must be reconciled explicitly before freezing a study protocol.

## What is specified and what remains to freeze

The Phase 27 draft does specify cumulative realized variance `RV[t,h]=sum(j=1..h, (log(C[t+j]/C[t+j-1]))^2)` for native-row h=1/5/20, a `1e-12` numerical floor, assumed after-close information cutoff, Ridge versus EWMA(0.94), the `{0.1,1,10}` alpha grid, chronological fold proportions, horizon purge, matched-origin comparisons, bootstrap count/block rule/seed, and a stopping gate. Those choices were reviewed but not executed.

Before Gate A can pass, the protocol owner must:

1. Reconcile four specified features versus the required six. If six are intended, provide the two additional feature IDs, formulas, lags/minimum history, source lineage and availability rules; if four are intended, explicitly revise the controlling six-row requirement and obtain a fresh independent review.
2. After that panel is fixed, capture a single PostgreSQL `REPEATABLE READ, READ ONLY` ^GSPC source snapshot without constructing targets. Freeze its query/version and source fingerprint, allowable dates, exact train/validation date bounds, expected per-fold counts, and the matching code/lineage hashes in the protocol before any label calculation or fit.

## Work performed and not performed

This Phase 28 preflight inspected repository documents, contracts, code, and prior aggregate artifacts. It used the existing Phase 27 PostgreSQL inventory; **Phase 28 itself did not access PostgreSQL**. The static Gate A check ran once and reported the mismatch. An independent protocol reviewer confirmed it. No new unit or repository test suite was run because no Phase 28 implementation was made and the protocol gate failed before model work. Closeout checks passed: `compileall`, `multi_asset_forward_cli --help`, `forward_cli --help`, and `git diff --check`. These checks do not test predictive performance.

| Study activity | Phase 28 result |
|---|---:|
| Supervised models fit | 0 |
| Feature sets evaluated | 0 |
| Horizons scored | 0 (h=1/5/20 remain proposed only) |
| PostgreSQL snapshots queried | 0 |
| Target labels materialized/read | 0 |
| Fold evaluations / QLIKE comparisons | 0 |

The run intentionally contains no `phase28_protocol_frozen.json`, dataset audit, fold manifest, per-origin predictions, metrics, paired intervals, or study figures. Those would falsely imply protocol approval or empirical execution. The gate record and its manifest are under `reports/figures/2026-11-09_09-12-18_phase28_gspc_variance_offline/`.

## Prior evidence and limitations retained

Phase 15.3’s XAU study is historical development evidence, not validation of this ^GSPC candidate. Phases 19.5–19.6 remain negative for the tested gap/range candidates. Phase 20 concluded `STOP_NO_NEW_EVIDENCE`; Phases 22–23 found the ^GSPC own-variance question feasible for later contract review, while documenting reused history and unverified source clocks. Phase 24 committed no multi-asset forecast; Phase 26 remains `FIX_INGESTION_BUG_PENDING_VERIFICATION`. Nothing in this gate changes those decisions. Relevant evidence: [Phase 15.3](/Users/taechin_kittikraisak/Documents/GitHub/quant/EDA_MISSION.md:203), [Phase 19.6](/Users/taechin_kittikraisak/Documents/GitHub/quant/EDA/Final_Report/Phase19_6_Failure_Attribution.md), [Phase 20](/Users/taechin_kittikraisak/Documents/GitHub/quant/EDA/Final_Report/Phase20_Research_Reset.md), [Phase 22](/Users/taechin_kittikraisak/Documents/GitHub/quant/EDA/Final_Report/Phase22_Multi_Asset_Research.md), [Phase 23](/Users/taechin_kittikraisak/Documents/GitHub/quant/EDA/Final_Report/Phase23_Comprehensive_MultiAsset_EDA.md), [Phase 24](/Users/taechin_kittikraisak/Documents/GitHub/quant/EDA/Final_Report/Phase24_Multi_Asset_Forward_Ledger.md), and [Phase 26](/Users/taechin_kittikraisak/Documents/GitHub/quant/EDA/Final_Report/Phase26_Goal_Check.md).

`^GSPC` data through 2026-11-05 were already inspected in prior phases and are not an independent holdout. Provider identity/interval, session/timezone, bar-completion, availability, revision, and trusted commit clocks remain unverified. These are retained as exploratory limitations; the present block is specifically the unresolved feature-panel contract plus missing exact snapshot/fold manifest.

## Ledger safety and next gate

The read-only Phase 21 file hash is unchanged at `657f679a5f9380b6643669a954674d9cc6937deb0a1e22585953b124cd509d72`; the saved audit reports a valid six-record chain headed by `289edc7321db52a1bea2c53cfc97596ab27bc807f21d07ee82e70218547cfa63`, three pending forecasts, and zero matured/scored. No Phase 24 SQLite ledger exists. See [ledger_integrity.json](../../reports/figures/2026-11-09_09-12-18_phase28_gspc_variance_offline/ledger_integrity.json). No ledger was opened for writing or changed.

**Next gate:** resolve the feature-panel cardinality in writing, then prepare a new complete protocol and independent Gate A review. Only after that gate passes may a read-only source snapshot be frozen and the one-pass offline study considered. No Phase 28 model study has started.
