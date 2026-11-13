# Phase 68 — Parallel Quant Feature Family Expansion

**Date:** 2026-11-13  
**Source snapshot:** `783:783:` (`REPEATABLE READ READ ONLY`)

## Result

Added seven tested descriptive transforms across market structure, volatility dynamics, macro dynamics, and COT composition. Integrated them into the dataset-aware registry and reproducible batch writer. Rebuilt the matrices and verified a deterministic replay against the same warehouse snapshot. No targets, predictive models, cross-source joins, external observations, or warehouse writes were used.

## Data and authorization

Work used the Phase 67 live-schema inventory, authorized dataset list, and existing matrix registry. The three transformed sources remain `public.market_prices` (12,706 rows; five daily-labelled instruments), `public.macro_indicators` (6,380 rows; CPIAUCSL, DFF, DFII10 at native cadence), and `public.cot_positioning` (522 weekly GOLD rows). Their source/ingestion dates do not verify historical bar completion, macro publication/revision time, or COT publication/vintage time. Authorization remains an owner attestation for internal feature engineering; source/vendor terms were not independently checked.

## Worker outcomes

Four specialized workers inspected the inventory and prior registry before implementation. Market, volatility, and macro ran concurrently; the fourth worker began when the active-agent limit freed a slot. All workers owned separate module and test files. The runtime did not expose per-agent token or cost accounting.

| Family | Implemented | Rejected or blocked |
| --- | --- | --- |
| Market structure | `candle_body_range_fraction`; `open_to_prior_close_log_change` | Rejected wick imbalance as algebraically recoverable from body fraction and existing close-location value. Rejected prior close-return skew/autocorrelation/drawdown families as already registered. Did not interpret open/previous-close change as overnight due unknown session semantics. |
| Volatility dynamics | `log_range_autocorrelation_1_20` | Rejected semivolatility, EWMA, return autocorrelation, volatility-of-variance, and regime ratios already present in the older registry. |
| Macro dynamics | `macro_change_acceleration`; `macro_change_directional_balance_20`; `macro_change_volatility_20` | Rejected yield spread and macro-market interactions because historical release/availability times are unknown. CPI changes require consecutive months; other changes use adjacent stored native observations. |
| COT positioning | `cot_noncommercial_spread_share` | Rejected duplicate net-position change and net/open-interest crowding; rejected vintage change because publication and vintage clocks are absent. The selected ratio describes aggregate category composition, not individual traders. |

## Matrix and data coverage

The regenerated bundle is [`matrices/2026-11-13_snapshot_783/`](../research/features/matrices/2026-11-13_snapshot_783/). It has **19,608 rows** and **16 feature definitions** across three unjoined matrices:

| Matrix | Rows | Features | Coverage of new transforms |
| --- | ---: | ---: | --- |
| Market | 12,706 | 9 | Body fraction 100%; open/prior-close 100%; range autocorrelation 99.2–99.3%. |
| Macro | 6,380 | 4 | Acceleration: CPI 95.8%, DFF 99.9%, DFII10 87.3%. Directional balance and change dispersion: CPI 72.9%, DFF 99.5%, DFII10 27.6%; source nulls and gaps remain missing. |
| COT | 522 | 3 | Noncommercial spread share 100%. |

Each matrix row retains dataset/instrument identity, timestamp, source snapshot, feature version, source lineage, dependency-window lineage hash, computation hash, and null availability time. All output rows are `HISTORICAL_DESCRIPTIVE_ONLY`. The updated dataset-aware registry and canonical global registry are included and hash-verified by the bundle manifest. Screening decisions are recorded in [`phase68_screening.json`](../research/features/phase68_screening.json).

## Statistical diagnostics

The updated descriptive diagnostic artifact is [`statistical_diagnostics.json`](../research/features/matrices/2026-11-13_snapshot_783/statistical_diagnostics.json). It verifies matrix hashes, counts, null availability fields, registries, screening record, and implementation hashes. No new feature pair crossed the configured high-redundancy cutoff (`abs(Spearman rho) >= 0.98`). The existing Parkinson and Garman–Klass volatility pair remains above that cutoff for all five market instruments (rho 0.9849–0.9955). These are descriptive pairwise correlations, not inferential or predictive evidence. No stability or target-association test was performed.

## Verification

The matrix writer was run twice against snapshot `783:783:`; all three CSV hashes, row counts, and bundle-registry hash matched exactly. Diagnostics completed with `verification: PASS`. The focused suite passed **79 tests**, including the new market, volatility, macro, and COT modules and the matrix contract/diagnostics suites.

```sh
PYTHONPATH=src ./.venv/bin/python -m quant.eda.features.feature_matrix --output-dir research/features/matrices/2026-11-13_snapshot_783
PYTHONPATH=src ./.venv/bin/python -m quant.eda.features.matrix_diagnostics research/features/matrices/2026-11-13_snapshot_783
PYTHONPATH=src ./.venv/bin/python -m pytest tests/eda/test_feature_matrix_contracts.py tests/eda/test_matrix_diagnostics.py tests/eda/test_price_structure_features.py tests/eda/test_volatility_features.py tests/eda/test_market_dynamics.py tests/eda/test_volatility_dynamics.py tests/eda/test_macro_cot_features.py tests/eda/test_macro_dynamics.py tests/eda/test_cot_dynamics.py tests/eda/test_ohlc_snapshot_feature.py tests/eda/test_feature_registry.py tests/eda/test_pit_features.py tests/eda/test_feature_readiness.py -q
```

The independent audit found no material issues after one lineage correction: `open_to_prior_close_log_change` now declares its full OHLC quality dependency. The auditor verified formulas, prior-registry deduplication, source separation, artifact hashes, and the 79-test result. The as-of API is covered by software fixtures; these descriptive matrices are not PIT eligible. Predictive usefulness is not established; any future PIT or model use requires authenticated source availability and a separate eligible evaluation design.
