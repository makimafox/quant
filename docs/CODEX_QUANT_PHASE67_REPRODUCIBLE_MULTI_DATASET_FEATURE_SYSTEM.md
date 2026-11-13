# Phase 67 — Reproducible Multi-Dataset Feature System

**Date:** 2026-11-13  
**Database snapshot:** `783:783:` (`REPEATABLE READ READ ONLY`)

## Outcome

Implemented a reusable, versioned feature-matrix pipeline over the three authorized source tables. It records source lineage and computation hashes per row, checks the dataset-scoped owner attestation before warehouse reads, writes deterministic matrix bundles, and verifies bundle inputs before producing descriptive statistics. Every generated feature remains `HISTORICAL_DESCRIPTIVE_ONLY`; the pipeline did not join sources or run predictive/model validation.

## Warehouse discovery

| Relation | Rows | Inventory notes |
| --- | ---: | --- |
| `public.market_prices` | 12,706 | Daily rows for XAUUSD, XAGUSD, S&P 500, VIX, and DXY. Source clocks are incomplete; provider/exchange/interval metadata is absent for yfinance rows. Volume meaning and revisions are unresolved. |
| `public.macro_indicators` | 6,380 | CPIAUCSL, DFF, and DFII10 at native recorded cadence. CPI has one missing value; DFII10 has 110. Release/vintage timestamps are absent. |
| `public.cot_positioning` | 522 | Weekly GOLD positioning. Publication/vintage timestamps are absent. |
| `public.quant_daily_features` | 2,068 | Inventoried but excluded from transforms: observation-date alignment is explicitly exploratory and non-PIT, with unresolved outliers. |
| `public.view_gold_eda_daily` | 2,068 | Inventoried view with no declared primary key; `trade_date` is unique in this snapshot. Not used as a source. |

Full schemas, null counts, source metadata, candidate keys, and quality notes are recorded in [`dataset_inventory.json`](../research/features/dataset_inventory.json). The authorization record is [`data_use_authorization.json`](../research/features/data_use_authorization.json); it is a hash-bound owner attestation in the repository and is not independent vendor-rights verification.

## Engineered matrices

The matrices are stored under [`matrices/2026-11-13_snapshot_783/`](../research/features/matrices/2026-11-13_snapshot_783/). They contain 19,608 total rows across source-native datasets:

| Matrix | Rows | Features |
| --- | ---: | --- |
| Market prices | 12,706 | 6: path efficiency, directional balance, realized volatility, Parkinson volatility, Garman–Klass volatility, close location value |
| Macro indicators | 6,380 | 1: native-frequency change |
| COT positioning | 522 | 2: net-position change and net-position share |

Nine feature definitions are cataloged in [`feature_registry.md`](../research/features/feature_registry.md) and the bundle registry. Per-row output includes dataset and instrument identity, source timestamp, null availability time, historical-only status, source snapshot, row lineage, input-lineage hash, and computation hash. Outputs preserve warmup and invalid-input missingness.

Coverage in the generated features is 99.2–100% for market features (close-location coverage is 100%; rolling features retain warmup/quality gaps), 97.5% for CPI, 100% for DFF, 91.5% for DFII10, and 99.8–100% for COT. Initial null values are preserved rather than filled.

## Diagnostics

The matrix verification and descriptive diagnostics are recorded in [`statistical_diagnostics.json`](../research/features/matrices/2026-11-13_snapshot_783/statistical_diagnostics.json). All matrix hashes, row counts, availability fields, registry and implementation hashes passed verification. Parkinson and Garman–Klass volatility are highly redundant in each market instrument (Spearman rho 0.9849–0.9955; 2,494–2,563 paired rows). This is a descriptive redundancy flag, not an inferential or predictive result. Diagnostics do not test target association, feature stability, or model usefulness.

No cross-source join was performed: market bars, macro releases, and COT reports lack verified historical availability clocks. The repository contains a guarded as-of alignment API for future use; it requires PIT evidence bound to source data and matrix manifests and exact instrument IDs. No current matrix qualifies for that API.

## Reproduction and verification

```sh
PYTHONPATH=src ./.venv/bin/python -m quant.eda.features.feature_matrix --output-dir research/features/matrices/2026-11-13_snapshot_783
PYTHONPATH=src ./.venv/bin/python -m quant.eda.features.matrix_diagnostics research/features/matrices/2026-11-13_snapshot_783
PYTHONPATH=src ./.venv/bin/python -m pytest tests/eda/test_feature_matrix_contracts.py tests/eda/test_matrix_diagnostics.py tests/eda/test_price_structure_features.py tests/eda/test_volatility_features.py tests/eda/test_macro_cot_features.py tests/eda/test_ohlc_snapshot_feature.py tests/eda/test_feature_registry.py tests/eda/test_pit_features.py tests/eda/test_feature_readiness.py -q
```

The focused suite passed: **56 tests**. Matrix generation used a read-only repeatable-read transaction and performed no database writes. The work reused existing research formulas where available; none of the nine features is presented as novel or approved for prediction.
