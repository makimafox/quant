# Phase 48 — Engineered Database Snapshot Feature

**Status:** `ENGINEERED_FEATURE` — snapshot-scoped  
**Source:** Live Docker `quant_warehouse`, queried read-only  
**Empirical-data rule:** The saved feature and its 21 source rows came from the internal database. No synthetic or external observations contributed to the result. Synthetic values in unit tests are test fixtures only.

## Objective and boundary

Implement a deterministic feature from real internal data with a complete record of the database snapshot and source rows. The deliverable is one current XAUUSD snapshot feature. It makes no claim about historical vendor availability, statistical value, or predictive performance.

## Feature definition

- **Feature ID:** `xauusd_snapshot_realized_volatility_20`
- **Hypothesis / interpretation:** A trailing realized-volatility statistic describes recent XAUUSD close-to-close return dispersion. It is a descriptive feature; this phase does not assert that it forecasts future returns or variance.
- **Source:** `quant_warehouse.public.market_prices` for `symbol='XAUUSD'`.
- **Formula:** `sqrt(sum((ln(close_i / close_(i-1)))^2))` across the 20 adjacent returns from the 21 latest database rows.
- **Ordering:** `trade_date`, unique and strictly increasing within the dependency window.
- **Quality rules:** Exactly 21 rows; positive finite closes; every row has `price_status='observed'`, `ohlc_valid=true`, and a parseable ingestion timestamp no later than computation time. Fails closed if any requirement fails.
- **Timing rule:** The feature is computed after reading the rows from one `REPEATABLE READ, READ ONLY` PostgreSQL snapshot. This is a current database-snapshot availability statement only. It does not certify that historical rows were available at their trade-date labels or authenticate vendor bar-completion times.
- **Missing-data rule:** No fill or imputation. Incomplete or invalid input raises an error.
- **Implementation:** Existing causal `realized_volatility_20` transform is reused by the new `quant-feature-snapshot` CLI and the `quant.eda.features` API.

## Result from the live database

- Feature value: `0.06711273645932263`
- Dependency dates: `2026-10-08` through `2026-11-05` (21 actual database rows)
- Latest stored market date: `2026-11-05`, seven calendar days before the computation date. These are database date labels; this does not establish the source bar's completion time.
- Feature available / decision time: `2026-11-12T12:09:28.190773+00:00`
- Database snapshot: `783:783:`
- Database server: `172.18.0.4:5432`
- Transaction: read-only
- Dependency SHA-256: `10186e13660005f0325e5268f3ed31ca014ffb6da39dd9fcc8fb86c1fd228f73`
- Snapshot-feature implementation SHA-256: `4123d0c9c032859f154631eeed22fb80719af5222eb103af050376ecd261389c`
- Shared transform implementation SHA-256: `2ed215495fff0e5adf173adb1a1721aab6d43fe25aac2df2e7dd0154857bb880`
- Full feature value, source identity, timestamps, and dependency rows: [`xauusd_snapshot_realized_volatility_20.json`](../research/features/implementations/xauusd_snapshot_realized_volatility_20.json)

## Verification

Command: `uv run pytest -q tests/eda/test_database_snapshot_feature.py`  
Result: **4 passed**. Tests cover deterministic calculation, future perturbation invariance at the feature origin, fixed trailing dependency count, mixed-source and input-quality failures, and re-computation from the actual live database artifact.

Command: `uv run quant-feature-snapshot research/features/implementations/xauusd_snapshot_realized_volatility_20.json`  
Result: command successfully read the live database and wrote the lineage artifact. Re-running against unchanged database rows reproduces the feature value and dependency hash; snapshot/computation timestamps naturally differ.

## Decision and limitations

Tier 1 is delivered for a database-snapshot feature: the transform is deterministic, integrated into the EDA feature package and CLI, tested against data read from the live warehouse, and saved with exact source dependencies and a hash. The calculation only uses observations visible in the captured database snapshot, so it contains no post-snapshot inputs.

This is not a historical row-by-row PIT certification. It is not a novel predictive hypothesis, a statistical validation, a model comparison, or a trading signal. Existing historical source-clock, untouched-holdout, and candidate-novelty limitations remain. No target was constructed and no model was fitted.

Independent review: **PASS for Tier 1, snapshot-scoped**, with the limits above. The auditor verified the explicit availability/decision time, source identity checks, real-row replay, future-perturbation test, and implementation hashes. Full record: [`phase48_independent_review.md`](../research/audits/phase48_independent_review.md).

## Reproduction

```bash
uv run quant-feature-snapshot research/features/implementations/xauusd_snapshot_realized_volatility_20.json
uv run pytest -q tests/eda/test_database_snapshot_feature.py
```
