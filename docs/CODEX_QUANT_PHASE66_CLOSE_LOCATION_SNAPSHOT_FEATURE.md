# Phase 66 — Close Location Snapshot Feature

## Decision

`ENGINEERED_FEATURE; SNAPSHOT_SCOPED; NOT_PREDICTIVELY_VALIDATED`.

Implemented a single-row descriptive transform from an existing authorized
internal observation. No model was fit, no target was built, and no source or
Airflow infrastructure was changed.

## Definition

For one quality-valid OHLC observation with nonzero range:

\[
\mathrm{CLV}_t = \frac{2C_t-H_t-L_t}{H_t-L_t}
\]

It lies in `[-1, 1]`: `-1` places the close at the low, `+1` at the high, and
`0` at the range midpoint. A zero-width range is undefined. The implementation
fails closed on invalid/missing status, nonfinite or nonpositive OHLC, an
incoherent range, a missing source identity, or anything other than one input
row.

This is a descriptive close-placement transform. Prior research evaluated OHLC
body, range, range-volatility estimators, and their interactions. No claim is
made that close location is a novel or predictive signal, and it is not
enabled for predictive screening.

## Source and timing

- Source: `quant_warehouse.public.market_prices`, `symbol='XAUUSD'`.
- Snapshot: PostgreSQL repeatable-read, read-only transaction `783:783:`.
- Latest stored `trade_date`: `2026-11-05`.
- Source identity: TradingView, `OANDA:XAUUSD`, OANDA, `1d`.
- Feature value: `0.055206782732513386`.
- Feature decision/availability time: `2026-11-12T16:37:57.503560+00:00`, after reading the row and computing it.

The input includes provider timestamp labels and batch `ingested_at` only as
lineage. They do not establish the historical bar-completion or first-available
time. The feature is usable only as a current-snapshot descriptor; no historical
prediction-time availability is asserted.

## Evidence

- Implementation: `src/quant/eda/features/ohlc_snapshot.py`.
- Shared feature transform and catalog entry: `src/quant/eda/features/registry.py`.
- Correctness tests: `tests/eda/test_ohlc_snapshot_feature.py` — 3 passed.
- Live dependency artifact: `research/features/implementations/xauusd_snapshot_close_location_value.json`.
- Reproducibility manifest: `research/features/manifests/xauusd_snapshot_close_location_value.json`.
- Replay from the saved dependency row reproduced the feature value and dependency hash exactly.
- Registry entries: `research/features/registry.json` and `research/features/feature_registry.md`.

The tests establish arithmetic, bounds, zero-range behavior, input validation,
and deterministic lineage on isolated fixtures. The live artifact establishes
that the transform can be computed from the current authorized database row.
Neither is evidence of statistical association or predictive value. No Gate B
or Gate C analysis was run.
