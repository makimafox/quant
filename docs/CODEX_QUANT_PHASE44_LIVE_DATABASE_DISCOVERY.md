# Phase 44 — Live Database Discovery and Feature Readiness

**Status:** Complete for discovery and readiness only  
**Decision:** `BLOCKED_VALIDATION` for a new predictive feature/model  
**Data rule:** Empirical statements below come only from the existing live PostgreSQL warehouse. No synthetic or external observations were used.  
**Database access:** Read-only `REPEATABLE READ` transaction; source tables were not modified.

## Objective

Resume the quant research objective using actual database observations. Establish current warehouse coverage, source and clock limitations, and whether the proposed intraday co-jump feature can be studied from the available tables. Identify the next empirically defensible step without asserting that exploratory data support an operational or out-of-sample model.

This phase follows the user's explicit instruction to use the database and no synthetic analysis. It supersedes Phase 37's no-database-access scope for this phase only. It does **not** establish a new sealed holdout, authenticate source rights or availability clocks, or authorize a confirmatory performance claim. Phase 34's `NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED` remains in force.

## Frozen scope

- Inspect `market_prices` and `quant_daily_features` in the configured Docker PostgreSQL warehouse.
- Query schema, row coverage, null/quality counts, source labels, source/ingest timestamps, feature availability flags, and existing wide-table outlier status.
- Do not inspect Phase 21/24 ledgers or protected labels.
- Do not query external providers, download data, or use synthetic inputs.
- Do not construct forecast targets, fit/score models, search features, or claim predictive performance.
- Leave source tables and historical phase artifacts unchanged.

## Connection and reproducibility record

- Database: `quant_warehouse`; role: `quant`.
- Server address/port observed inside the connection: `172.18.0.4:5432`, consistent with the Docker Compose warehouse network.
- PostgreSQL snapshot identifier: `783:783:`.
- Repository base revision: `2c8aba2` (working tree contains unrelated pre-existing changes; Phase 44 added only its new docs/report/checkpoint and research inventory files).
- Transaction setting: `transaction_read_only=on`; isolation: `REPEATABLE READ`.
- Query implementation: direct SQLAlchemy connection using the repository `.venv` and `quant.data.warehouse.get_engine()`; no convenience loader that writes data was used.
- Exact aggregate SQL: [`research/data/phase44_queries.sql`](../research/data/phase44_queries.sql). It records no raw observation rows. The snapshot identifier documents the observed transaction; the live database does not provide a retained immutable snapshot for later replay.
- Aggregate snapshot and query SHA-256: [`research/data/snapshot_manifest.json`](../research/data/snapshot_manifest.json); SQL SHA-256 `b9078927561d6eac24d5734309741aabf6d78f5117bf1f21613f84a88ac7a693`.
- Snapshot date: 2026-11-12 (Asia/Bangkok).
- Extraction: aggregate-only; no raw observation rows were written to disk.

## Database findings

Persistent screening records: [`research/data/inventory.md`](../research/data/inventory.md) and [`research/hypotheses/hypothesis_registry.md`](../research/hypotheses/hypothesis_registry.md).

### `market_prices`

| Symbol | Rows | Date range | Source / interval | Null close | Invalid OHLC | Null raw provider timestamp |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| `XAUUSD` | 2,582 | 2016-11-06–2026-11-05 | TradingView / OANDA / 1d | 0 | 0 | 0 |
| `XAGUSD` | 2,582 | 2016-11-06–2026-11-05 | TradingView / OANDA / 1d | 0 | 0 | 0 |
| `^GSPC` | 2,513 | 2016-11-07–2026-11-05 | yfinance / not supplied | 0 | 0 | 0 |
| `^VIX` | 2,515 | 2016-11-07–2026-11-05 | yfinance / not supplied | 0 | 0 | 0 |
| `DX-Y.NYB` | 2,514 | 2016-11-07–2026-11-05 | yfinance / not supplied | 0 | 0 | 0 |

All five source groups have one `ingested_at` value per symbol, from a single historical load on 2026-11-07 UTC. This records the warehouse batch time, not when each observation first became available. XAUUSD/XAGUSD have one raw provider timestamp per daily row; for `^GSPC`, `^VIX`, and `DX-Y.NYB`, `provider_timestamp_raw` is the literal `not_supplied` on every row. The derived `source_timestamp_th` values for those yfinance series do not restore the missing provider event clock. Even the supplied TradingView timestamps do not authenticate feed identity, bar completion semantics, publication time, corrections, or historical availability. Cross-source rows therefore cannot be treated as synchronized point-in-time observations.

### `quant_daily_features`

- 2,068 rows, 2016-11-07–2026-11-05.
- All rows are labeled `exploratory_observation_date_aligned_not_pit` and `session_label_only_not_bar_end`.
- 93 rows have `outlier_review_status='unresolved'`.
- As-of-age counts (`age_days > 0`) are: S&P 500 79, VIX 77, DXY 77, 10-year real yield 94, CPI 2,003. Same-date alignment does not establish that these values were available at the gold prediction cutoff.
- This wide table is not suitable for a point-in-time-safe cross-asset model as currently documented.

### Intraday co-jump candidate

Neither table contains intraday quote events, minute bars, or the GC/VX event-time stream required by the existing co-jump feature implementation. Daily OHLC values cannot be relabeled as intraday quotes or used to infer unobserved co-jumps. The Phase 43 MBP-1 adapter is not evidence that such data exists in the warehouse and was not run.

## Research decision

`BLOCKED_VALIDATION` for the proposed co-jump feature and a new predictive model.

Reason: the required intraday observations are absent. The available daily gold series could support deterministic lagged, single-asset volatility features for a future **exploratory** study, but the source availability clock and untouched evaluation sample are not verified. Existing Phases 9–35 results also prevent treating their historical evaluation rows as a new holdout. No model was trained in this phase.

The internal database was used directly. No synthetic data, external data, provider calls, forecasts, or model results contributed to these findings.

## Next action

1. Keep the co-jump candidate stopped until intraday quote/event records and their availability/revision lineage exist in the internal database.
2. If continuing with daily gold research, first define a separate exploratory protocol for one lagged XAUUSD volatility-clustering feature against a fixed EWMA baseline, explicitly treating all previously exposed dates as development data. Freeze the transform, target, temporal folds, and stop conditions before constructing outcomes. The resulting score cannot establish independent out-of-sample performance or operational PIT validity.
3. Do not promote VIX or other cross-asset fields until same-origin availability is evidenced.

No further model fitting is authorized by this phase. A follow-up empirical phase must have its own `docs/` phase document and record the same database-only/no-synthetic rule.
