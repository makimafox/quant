# Phase 47 — Live Docker Database Refresh

**Status:** Complete — read-only inventory refresh  
**Database source:** Live Docker PostgreSQL containers  
**Data policy:** All observations and schema facts below came from database queries. No synthetic or external data was used. No database rows were changed or exported.

## Purpose

Verify the current live database state after the Phase 46 screen and check whether another running PostgreSQL service contains additional market-data tables or timing fields.

## Read-only observations

### Research warehouse (`quant_warehouse`)

Connected to Docker container `quant-warehouse` as role `quant` in a `REPEATABLE READ, READ ONLY` transaction.

- Snapshot: `783:783:`
- Database time: `2026-11-12 12:01:39.056717+00`
- Public application tables: `cot_positioning`, `macro_indicators`, `market_prices`, `quant_daily_features`
- `market_prices` coverage:

| Symbol | Rows | First trade date | Last trade date | Raw provider timestamp missing | Ingest batches |
| --- | ---: | --- | --- | ---: | ---: |
| `DX-Y.NYB` | 2,514 | 2016-11-07 | 2026-11-05 | 2,514 | 1 |
| `^GSPC` | 2,513 | 2016-11-07 | 2026-11-05 | 2,513 | 1 |
| `^VIX` | 2,515 | 2016-11-07 | 2026-11-05 | 2,515 | 1 |
| `XAGUSD` | 2,582 | 2016-11-06 | 2026-11-05 | 0 | 1 |
| `XAUUSD` | 2,582 | 2016-11-06 | 2026-11-05 | 0 | 1 |

Rows group into two source profiles: TradingView/OANDA/1d (5,164 rows) and yfinance/not_supplied/not_supplied (7,542 rows). Each profile has one ingestion batch. The timestamp-field search found ingestion and market-availability status columns, but no columns named for event time, publication, revision, vintage, receipt, or completion. Existing Phase 46 source-profile and availability findings are unchanged.

XAUUSD and XAGUSD each have 2,582 rows with `volume_status='observed'`; their observed volume ranges are 4–2,759,675 and 3–907,179, respectively. These are stored values and status counts; this query does not authenticate their economic units.

### Airflow PostgreSQL (`airflow`)

Connected read-only to Docker container `quant-postgres-1` using its configured `airflow` database and role. The database contains 50 public tables, including Airflow DAG, task, job, log, and metadata tables. It is a workflow metadata database; the inventory showed no market-price table.

## Research decision

This refresh confirms the warehouse is live and reproduces the Phase 46 snapshot ID. The current market-price rows still end on 2026-11-05, and the inspected schema does not add source availability, revision, or bar-completion clocks. The second PostgreSQL container is Airflow metadata. This refresh therefore provides no new database evidence that resolves the temporal-validity blockers recorded in Phase 46.

No feature was computed, no target was constructed, and no model was fit. The Phase 46 `BLOCKED_TEMPORAL_VALIDITY` decision remains in force for the current feature candidates. A future reopening needs new internal records carrying source event/bar completion and first-availability or receipt times, plus revision history where applicable; adding a live database connection alone does not supply those fields.

## Reproducibility

- Exact warehouse query: [`phase47_live_database_refresh.sql`](../research/data/phase47_live_database_refresh.sql)
- Phase 46 inventory: [Phase 46 report](../EDA/Final_Report/Phase46_Database_Opportunity_Screen.md)
- Phase 46 manifest: [`phase46_snapshot_manifest.json`](../research/data/phase46_snapshot_manifest.json)
