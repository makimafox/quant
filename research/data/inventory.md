# Internal Database Inventory — 2026-11-12

Source: live Docker PostgreSQL warehouse (`quant_warehouse`), queried as role `quant` in a `REPEATABLE READ`, read-only transaction. Snapshot `783:783:`. No external or synthetic observations were used.

| Table | Grain | Coverage | Current use and constraints |
| --- | --- | --- | --- |
| `market_prices` | Daily row per symbol/date | 2,582 XAUUSD and XAGUSD rows each; 2,513 `^GSPC`; 2,515 `^VIX`; 2,514 `DX-Y.NYB`; through 2026-11-05 | OHLC close and quality fields; XAU/XAG source label TradingView/OANDA/1d. Index source labels yfinance, but source interval/exchange and raw provider event timestamps are `not_supplied`. Ingest time is one batch timestamp per symbol, not historical availability. |
| `quant_daily_features` | Gold-session date | 2,068 rows, 2016-11-07–2026-11-05 | Every row is `exploratory_observation_date_aligned_not_pit` and `session_label_only_not_bar_end`; 93 unresolved outlier reviews. Cross-asset and macro ages are carried but do not establish publication availability at a prediction cutoff. |

The warehouse does not contain intraday quote events or MBP-1 records needed for the co-jump hypothesis. Coverage and quality aggregates are documented in [Phase 44](../../docs/CODEX_QUANT_PHASE44_LIVE_DATABASE_DISCOVERY.md). No rows were written to this inventory; source tables were not modified.

## Phase 46 expanded opportunity inventory

The following additional read-only inspection used the same recorded transaction snapshot `783:783:` on 2026-11-12. Exact aggregate/schema SQL is [`phase46_queries.sql`](phase46_queries.sql); the query hash and table coverage are in [`phase46_snapshot_manifest.json`](phase46_snapshot_manifest.json).

| Table / field set | Current finding | Research consequence |
| --- | --- | --- |
| XAUUSD `volume` | 2,582 rows marked `observed`; 2,570 distinct values, range 4–2,759,675. | A reported-activity shock is an untested candidate lead, but volume meaning is explicitly unverified and bar-availability time is missing. |
| XAGUSD `volume` | 2,582 rows marked `observed`; 2,521 distinct values, range 3–907,179. | Same semantic limit; XAG additionally has an unresolved extreme return. |
| XAUUSD/XAGUSD timestamps | 2,582 same-date pairs; derived and raw timestamp strings match on every pair. | Timestamp alignment does not prove bar completion or first availability. |
| Macro | CPIAUCSL 118 rows/1 null; DFF 3,653/0; DFII10 2,609/110; only observation/source/ingest date fields. | Release/vintage availability is not reconstructible from current tables. |
| GOLD COT | 522 weekly report-date rows, through 2026-11-03; open interest and trader positions present; no release/availability timestamp. | Crowding/positioning transforms are not eligible at a forecast origin without release and vintage clocks. |
