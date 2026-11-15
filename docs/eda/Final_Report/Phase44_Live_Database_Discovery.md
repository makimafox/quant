# Phase 44 — Live Database Discovery

**Decision:** `BLOCKED_VALIDATION` for a new predictive feature/model.  
**Source:** actual rows and metadata from the live Docker PostgreSQL warehouse, read-only. No synthetic or external observations were used.

## Findings

The live `quant_warehouse` contains five daily market series spanning 2016-11-06/07 through 2026-11-05: XAUUSD and XAGUSD (2,582 rows each), S&P 500 (2,513), VIX (2,515), and DXY (2,514). The inspected rows have no null closes or invalid OHLC flags. Source labels are TradingView/OANDA for gold and silver, and yfinance for the three index series; the latter have no supplied interval or exchange, and their raw provider timestamp field is the literal `not_supplied`. Each symbol was ingested in a single 2026-11-07 batch, which is not an observation availability clock.

The 2,068-row wide daily feature table explicitly marks every row as observation-date-aligned and not point-in-time safe. It has 93 unresolved outlier reviews and carries several cross-asset values from earlier observations. Age metadata reports 77–94 carried days for some market/yield series and 2,003 carried CPI observations. Neither the date labels nor this alignment proves availability at a gold forecast cutoff.

The database does not contain the intraday quote/event rows required by the proposed co-jump feature. Daily OHLC cannot substitute for quote-event data. No target rows were built and no model was fitted or scored.

## Recommendation

Keep the co-jump model stopped pending the required internal intraday records and source-clock lineage. A lagged, single-series XAUUSD volatility-clustering study is the only reasonable database-supported exploratory alternative, but all previously exposed dates must remain development data and its result cannot establish PIT validity or independent out-of-sample performance. Define and freeze a separate protocol before constructing targets. Defer cross-asset features until their availability times are evidenced.

Detailed connection, snapshot, query, and provenance notes: [Phase 44 protocol and results](../../docs/CODEX_QUANT_PHASE44_LIVE_DATABASE_DISCOVERY.md).
