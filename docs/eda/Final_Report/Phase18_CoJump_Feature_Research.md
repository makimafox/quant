# Phase 18 — Intraday Co-Jump Feature Research Feasibility

**Decision: `NO_GO_DATA_SOURCE`**
**Gate outcome:** stopped before feature formula/protocol freeze, implementation, and empirical scoring
**Evidence status remains:** `UNVERIFIED_EXPLORATORY_REAL` | `NOT INDEPENDENTLY VALIDATED` | `NOT FOR TRADING`

## Decision

The project's existing warehouse does not provide a usable synchronized intraday XAUUSD/volatility stream for the proposed co-jump study. Warehouse schema contains four public tables (`market_prices`, `quant_daily_features`, `macro_indicators`, and `cot_positioning`). `market_prices.trade_date` is a `DATE`, and its primary key is `(symbol, trade_date)`, so the current table design cannot hold multiple event bars for one symbol on one date. There is no intraday/event table. Grouped lineage metadata shows XAUUSD as `tradingview`, interval `1d`; the VIX symbol `^VIX` is `yfinance`, with `source_interval=not_supplied`. No GVZ symbol appears in the warehouse's market-series metadata.

The source permission gate also fails or remains unresolved. The saved mission records a TradingView restriction on using its market data for ML training/testing and no separate written authorization in the project. Warehouse schema has no permission/license field or terms table; VIX ML-use permission is not documented. Warehouse storage alone does not grant source-use permission. No external data were fetched, and no purchase or terms acceptance occurred.

This is a data eligibility stop, not a finding that co-jump features lack predictive value. A daily proxy would not test the stated intraday mechanism. The Phase 18 hypothesis remains distinct from prior daily feature work, but this warehouse cannot support the registered study under the current source and timing evidence.

## Warehouse-only source gate

Schema and lineage were inspected through the existing `quant.data.warehouse.get_engine()` access layer. The schema check used SQLAlchemy inspection of public table/column/type/key metadata. The single lineage summary grouped the existing `market_prices` table by `symbol`, `source`, and `source_interval`, returning only group counts and minimum/maximum `trade_date`; it selected no prices, returns, or row-level observations and did not join tables.

| Warehouse series | Grouped source / interval / coverage metadata | Gate assessment |
| --- | --- | --- |
| XAUUSD | `tradingview`, `1d`, 2,582 rows; 2016-11-06 through 2026-11-05 | No intraday events; source-use permission remains unresolved/NO-GO per saved project source note. |
| `^VIX` | `yfinance`, `not_supplied`, 2,515 rows; 2016-11-07 through 2026-11-05 | No intraday timestamp key; interval and ML-use permission are not established. |
| GVZ | No market-series group in the warehouse metadata | Absent from this warehouse table; no substitution is allowed. |

The schema includes lineage/timing-related columns such as `source`, `source_interval`, `source_timestamp_th`, `provider_timestamp_raw`, and `ingested_at`. Their presence does not establish event timestamps, time zone, bar completion/known-at semantics, revision policy, or a synchronized cutoff. The metadata contains no source version ID/hash, license/permission record, or access-history ledger. `trade_date` granularity and key are incompatible with synchronized intraday observations. Coverage of usable intraday feature windows and forward h=1/5/20 labels is therefore absent, not merely unverified.

The precise schema and grouped-lineage outputs are saved in [`warehouse_schema_metadata.json`](../../reports/figures/2026-11-07_11-41-59_phase18_intraday_cojump/warehouse_schema_metadata.json) and [`warehouse_lineage_summary.json`](../../reports/figures/2026-11-07_11-41-59_phase18_intraday_cojump/warehouse_lineage_summary.json). The full gate rationale and document/manifest references are in [`source_gate.json`](../../reports/figures/2026-11-07_11-41-59_phase18_intraday_cojump/source_gate.json) and [`candidate_source_metadata.json`](../../reports/figures/2026-11-07_11-41-59_phase18_intraday_cojump/candidate_source_metadata.json).

## Prior research and hypothesis distinction

Phases 9–12 explored daily close/OHLC-derived candidate families without stable feature selection. Phase 14.1 tested XAUUSD/VIX interactions under assumed daily alignment and passed none of its 54 development gates. Phase 15.3 compared seven daily variance forecasts under a common assumed cutoff and retained `RESEARCH_NEGATIVE_RESULT`; Phase 16 synthesized the earlier findings. These results are not evidence for or against intraday co-jumps.

The local literature note in `EDA_MISSION.md` cites Liao (2026) on price-volatility co-jumps and Bu et al. (2023) on jump signs/activity. Those references motivate the hypothesis only; they do not contribute empirical observations or establish a permitted, synchronized warehouse series. No feature formulas, thresholds, target/fold design, multiplicity family, or uncertainty method were frozen because the source gate failed first.

## Scope and limitations

- After the binding warehouse-only clarification, the gate uses only existing warehouse schema and grouped lineage metadata through the project access layer, plus saved project documentation for prior history and source restrictions. No local or external dataset was used as empirical input; no local data source was queried, joined, or imported.
- An earlier pre-clarification draft in this task had included local source-file checksums. Those were superseded and excluded from the final Phase 18 inventory; they are not evidence for this decision. No local source rows or values were parsed or used as empirical X, Y, features, or targets.
- The warehouse access returned only table metadata and grouped symbol/source/interval/count/date-bound summaries. No prices, returns, features, labels, or raw observation rows were selected.
- No new data were acquired, no credentials were exposed, and no external terms were accepted.
- No protocol was frozen, code implemented, feature/target computed, model fitted, candidate scored, holdout accessed, or test run performed.
- No independent validation, point-in-time verification, profitability, or trading claim is made. Prior negative findings remain unchanged.

## Next gate

Reopen this hypothesis only after the existing warehouse contains an eligible immutable/versioned XAUUSD and volatility dataset at synchronized intraday grain, with documented academic ML-use permission, timezone/session and event-time semantics, bar completion/availability and revision policy, adequate contiguous coverage, and a prior-access ledger. Then review a separate goal and freeze the full protocol before any feature/target relationship is examined. Do not substitute local CSVs, public APIs, daily bars, GVZ, or another outside source.

## Verification

The timestamped directory `reports/figures/2026-11-07_11-41-59_phase18_intraday_cojump/` contains warehouse schema metadata, grouped lineage summary, source-gate decision, candidate metadata, inspected-document checksums, and the run manifest. The manifest records the report and metadata artifact hashes and verifies the referenced Phase 13, 14.1, and 15.3 manifest entries. The only warehouse data query was the documented aggregate lineage summary; no raw data were returned. `git diff --check` is recorded after final closeout.
