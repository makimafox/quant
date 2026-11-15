# Phase 22 — Multi-Asset EDA and Forward Readiness

**Decision: `STOP_NO_NEW_EVIDENCE`.** This phase completed PostgreSQL-only inventory and descriptive EDA, but no candidate met the threshold for a frozen Phase 22.1 protocol. No new features were selected, no model was fitted, and no real multi-asset forecast was committed. Owner-provided academic authorization is recorded as the project basis; it is not independent vendor documentation.

## Data inspected

All empirical data came from PostgreSQL. Warehouse and EDA queries used `REPEATABLE READ, READ ONLY` transactions and persisted aggregate summaries only. The live inventory in [`warehouse_inventory.json`](../../reports/figures/2026-11-08_19-31-48_phase22_multi_asset/warehouse_inventory.json) contains four public base tables and one derived view:

| Relation / series | Rows | Coverage / missingness |
|---|---:|---|
| `market_prices` — XAUUSD | 2,582 | 2016-11-06–2026-11-05; TradingView / OANDA labels; 1d |
| `market_prices` — XAGUSD | 2,582 | 2016-11-06–2026-11-05; TradingView / OANDA labels; 1d |
| `market_prices` — `^GSPC` | 2,513 | 2016-11-07–2026-11-05; yfinance label; interval absent |
| `market_prices` — `^VIX` | 2,515 | 2016-11-07–2026-11-05; yfinance label; interval absent |
| `market_prices` — `DX-Y.NYB` | 2,514 | 2016-11-07–2026-11-05; yfinance label; interval absent |
| `macro_indicators` — CPIAUCSL | 118 | 2016-12-01–2026-09-01; 1 SQL NULL |
| `macro_indicators` — DFF | 3,653 | 2016-11-05–2026-11-05; 0 SQL NULL |
| `macro_indicators` — DFII10 | 2,609 | 2016-11-07–2026-11-05; 110 SQL NULL |
| `cot_positioning` — GOLD | 522 | 2016-11-08–2026-11-03; weekly report-date labels; 0 NULL in audited open-interest/net-position fields |
| `quant_daily_features` | 2,068 | 2016-11-07–2026-11-05; all 45 columns have 0 SQL NULL; derived from source series |
| `view_gold_eda_daily` | 2,068 | same dates; view over `quant_daily_features`, not an independent source |

All five market series had zero SQL NULL OHLC values, zero flagged-invalid/nonpositive/incoherent OHLC, and no duplicate trade dates. These checks do not authenticate instrument identity, units, source rights, venue calendars, or availability. The older schema note reports 6,381 macro / 2,581 derived feature rows and earlier COT freshness; live counts differ, so the inventory is the current snapshot. `ingested_at` is text and its lexical maximum is not treated as freshness proof.

## Descriptive results and calendar contract

Figures in this run are explicitly descriptive. Close-log-change lag-1 autocorrelation of squared changes was XAUUSD 0.208, XAGUSD 0.099, DXY 0.224, S&P 500 0.452; for VIX level changes it was 0.174. Same-date pairwise descriptive correlations included XAUUSD/XAGUSD 0.783 (`n=2,581`) and S&P/VIX −0.728 (`n=2,512`). Date equality does not align close times, so these are not predictive findings. VIX is treated as a volatility-index level, not as a gold-volatility measure.

XAGUSD has an extreme close-log-change minimum of −0.305 (about −30.5%) and excess kurtosis 26.61. The OHLC integrity checks pass, but this tail observation merits source-quality investigation before any later modeling; no row/date was exported in the aggregate artifact. Calendar gaps are date differences only, not verified missing sessions. Market interval metadata is absent for yfinance-labeled series; macro observation dates lack publication/vintage clocks; COT report dates are not release dates.

The alignment contract defaults cross-source joins to `DESCRIPTIVE_ONLY`. Existing 1–3 prior-observation market lag helpers (maximum age 4 calendar days) remain `ASSUMED_AVAILABILITY`; macro/COT predictive joins are excluded absent release/vintage data. Verified PIT joins require explicit timezone-aware availability, completed-bar/session and source-evidence fields not present in this warehouse.

## Hypothesis and Phase 21 ledger gates

The deduplicated review found prior coverage of return/momentum, rolling/downside volatility, drawdown, tail/regime measures, OHLC body/range estimators, VIX/macro/COT cross-source signals, HAR-style summaries, Ridge/ElasticNet, EWMA/GARCH and downside gap/range interactions across Phases 9–20. Phase 20 found no new XAUUSD hypothesis; Phase 21 added forecast logging only. Silver own-variance and S&P 500 own-variance are plausible distinct asset targets, but there is no asset-specific target feasibility/effective-sample analysis, and timing/session/source identity remain unresolved. No Phase 22.1 protocol was frozen.

The separate Phase 21 SQLite ledger remains unchanged and passes SQLite integrity check: 3 XAUUSD forecasts, 3 pending events, 0 matured/scored. Its generic append-only database can store instrument/frequency, but the Phase 21 reader/model/orchestration are XAUUSD-specific. Its idempotency identity omits frequency and explicit information cutoff/units/model version; timestamps are application precommit claims, not trusted commit time. A versioned multi-asset identity contract and tests are needed before extension. No new forecast was committed, and no future target rows were queried.

## Engineering and verification

Offline training/tuning primitives and chronological purged walk-forward helpers are implemented for bounded research use. Model inference is an artifact scaffold, not a deployed endpoint. The feature registry is not a persistent model registry. Prospective bar collection is scaffolded with sealed batches and an append-only bar ledger, but no authenticated configured source or deployed source-to-model service is evidenced.

The full repository suite passed: **451 tests, 1 skipped**. The skip is existing provider-snapshot integration coverage. `py_compile` for alignment and forward modules and `git diff --check` passed. Figures were visually inspected. No Phase 22 model training/search was run; no real forecast was committed/matured/scored. Historical PIT and independent validation remain unverified.

## Next actions

1. Investigate the XAGUSD extreme return using an approved aggregate-only source-quality diagnostic, retaining no raw observation in the report.
2. Establish asset identity, session calendars, bar-completion/availability/revision evidence and macro/COT release/vintage clocks.
3. Freeze and test a versioned multi-asset ledger identity contract; only then decide whether silver or equity variance merits a separate bounded protocol.

Artifacts: [`reports/figures/2026-11-08_19-31-48_phase22_multi_asset/`](../../reports/figures/2026-11-08_19-31-48_phase22_multi_asset/); shared checkpoint: [`EDA_MISSION.md`](../../EDA_MISSION.md).
