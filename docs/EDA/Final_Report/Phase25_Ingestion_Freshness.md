# Phase 25 — Ingestion Freshness and Recovery

**Decision: `FIX_INGESTION_BUG_PENDING_VERIFICATION`** (2026-11-08). The cleaner defect is fixed and its output verified on existing local raw files. PostgreSQL still has not shown a post-fix new observation; live recovery therefore remains pending the next scheduled ingestion and a read-only check.

## Verified cause and repair

The cleaner previously anchored every market source to the latest XAUUSD date. XAUUSD was labeled 2026-11-05 while yfinance raw files contained rows through 2026-11-06, so three yfinance observations were excluded from cleaned data. The scheduler was healthy: the DAG was enabled on its daily 06:00 Asia/Bangkok schedule, its latest run succeeded, the last three scheduled runs succeeded, and all nine configured sources fetched. This was a cleaner alignment defect, not a scheduler outage.

`src/quant/data/pipeline/clean_pipeline.py` now maintains per-symbol source windows for market series and keeps derived gold features gold-aligned. A temporary replay using existing local raw files (no provider call or database write) produced 12,709 market rows, retaining three rows over the current 12,706-row PostgreSQL snapshot. The yfinance symbols reach Nov 6; XAU/XAG remain Nov 5. Replay details: `cleaner_replay.json`.

The database's Nov 5 XAU/XAG labels remain unexplained. Existing fetch logs show no TradingView connector failure, but do not authenticate whether daily timestamps denote bar open, close, or completion. Sunday's closed session explains only why no newer bar was expected at the Nov 8 check time; it does not explain earlier dates.

## Safe ingestion and freshness controls

`db_loader.py` now reconciles market history append-only by `(symbol, trade_date)`: matching replay rows are accepted, existing rows are not updated, and identity/value conflicts fail closed. New rows require source identity, positive/coherent OHLC, and valid ordering. No production PostgreSQL transaction was executed or tested. `raw_ingestion.py` retries only classified transient network/429/5xx/rate-limit failures with bounded backoff; permanent authorization/schema failures and unknown errors stop. `yfinance_fetch.py` and the cleaner preserve requested ticker/interval as `REQUEST_ECHO` metadata; these values are request echoes, not provider-authenticated identity.

The read-only freshness run is `reports/figures/2026-11-08_22-53-28_phase25_ingestion_freshness/`. Its PostgreSQL snapshot ID is `774:774:`. Five assets were checked; all have unknown completed-bar and session clocks, all have null expected-missing-bar counts, and none is commit eligible. XAGUSD remains quarantined. The CLI read no target labels, persisted no rows, committed no forecasts, and left Phase21 ledger bytes unchanged. Phase24 ledger remains absent. Frozen protocol hash remains `cb947a61f8d37c347e92721ddb12fd62a80301417e87943e3a5ba94004a72351`.

`ingested_at` is a fetcher wall-clock value copied into source rows; it is neither provider availability nor PostgreSQL commit time. Attempt history and commit timestamps are absent. Consequently the cleaner bug is repaired, but neither completed-bar freshness nor verified point-in-time timing is established.

## XAGUSD anomaly

XAGUSD remains quarantined under the existing policy. The observed minimum close log return is approximately -0.3050536543, matching the Phase23 documented extreme. No value was corrected, dropped, or smoothed. Source evidence is `reports/figures/2026-11-08_19-52-01_phase23_comprehensive_multiasset_eda/xagusd_extreme_event.json`.

## Verification and limits

Full suite: 521 passed, 1 skipped. `compileall`, `git diff --check`, and CLI help passed. The suite includes synthetic/in-memory ingestion guard tests; it does not prove a live PostgreSQL transaction succeeds. No live post-fix row is available yet. The next scheduled ingestion must be observed in PostgreSQL read-only before calling recovery verified.

The timestamped run directory contains the freshness snapshot, root-cause matrix, ingestion contract, isolated cleaner replay summary, ledger anchor audit, test results, run summary, and checksummed manifest.
