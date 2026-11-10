# Phase 26 — Post-Fix Ingestion Verification

## Executive decision

**Decision: `FIX_INGESTION_BUG_PENDING_VERIFICATION`.** Per-symbol cleaner logic is present and the Phase25 replay is confirmed. No post-fix scheduled execution or new post-fix warehouse observation is evidenced. The latest successful scheduled batch predates the change; its raw rows, cleaned rows, and warehouse rows remain the pre-fix state. This is pending, not an observed regression.

Audit window: 2026-11-08 16:02–16:21 UTC (23:02–23:21 Asia/Bangkok); a final read-only market snapshot at 16:21Z still returned snapshot `774:774:`, 12,706 rows and Nov 5 max dates. PostgreSQL was queried read-only. No provider requests, writes, DAG triggers, feature searches, empirical model fits, live forecasts, maturity, or target scoring were performed. Synthetic/mock workflow paths ran only as part of tests.

## Previous phase context and baseline

Phase25 established that `src/quant/data/pipeline/clean_pipeline.py` had anchored every market feed to XAUUSD’s maximum date, excluding three already-present yfinance Nov 6 rows. The repaired policy `observation_date_eda_v8_source_windows_request_echoes` gives each market source its own rolling ten-year window while keeping derived daily features XAU-aligned. Phase25’s local replay is documented at `reports/figures/2026-11-08_22-53-28_phase25_ingestion_freshness/cleaner_replay.json`; it was not a PostgreSQL load.

Current market snapshot used PostgreSQL `REPEATABLE READ, READ ONLY`, snapshot ID `774:774:`, source query SHA-256 `90e7357b55e3ee5c760c1fffc701fa2b772ffa9afa7864ba50bc07e4594015e4`. Five market feeds total 12,706 rows. Current per-feed counts/date ranges are in `warehouse_snapshot.json`. Other relation aggregates were re-queried read-only under repeatable-read/read-only transaction: `macro_indicators` 6,380 rows, `cot_positioning` 522, `quant_daily_features` 2,068. Macro null values: CPIAUCSL 1, DFF 0, DFII10 110. Current market OHLC, adjusted close, volume, source and ingestion fields have zero NULLs by feed; COT open interest/net position/report date have zero NULLs; all 45 quant feature columns have zero NULLs. These are aggregate-only missingness counts; no feature values or future target labels were read.

## Post-fix propagation and scheduler evidence

Airflow’s latest scheduled run is `scheduled__2026-11-07T23:00:00+00:00`, success from 23:11:59Z to 23:12:31Z (Nov 8, 06:11:59–06:12:31 Bangkok). Logs show all nine raw sources fetched, cleaner output `market_prices: 12,706`, and warehouse publication completed. Local raw CSV mtimes are ~06:12 Bangkok on Nov 8. The current Phase25-modified source files have later mtimes (cleaner 22:38 Bangkok; loader 22:23; yfinance fetcher 22:30), so that successful scheduled run predates the current fix. No later scheduled run or raw file modification exists. The latest scheduled task logs are `logs/dag_id=quant_data_pipeline/run_id=scheduled__2026-11-07T23:00:00+00:00/task_id=ingest_raw/attempt=1.log`, `.../task_id=clean_data/attempt=1.log`, and `.../task_id=load_warehouse/attempt=1.log`; they prove the pre-fix batch fetched, cleaned, and published.

DAG `quant_data_pipeline` is unpaused, scheduled daily at 06:00 Asia/Bangkok, `catchup=False`, max one active run. Airflow reports next run at `2026-11-08T23:00:00Z` (Nov 9 06:00 Bangkok), still future at audit time. **State:** schedule has not yet run post-fix; do not infer an ingestion failure. Sunday US feeds had no expected native session at the check; metal provider session timing remains unauthenticated, so native-session expectation for XAU/XAG is `UNKNOWN`. Accordingly, `INGESTION_FAILURE` and `DATA_UNAVAILABLE` are not claimed: the scheduled run is still future, and no feed-specific source error is available.

## Raw → clean → warehouse reconciliation

`per_symbol_reconciliation.csv` gives raw/clean/warehouse row counts, date windows, file hashes/mtime, expected missing dates, duplicate counts, and OHLC comparison results.

| Feed | Raw rows; latest | Clean rows; latest | PostgreSQL rows; latest | Reconciliation |
|---|---:|---:|---:|---|
| XAUUSD | 5,000; Nov 5 | 2,582; Nov 5 | 2,582; Nov 5 | Date sets and OHLC agree across all shared rows. No new post-fix observation. |
| XAGUSD | 5,000; Nov 5 | 2,582; Nov 5 | 2,582; Nov 5 | Date sets and OHLC agree; quarantine remains. No new post-fix observation. |
| ^GSPC | 24,831; Nov 6 | 2,513; Nov 5 | 2,513; Nov 5 | Nov 6 raw date absent from clean and warehouse. |
| ^VIX | 9,283; Nov 6 | 2,515; Nov 5 | 2,515; Nov 5 | Nov 6 raw date absent from clean and warehouse. |
| DX-Y.NYB | 14,181; Nov 6 | 2,514; Nov 5 | 2,514; Nov 5 | Nov 6 raw date absent from clean and warehouse. |

There are zero duplicate raw or cleaned date keys and zero OHLC mismatches on common raw/clean/warehouse dates. Each clean date is present in PostgreSQL, with no extra warehouse dates. Three raw Nov 6 rows are historic files whose mtimes match the pre-fix run; they prove the earlier cleaner’s omission, **not** post-fix acquisition. All five warehouse series still end Nov 5.

## Per-feed clock and freshness evidence

| Feed | Current freshness decision | Verified | Missing / blocker |
|---|---|---|---|
| XAUUSD | `POST_FIX_NOT_PROPAGATED`; `SCHEDULE_NOT_RUN`; native-session expectation `UNKNOWN` | DB date label Nov 5; observed source label TradingView `OANDA:XAUUSD`, daily label | completion, provider availability, timezone/session calendar, warehouse commit time, vintage |
| XAGUSD | same, plus `QUARANTINED` | DB date label Nov 5; anomaly preserved | same clocks; Jan 29 2026 ~−30.5% log-change remains unresolved |
| ^GSPC | `POST_FIX_NOT_PROPAGATED`; `SCHEDULE_NOT_RUN`; `NO_NEW_NATIVE_BAR_EXPECTED` Sunday | raw date label Nov 6, DB Nov 5 | provider identity/interval, completion, availability, timezone/calendar, commit clock |
| ^VIX | same | raw date label Nov 6, DB Nov 5 | same |
| DX-Y.NYB | same | raw date label Nov 6, DB Nov 5 | same |

Provider request echoes are not authenticated provider identity. `ingested_at` and CSV mtime show prior pipeline activity, not provider availability, final bar completion, or PostgreSQL transaction commit. No per-row cleaned time, database commit time, provider publication time, session calendar, revision-vintage history, or access history is available. None is forecast-commit eligible. Full matrix and reason codes: `source_clock_evidence.json`, `freshness_decisions.json`. The Phase25 freshness CLI snapshot at `reports/figures/2026-11-08_23-02-12_phase25_ingestion_freshness/` independently reports unknown clocks and no commit eligibility.

## Exact blockers and outstanding fields by feed

For every feed, `freshness_decisions.json` records: last native date label, raw fetcher `ingested_at` (pipeline timestamp only), weak raw-file mtime, null trusted raw-acquisition time, null clean execution time (only a weak cleaned-file mtime is available), null warehouse transaction commit time, latest warehouse `ingested_at` (not commit time), the shared last successful scheduled run, and null expected native session because source calendars are unauthenticated. No separate per-row cleaner timestamp, batch ID, or source-availability time exists.

## Reproducibility

The market rows came from `quant.eda.multi_asset_warehouse.read_multi_asset_snapshot()` using a verified repeatable-read/read-only PostgreSQL transaction. Grouped relation counts were queried separately read-only; both snapshots reported ID `774:774:`. `per_symbol_reconciliation.csv` records raw file SHA-256/mtime, row/date sets, exact missing dates, and OHLC mismatch counts; the raw/clean/warehouse date comparison uses each source’s own latest date minus ten years, inclusive. Airflow evidence uses the exact commands preserved in `ingestion_trace.json`; no trigger command was run. Phase21 integrity checks used SQLite URI `mode=ro` and `PRAGMA query_only=ON`. `manifest.json` covers every bundle artifact except itself and verifies exact byte size and SHA-256.

## Calendar and expected-session classification

At the audit time it was Sunday in Asia/Bangkok. The configured next Airflow run was still hours in the future. Thus the scheduler state is `SCHEDULE_NOT_RUN` for the post-fix batch, not `INGESTION_FAILURE`. No new US native equity/VIX/index bar was expected on Sunday (`NO_NEW_NATIVE_BAR_EXPECTED`); the source calendars and intervals remain unverified, so no missed-bar count is asserted. XAU/XAG next-session expectation is `UNKNOWN`. No `DATA_UNAVAILABLE` evidence was observed.

## XAGUSD quarantine and outlier notes

The read-only warehouse aggregate’s minimum close log return is −0.3050536543, consistent with Phase23’s unresolved event record `reports/figures/2026-11-08_19-52-01_phase23_comprehensive_multiasset_eda/xagusd_extreme_event.json`. No raw row was corrected, removed, or smoothed. A fresh date alone cannot clear quarantine.

## Code changes and safety checks

Phase26 adds adversarial coverage for both US daylight-saving transitions to `tests/eda/test_multi_asset_forward_workflow.py`; the existing freshness gates remain unchanged. No production source/CLI edits were needed: the existing read-only `freshness` operation and snapshot reader provide the safe check; a future scheduled batch is the missing evidence. The Phase25 cleaner/loader/fetcher changes remain uncommitted in the current worktree. The warehouse loader’s new append-only reconciliation code has not been integration-tested against a live PostgreSQL write; this audit did not exercise it.

Phase21 ledger was opened only through SQLite `mode=ro` with `PRAGMA query_only=ON`. Before/after SHA-256 is `657f679a5f9380b6643669a954674d9cc6937deb0a1e22585953b124cd509d72`; SQLite integrity is `ok`; hash chain is valid, six records, head `289edc7321db52a1bea2c53cfc97596ab27bc807f21d07ee82e70218547cfa63`; three h=1/5/20 forecasts at Nov 5 remain `PENDING`, with no matured/scored records. Phase24 v2 ledger path `reports/figures/2026-11-08_20-42-44_phase24_multiasset_forward/forecast_ledger_v2.sqlite` is absent; no other v2 ledger was found. Frozen Phase24 protocol SHA-256 remains `cb947a61f8d37c347e92721ddb12fd62a80301417e87943e3a5ba94004a72351`.

## Verification and limitations

Focused suites: 61 passed (12 Phase25 ingestion, 9 loader history guard, 40 multi-asset tests). Full suite: 521 passed, 1 skipped; skip is `CleanPipelineContractTests`, intentionally disabled pending evidence of source-use rights for raw-provider integration. Synthetic cleaner contracts ran. The calendar guard test also covers both US DST transitions (2026-03-08 and 2026-11-01) and leaves expected missing bars unknown. `compileall`, supported CLI help, `git diff --check`, read-only Airflow run listing, and artifact hash/size validation passed. These tests establish software contracts only, not operational recovery or authentic source clocks.

No chart is included: the five-row reconciliation table and exact missing-date arrays communicate the one-day cutoff more precisely than an axis plot. Artifacts are timestamped under `reports/figures/2026-11-08_23-08-34_phase26_post_fix_ingestion_verification/`.

## Operator runbook and next gate

After the scheduled Nov 9 06:00 Asia/Bangkok run completes, first inspect the Airflow run list without triggering anything:

```sh
docker compose exec -T airflow-scheduler airflow dags list-runs quant_data_pipeline --no-backfill -o json
```

Only if a new scheduled run is `success`, run the supported read-only PostgreSQL freshness check:

```sh
PYTHONPATH=src ./.venv/bin/python -m quant.eda.multi_asset_forward_cli freshness --output-root reports/figures
```

Then reconcile its snapshot to that run’s immutable raw files and cleaned outputs. Require a post-fix execution link and a genuinely new observation before changing the decision to either `POST_FIX_VERIFIED_CLOCKS_PENDING` or `POST_FIX_VERIFIED_CLOCKS_VERIFIED`. If no feed produces a new native bar, retain `SCHEDULE_NOT_RUN`/`NO_NEW_NATIVE_BAR_EXPECTED`/`UNKNOWN` as applicable. Do not commit a forecast to test the gate.
