# Phase 24 — Multi-Asset Forward Ledger

**Decision: `BLOCKED_NEW_OBSERVATIONS_OR_CLOCKS`**  
**Research classification:** `UNVERIFIED_EXPLORATORY_REAL`; not verified PIT, independent validation, or trading evidence.

Phase 24 implements the multi-asset identity contract, fixed baseline workflow, isolated v2 ledger, maturity path, and operational CLI. The current PostgreSQL snapshot is stale relative to the frozen Phase 24 activation watermark and today's local date, so the forecast commit guard refused all real forecasts. The v2 ledger was not created; no future target rows or labels were read.

## Asset eligibility

The live status/check reads used PostgreSQL `REPEATABLE READ, READ ONLY`, snapshot `774:774:`. All five assets have latest date label **2026-11-05**. Session, source availability, timezone, and completed-bar clocks remain unverified. Daily labels are treated as native observation order only; calendar gaps are not interpreted as missing sessions.

| Asset | Rows | Observed identity | Data eligibility | h=1/5/20 readiness |
|---|---:|---|---|---|
| XAUUSD | 2,582 | TradingView / OANDA:XAUUSD / 1d | `ELIGIBLE_EXPLORATORY` | `DELAYED_ORIGIN` — no post-activation row; latest pipeline ingestion predates activation; origin label is earlier than commit date |
| XAGUSD | 2,582 | TradingView / OANDA:XAGUSD / 1d | `QUARANTINED_ANOMALY` | `QUARANTINED_ANOMALY` — unresolved 2026-01-29 outlier; preserve source row |
| `^GSPC` | 2,513 | yfinance label; provider symbol and interval not supplied | `ELIGIBLE_EXPLORATORY` | `DELAYED_ORIGIN` — same freshness/clock blockers |
| `^VIX` | 2,515 | yfinance label; provider symbol and interval not supplied | `ELIGIBLE_EXPLORATORY` | `DELAYED_ORIGIN` — same freshness/clock blockers |
| `DX-Y.NYB` | 2,514 | yfinance label; provider symbol and interval not supplied | `ELIGIBLE_EXPLORATORY` | `DELAYED_ORIGIN` — same freshness/clock blockers |

The versioned identity is `quant.daily-bar-identity.v1`. Unknown provider symbols, intervals, venue/session, calendar, timezone, and timing are explicit `UNVERIFIED`/`ASSUMED` values; no ticker equivalence or common close time is inferred. The fixed baseline is EWMA(0.94), initialized at the first finite native squared close-log return, with h=1/5/20 cumulative unannualized squared-log-return forecasts and a positive floor of `1e-12`.

## Forecast and maturity outcomes

| Asset group | Forecasts committed | Pending | Matured | Scored |
|---|---:|---:|---:|---:|
| XAUUSD | 0 | 0 | 0 | 0 |
| XAGUSD | 0 | 0 | 0 | 0 |
| `^GSPC` | 0 | 0 | 0 | 0 |
| `^VIX` | 0 | 0 | 0 | 0 |
| `DX-Y.NYB` | 0 | 0 | 0 | 0 |

The explicit `forecast --commit` attempt returned `BLOCKED_NEW_OBSERVATIONS_OR_CLOCKS`, with `forecast_count=0` and `target_query_performed=false`. The explicit `mature --commit` attempt returned `NO_ELIGIBLE_FORECASTS`, with zero forecasts/scored and `future_target_rows_read=false`. No real QLIKE or target value exists for Phase 24. XAGUSD was independently blocked by its frozen anomaly policy.

The workflow contains only fixed EWMA; there is no feature search, tuning, model comparison, automatic backfill, or forecast-value export. Forecast identity includes source, asset contract, origin, horizon, protocol, and model version/config/code hashes. V2 commits batch forecasts with initial pending events atomically, enforces immutable idempotency keys and append-only hash-chain records, and has a read-only verification path. Maturity requires exactly h later native rows under the same identity, an unchanged origin prefix, and pipeline ingestion after the forecast clock. Any future score remains `FORWARD_EXPLORATORY_UNVERIFIED`, because pipeline ingestion is not authenticated provider availability.

## Phase 21 preservation

Phase 21 was not opened by the Phase 24 workflow and remains unchanged. The independent final audit read the SQLite file through an immutable, read-only connection and verified:

- File SHA-256 unchanged: `657f679a5f9380b6643669a954674d9cc6937deb0a1e22585953b124cd509d72` (98,304 bytes).
- Chain head unchanged and valid: `289edc7321db52a1bea2c53cfc97596ab27bc807f21d07ee82e70218547cfa63`.
- Six records total: three forecasts and three lifecycle events; all three forecasts remain `PENDING` at origin 2026-11-05; SQLite integrity check `ok`.

Their stored `PROSPECTIVE` classifications and timestamps were preserved. Their Nov 5 origin and Nov 8 application commit claim do not prove on-time forecasting and were not upgraded by Phase 24.

## Implementation and verification

The current working tree implements:

- Multi-asset versioned identity and PostgreSQL read-only filtering/quality checks.
- Fixed EWMA forecast and explicit freshness/anomaly gates.
- Independent SQLite schema v2 with atomic forecast batches, idempotent keys, immutable event history, chain verification, and fail-closed read-only inspection.
- Separate maturity/scoring operation; status, check, forecast, mature, and preflight CLI commands. Writes require `--commit`; no background service is deployed.
- Isolated synthetic lifecycle tests, including deterministic replay, target-free forecast, later-row maturity, prefix-revision invalidation, QLIKE formula, legacy path isolation, and failure cases.

Verification completed:

- Focused Phase 24 suite: **35 passed**.
- Full repository suite: **492 passed, 1 skipped** in 53.262 seconds. The skip is `CleanPipelineContractTests`, whose provider-file integration fixture remains disabled; synthetic cleaning-contract tests run separately.
- `compileall`, CLI `--help`, and `git diff --check`: passed.
- Isolated fixture replay: identical core ledger hashes across repeated runs.
- Four live-operation run manifests verified; the final acceptance manifest contains seven machine-readable artifacts with verified sizes and hashes. The final report SHA-256 is recorded in `verification_summary.json`.
- Phase 21 hash, chain head, record counts, pending states, and SQLite integrity verified unchanged.

## Artifacts and modified paths

Final acceptance artifacts: [`reports/figures/2026-11-08_21-17-16_phase24_multiasset_forward/`](../../reports/figures/2026-11-08_21-17-16_phase24_multiasset_forward/). It contains the frozen protocol copy, asset identity matrix, source-quality summaries, lifecycle status, decision, verification summary, and manifest. The protocol source remains [`reports/figures/2026-11-08_20-42-44_phase24_multiasset_forward/protocol_v1.json`](../../reports/figures/2026-11-08_20-42-44_phase24_multiasset_forward/protocol_v1.json), frozen before any Phase 24 forecast attempt.

Live status/check/forecast/maturity outputs are in `reports/figures/2026-11-08_21-16-04_phase24_multiasset_forward/` and its `_01` sibling, plus `reports/figures/2026-11-08_21-16-05_phase24_multiasset_forward/` and its `_01` sibling.

Phase 24 implementation paths:

- `src/quant/eda/multi_asset_identity.py`
- `src/quant/eda/multi_asset_warehouse.py`
- `src/quant/eda/multi_asset_forward_workflow.py`
- `src/quant/eda/multi_asset_ledger.py`
- `src/quant/eda/multi_asset_forward_cli.py`
- `tests/eda/test_multi_asset_identity.py`
- `tests/eda/test_multi_asset_warehouse.py`
- `tests/eda/test_multi_asset_ledger.py`
- `tests/eda/test_multi_asset_forward_workflow.py`
- `tests/eda/test_multi_asset_forward_cli.py`
- `pyproject.toml` (`quant-phase24-forward` entry point)
- `EDA_MISSION.md` (Chief-owned shared checkpoint)

## Next action

When PostgreSQL contains a distinct same-day completed observation after the Phase 24 baseline watermark, run `status` and `check`, verify its identity and ingestion evidence, then use the opt-in forecast commit. Keep the classification `PROSPECTIVE_UNVERIFIED_CLOCK`; wait for h=1/5/20 later native observations before running maturity. Do not treat the current Nov 5 rows as new Phase 24 origins.
