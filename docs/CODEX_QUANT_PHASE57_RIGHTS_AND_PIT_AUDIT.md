# Phase 57 — Rights Gate and Point-in-Time Readiness Audit (2026-11-12)

## Decision

`NO_NEW_ELIGIBLE_PREDICTIVE_CANDIDATE; BLOCKED_SOURCE_RIGHTS`. The Tier 1 RV20 feature is integrated into the incremental, hash-chained snapshot pipeline, but prior research already covers the same return-derived realized-volatility family. H49's reported-volume shock remains the only registered materially distinct candidate from the current database screen. Its model path remains blocked until written source authorization is supplied. No target, fit, prediction, or score was produced in this phase.

## Scope and evidence boundary

This is a repository and runtime-gate audit, not a fresh market-data analysis. Live database facts below are carried forward from Phase 56's documented read-only Docker/PostgreSQL query: warehouse snapshot `783:783:`, 2,582 TradingView/OANDA XAUUSD daily rows through 2026-11-05, latest stored ingestion `2026-11-07T23:12:00.676808+00:00`. I did not issue a new database query, write to PostgreSQL, trigger a DAG, read protected labels, or use synthetic/external data as empirical evidence.

The current protocol artifact is `research/prospective/volume_shock_protocol_v8.json` (SHA-256 `4ad9936a4f6631b3c2e0e0d7dc2ab329354e91112d9d5796aed7ecdce854074d`). The tracked source-use directory contains only its README; the required `xauusd_ml_authorization.json` and written grant are absent. The software requires `review_status=APPROVED`, a nonempty `reviewed_by`, timezone-aware `reviewed_at`, and a reviewed evidence hash equal to the actual evidence bytes. A direct CLI invocation, `uv run quant-prospective-features observe`, returned `BLOCKED_SOURCE_RIGHTS`, `database_read=false`, `ledger_write=false`, requiring hash-verified written authorization for ML training and testing. This confirms the current command gate without accessing the database. The live observation table and warehouse watermark are not refreshed by this check.

## Tier 1 duplication and integration audit

`xauusd_snapshot_realized_volatility_20` is the square root of summed squared adjacent close log returns over 20 returns. Phase 15.3 already studied `realized_variance_20`; the Phases 9–20 and 23 research catalog includes related realized-volatility, downside, regime, HAR/Ridge, EWMA/GARCH families. It therefore differs in implementation, snapshot provenance, and engineering reproducibility, not in a demonstrated new predictive mechanism. The saved current-snapshot value is descriptive only.

The implementation in `src/quant/eda/features/database_snapshot.py` reads 21 rows in a repeatable-read, read-only PostgreSQL snapshot and records their dependencies and snapshot metadata. `incremental_ledger.py` adds append-only hash-linked history with replay/revision handling. The Airflow chain appends the feature only after warehouse publication, and Phase 52 provides a verified synchronization path from operational logs into tracked research. Current artifact hashes: implementation JSON `e96a05984bf55857880ddfb2cd512baa293b652af5f7891d0d8238b7e59ae443`; feature ledger `b6e98d6fbd5884f5d34e092fe3287c733fca6377be72861bb1ec34016597ef09`. This confirms reproducible snapshot engineering; it does not certify vendor-time availability or forecasting value. No successful scheduled execution of the new task is claimed here.

## Timestamp and prospective validity audit

The market schema and feature artifacts carry `trade_date`, `source_timestamp_th`, `provider_timestamp_raw`, and `ingested_at`. Repository source documentation describes `source_timestamp_th` as a converted timestamp/session label and `ingested_at` as project fetch time. Phase 56 reports `provider_timestamp_raw='not_supplied'` for the relevant warehouse series. None is a verified source publication time or gold bar-completion clock; the stored historical fetch time cannot be backfilled into a first-seen timeline. The current feature ledger correctly labels itself snapshot-scoped and makes no retrospective PIT claim.

The H49 v8 protocol provides prospective infrastructure: a frozen strict post-2026-11-12 origin cutoff, a read-only repeatable snapshot/fingerprint, quality checks, append-only events, later-snapshot target maturity, source-prefix invalidation, fixed EWMA baseline, and a predeclared 252-origin paired QLIKE/block-bootstrap evaluation. The source-rights guard is evaluated before database acquisition in observe/mature and before scoring in evaluate. No v8 events exist, so the protocol has no prospective observations yet.

## Hypothesis screen and iteration result

| Hypothesis | Disposition this phase | Reason |
| --- | --- | --- |
| Return-derived XAU volatility (`H44-1` / Tier 1 RV20 family) | Reject as a new candidate | Repeats previously researched mechanism; a new pipeline/snapshot does not create a distinct hypothesis. |
| Reported-volume shock (`H49-XAU-REPORTED-VOLUME-SHOCK`) | Retain, blocked | Mechanistically distinct activity proxy, but its units/availability are unverified and ML rights are not evidenced. No feature/target was computed in this phase. |
| Co-jump intensity | Blocked data | Required synchronized intraday quote/event observations and correction lineage are absent from the documented warehouse inventory. |
| VIX / cross-asset or silver leads | Do not reopen | Prior screens found unresolved source availability, integrity, or novelty problems; no newly verified internal metadata clears them. |

This iteration yields no eligible model candidate. No fallback indicator was engineered because available alternatives either duplicate screened mechanisms or lack the fields/timing needed to define a defensible experiment. Statistical tests and model training are not applicable: there are no authorized H49 events, prospective targets, or untouched interval. Historical observations already inspected in prior research are not reused as a confirmatory holdout.

## Exact requirements to resume

1. Human-reviewed written authorization or applicable institutional/provider terms covering ML training **and** testing on TradingView-labeled OANDA:XAUUSD data.
2. Preserve the unmodified evidence under `docs/source_use/`; create `docs/source_use/xauusd_ml_authorization.json` referencing its SHA-256, source/instrument, both permitted uses, and the exact v8 protocol ID/hash. The scheduler-mounted copy and evidence must match.
3. After the rights gate clears, a quality-valid XAUUSD native row with trade date strictly after 2026-11-12 and a post-protocol ingestion time; then a later native row to mature the one-step target. Existing `ingested_at` can establish project observation time prospectively, not historical vendor availability.
4. Complete 252 frozen prospective targets before the one-time QLIKE/bootstrap evaluation; no interim scoring or tuning. A model fit additionally requires at least 250 eligible development pairs under the frozen protocol.
5. For a claim about source-time PIT correctness, obtain authenticated vendor bar-end/publication timestamps or an internal first-seen/vintage log. This is a separate requirement from prospective project-ingestion timestamps.

If authorization cannot be obtained, H49 stays `BLOCKED_SOURCE_RIGHTS`; do not bypass the guard or substitute synthetic/external observations. The current internal database does not support a defensible predictive validation under the stated objective.

## Verification

- `uv run quant-prospective-features observe` — returned source-rights block with database read and ledger write both false.
- `git diff --check` — passed after the phase report and independent review were added.
- No tests were added or run in this phase. No database query/write or DAG trigger occurred.
- Independent audit record: [`research/audits/phase57_rights_pit_review.md`](../research/audits/phase57_rights_pit_review.md). Phase 58 later reconciles the research-memory and registry state.

