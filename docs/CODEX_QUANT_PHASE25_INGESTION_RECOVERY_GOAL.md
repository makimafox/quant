# Codex Master Goal — Phase 25: Data Ingestion Recovery & Freshness Monitoring

## Mission

Use `$chief-of-staff` to orchestrate a long-horizon, evidence-driven engineering investigation and implementation. Find out why the PostgreSQL market warehouse has no observations later than **2026-11-05** as of the Phase 24 report, restore or establish a reliable ingestion path **only when the existing repository configuration and data-provider access support it**, and make data freshness, failure handling, and forward-ledger readiness observable.

**Do not assume a broken connector:** a weekend, market calendar, source lag, paused scheduled job, missing credentials, provider changes, and mismatched timestamp semantics can all explain stale observations. Diagnose before changing code. The current date is 2026-11-08 (Asia/Bangkok); compare source-specific trading sessions and actual observation dates, not elapsed calendar days alone.

Academic/experimental research only. PostgreSQL is the single empirical market-data warehouse. External provider calls, when actually configured and authorized, may serve **ingestion into PostgreSQL**, but must not become an alternative empirical feed for the model or bypass repository controls. The project owner has confirmed permission to use the existing warehouse for academic ML; record this as owner-provided, not independently vendor-verified.

## Grounded starting state

- Phase 23: `STOP_NO_NEW_EVIDENCE`; PostgreSQL market inventory: XAUUSD 2,582, XAGUSD 2,582, ^GSPC 2,513, ^VIX 2,515, DX-Y.NYB 2,514 rows, with final date **2026-11-05** in the reported snapshot.
- Phase 24: `BLOCKED_NEW_OBSERVATIONS_OR_CLOCKS`. Implemented a multi-asset identity contract, fixed EWMA(0.94) forecast workflow, append-only SQLite v2 forecast ledger, maturity evaluator, and CLI. Committed **0 new forecasts**, scored **0**; XAGUSD quarantined due to unresolved **2026-01-29** extreme move.
- Phase 21: existing separate ledger contains **3 pending XAUUSD forecasts**; its file hash and chain head must remain unchanged.
- Phase 24 verification: **492 tests passed, 1 skipped**, 35 focused tests passed. Treat as historical reports; verify anew.
- Previous research: no new feature search or model tuning justified; keep `STOP_NO_NEW_EVIDENCE` for old empirical feature search.

Inspect the repository first, especially `EDA_MISSION.md`, `EDA/Final_Report/Phase24_Multi_Asset_Forward_Ledger.md`, `EDA/Final_Report/Phase23_Comprehensive_MultiAsset_EDA.md`, `src/quant/eda/`, `src/quant/data/`, connector/scheduler configuration, PostgreSQL access utilities, tests, and the existing forecast CLI. Do not assume filenames beyond known paths.

## Non-negotiable rules

1. **No invented availability.** Never claim that a bar is completed, freshly ingested, session-aligned, or on time solely because a date label exists. Separate observed `ingested_at`, provider timestamp, source bar time, and verified availability, using `UNKNOWN` where absent.
2. **Do not force live ingestion.** Audit configuration and credentials without printing secrets. Network calls, provider access, scheduler activation, or database writes must respect the environment's authorized permissions. If unsafe, unsupported, or inaccessible, deliver a dry-run implementation and a precise external-dependency blocker.
3. **Preserve source history.** Snapshot and check invariants before any approved write. Use idempotent, transactional insert/upsert keyed by explicit instrument/provider/interval/bar identity; never silently rewrite previously committed bars. Changes to an existing value require a separate auditable correction policy and should not be enabled by default.
4. **Preserve forecast history.** Do not edit, migrate in place, delete, backdate, reclassify, or score Phase 21/24 forecast records. Record independent pre/post ledger file hash, hash-chain head, counts, and statuses. Use isolated test ledgers.
5. **No backfilled prospective claims.** Newly imported historical bars are not evidence that past forecasts were on time. Ingestion may backfill for data maintenance, but prospective forecast commitment must separately satisfy frozen Phase 24 freshness and clock gates. Never turn `DELAYED_ORIGIN` into `ON_TIME_PROSPECTIVE` through configuration changes alone.
6. **No research drift.** No new feature evolution, training, hyperparameter search, model selection, trading system, or protected-label access. Keep fixed EWMA(0.94) where a baseline is required; do not fit models.
7. **PostgreSQL remains read-only for diagnostic work** until an explicitly approved, narrowly scoped ingestion operation is warranted. Never write into the database merely to satisfy an acceptance test.
8. All empirical results must originate from PostgreSQL. Synthetic fixtures are for tests only, and must be clearly labeled as such.
9. Use `EDA_MISSION.md` as the **only shared Markdown memory/coordination file**; `$chief-of-staff` is its sole writer. Keep durable reports, code, JSON/CSV/manifests/plots in their normal output locations, not as additional agent-memory Markdown files.
10. Every conclusion must distinguish `VERIFIED`, `INFERRED`, `ASSUMED`, and `UNKNOWN`. Avoid turning incomplete provider documentation into source certification.

## Delegation plan

Chief of Staff assigns independent subagents with separate file ownership and gathers their findings; agents must not modify the shared checkpoint.

| Agent | Responsibility | Expected evidence |
|---|---|---|
| A — Ingestion Discovery | Trace jobs, connectors, entry points, scheduler, CI/cron, retry code, credentials usage, last successful attempt | Actual call graph, file refs, configuration status, no secrets |
| B — Warehouse/Calendar | Read-only live inventory, instrument/interval identity, most recent rows, gaps, trading-day/session expectations | Per-series freshness and gap matrix; date-vs-time caveats |
| C — Provider/Clock | Trace timestamp conversion and bar-completion semantics, especially TradingView/OANDA and yfinance paths | UTC normalization checks, documented vs unknown clocks |
| D — Reliability Engineer | Implement minimal safe ingestion recovery and monitoring based on confirmed findings | Idempotency, transactional safety, retries/backoff, no destructive write |
| E — Forward-Ledger Auditor | Verify Phase 21/24 integrity and lifecycle boundaries | Anchored hash-chain proof, no writes to forecast ledgers |
| F — Test/Integration Auditor | Adversarial tests, command help, deterministic reports, review, full-suite safety review | Tests, manifest checks, diff, reproducibility |

Do independent reconnaissance concurrently; integration follows dependency ordering. In case of conflicting conclusions, the Chief requests concrete code/data evidence rather than choosing an unsupported explanation.

## Stage 0 — Freeze & inspect

- Read `EDA_MISSION.md` and Phase 21–24 reports and record the relevant commit, clean/dirty worktree state, current run configuration, and expected source freshness rules.
- Capture pre-change warehouse row counts, latest dates, uniqueness indicators, and provenance metadata in **aggregate form**. Capture ledger anchors without writing or exporting raw rows.
- Locate exact code paths for PostgreSQL read/write and currently configured ingestion jobs, scheduler entry points, providers, environment flags, migrations and existing CLI.
- Classify every proposed operation as read-only, local artifact write, test fixture mutation, or live database/provider side effect.

**Gate 0:** Do not begin a live database write or provider request unless authority, idempotency and rollback/recovery plan are established.

## Stage 1 — Explain staleness, not just measure it

For every market symbol, report:

- Provider label, instrument identity, interval and actual warehouse min/max observation dates;
- last ingestion attempt and last successful commit **if instrumented**; otherwise explicitly `UNKNOWN`;
- number and dates of expected *completed native market sessions* versus observed sessions, where session calendars are documented; otherwise provide only a cautious heuristic;
- gaps/duplicates and any overlap or timestamp conversion anomalies;
- candidate root causes: stopped scheduler, connector errors, rate limits, parsing, missing secrets, provider lag, weekend/holiday, timezone or cutoff assumptions;
- evidence that would confirm or refute each cause.

Do not equate the Nov 5 data date with a Nov 5 ingestion time. Note that Nov 8, 2026 is a Sunday, and markets have different calendars. Check the local time when running before declaring a stale feed.

Deliver a root-cause matrix with `CONFIRMED`, `LIKELY`, `UNKNOWN`, `NOT_APPLICABLE` and specific supporting evidence. If no causal answer is available, do not fabricate one.

## Stage 2 — Minimal ingestion recovery

Only after diagnosing actual failures, fix the smallest relevant components using existing abstractions. Prefer:

- Explicit per-instrument source identity, stable keys and safe timestamp normalization;
- Rejecting partial/incomplete bars and nonmonotonic or duplicate keys;
- Transactional, idempotent batch writes with collision reporting;
- Bounded retry/backoff with distinct transient/permanent failure classifications;
- Explicit dry-run and inspect/status subcommands;
- Visible state for `LAST_ATTEMPT`, `LAST_SUCCESS`, `NO_NEW_COMPLETED_BAR`, `UPSTREAM_ERROR`, `CONFIG_MISSING`, `BLOCKED_UNVERIFIED_CLOCK`, and `STALE` when defensible;
- No silent replacement of anomalous XAGUSD observation; keep quarantine.

If ingestion is not deployed or credentials/providers are unavailable, implement instrumentation and a safe connector contract using fixtures. End with `BLOCKED_CONNECTOR_OR_SCHEDULER`, not a fictional successful recovery. Do not introduce a new external source simply to produce fresh bars.

## Stage 3 — Freshness monitor & CLI

Build or extend the established CLI without duplicating entry points. Discover the current command namespace first.

The monitoring interface should return machine-readable status and a human-readable summary for each instrument with:

- `asset_id`, `provider`, `interval`, `latest_bar_label`, `latest_verified_complete_time` if known;
- `last_checked_at_utc`, `last_ingested_at_utc` if recorded, and an explicit `clock_confidence`;
- native calendar basis (verified/assumed/unknown), missing expected bars, ingestion status;
- source-clock and source-identity warnings, XAGUSD quarantine, and forecast-commit eligibility;
- stable reason codes and nonzero exit status for unexpected failures, not for normal `NO_NEW_BAR`.

Make the monitor **read-only by default**. `status` and `check` must not trigger ingestion, model forecasts, commits or maturity scoring.

## Stage 4 — Forward-ledger compatibility

- Verify Phase 21 and 24 anchors and pending forecasts remain unchanged after all engineering changes.
- Implement a read-only eligibility bridge: fresh completed bars may make a future commitment possible, but actual commits must remain an **explicit separate command** under Phase 24's frozen contract.
- For eligible assets, ensure on-time versus delayed-origin status is computed from observed clocks and commit timestamps; unknown clocks cannot be promoted.
- A data-ingestion backfill must not implicitly trigger `quant-forward mature`, access future labels, or score forecasts.

## Stage 5 — Adversarial and integration verification

Mandatory tests must cover:

1. Weekend/holiday/calendar false alarms and asset-specific sessions.
2. Naive-local vs UTC conversion (include New York, Bangkok and UTC regression cases).
3. Partial current bar, revised historical bar, nonmonotonic date, duplicate key and upstream missing data.
4. Repeat ingestion of identical batch, conflicting same-key values, transaction rollback and partial failure.
5. Rate limit, timeout, credential missing, parser schema drift and bounded retries.
6. XAGUSD extreme observation remains quarantined and unaltered.
7. Status/check read-only side-effect audit.
8. Phase 21/24 ledger hashes/chains/counts remain unchanged.
9. No backfilled historical bar or forecast becomes prospectively certified.
10. A synthetic end-to-end test of new-bar detection, ingestion and forecast eligibility, with no empirical performance metrics.

Inspect the full suite for tests that might perform uncontrolled live writes/network calls; run the full suite where safe and list any skipped or unexecutable tests rather than claiming a full pass.

Verify deterministic normalized outputs, Python compilation, CLI help, `git diff --check`, checksummed manifest and key figures/diagnostics where appropriate. Do a second run on an unchanged fixture/state to verify idempotency.

## Artifacts and reporting

Place Phase 25 code in the existing ingestion/EDA modules (primarily `src/quant/eda/` and `src/quant/eda/acquisition/`, after inspecting existing layout); tests in the established test tree.

Produce one timestamped run directory:

`reports/figures/YYYY-MM-DD_HH-mm-ss_phase25_ingestion_freshness/`

Include machine-readable `warehouse_inventory.json`, `freshness_status.json`, `root_cause_matrix.json`, `ingestion_contract.json`, `ledger_anchor_audit.json`, `test_results.json`, `run_summary.json` and a `manifest.json` with content hashes and sizes. Use only observed fields; unknown values must be `null` plus explicit reason codes. Avoid raw market-row exports, credentials or per-origin forecasts.

Create/update a durable report at `EDA/Final_Report/Phase25_Ingestion_Freshness.md` if compatible with existing report conventions. This report is a deliverable, **not** a second shared agent memory file. The Chief alone updates `EDA_MISSION.md` with status, decisions, proof anchors and next triggers.

## Stop criteria and allowed final decisions

Return exactly one:

- `INGESTION_RECOVERED_MONITORING_READY` — a real authorized source path successfully delivered newer **completed** observations to PostgreSQL, verified by source/warehouse evidence, without modifying old ledger history. Does **not** imply verified PIT or prospective model evaluation.
- `MONITORING_READY_PENDING_NEW_SESSIONS` — expected session timing explains the lack of a new completed bar; checks and monitoring are ready.
- `BLOCKED_CONNECTOR_OR_SCHEDULER` — needed live access, credentials, scheduler or provider evidence is unavailable; dry-run/monitoring and tests are complete.
- `FIX_INGESTION_BUG_PENDING_VERIFICATION` — code-level failure was fixed but a genuinely new completed live bar has not yet established recovery.
- `STOP_UNSAFE_STATE` — any ledger integrity, unsafe write, ambiguous key, conflicting bar update, or uncontrolled side effect requires an immediate halt.

There is **no requirement** to generate a new forecast or QLIKE score in this phase. Zero commits and zero matured scores are legitimate outcomes.

## Final acceptance criteria

- Root causes of Nov 5 staleness are evidenced, not guessed; provider/session unknowns are explicit.
- At least one safe status/check path works for all five assets with meaningful failure reasons.
- If ingestion is altered, idempotency, transaction safety and incomplete-bar rejection have tests.
- XAGUSD quarantine is preserved.
- Phase 21/24 ledger anchors and all existing forecasts remain unchanged.
- Focused and safe full-suite tests are reported accurately; artifact manifest verifies.
- No feature search, model fit, tune, backdated forecasts or speculative trading claim is made.
- Chief of Staff preserves all prior research decisions and writes the sole shared memory checkpoint `EDA_MISSION.md`.

## Execution instruction

**Begin immediately:** inspect the real repository, delegate independent diagnostics, establish precise root causes, implement the smallest verified repairs and monitoring, test adversarially, and report a bounded decision. Do not stop at a plan or add unrelated infrastructure. If the environment prevents a safe live integration, complete the safe engineering work and clearly state what evidence or permission is needed to proceed.
