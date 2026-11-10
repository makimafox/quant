# Codex Goal Check — Phase 26 Post-Fix Ingestion Verification

## Role & Mission

Act as `$chief-of-staff` for the existing `quant` repository. Execute a **bounded, evidence-driven verification** of Phase 25's cleaner fix and Phase 26's pending verification gate. This is a **goal check, not a new research phase**. Consult `EDA_MISSION.md`, `EDA/Final_Report/Phase25_Ingestion_Freshness.md`, and `EDA/Final_Report/Phase26_Post_Fix_Ingestion_Verification.md` for exact project contracts, existing evidence anchors, and safety rules. Use the existing repository implementation and CLI rather than inventing new infrastructure.

**Goal:** Determine whether the first *actual post-fix scheduled run* of `quant_data_pipeline` completed and demonstrably used the per-symbol cleaner, whether source→raw→clean→PostgreSQL reconciliation holds for each of five assets, and whether newly ingested data can be established independently from DAG success. Distinguish pipeline recovery evidence from source timing / forecast-commit eligibility.

## Known Context — verify rather than assume

- Phase 25 fixed a bug in which the XAUUSD end date truncated three available yfinance observations. A replay of existing raw data retained those rows, but no post-fix warehouse observation had been verified.
- Phase 26 decision remains `FIX_INGESTION_BUG_PENDING_VERIFICATION`.
- The two latest user-supplied observations were collected around **2026-11-09 00:36–00:38 Asia/Bangkok**, before the expected 06:00 Bangkok scheduled run. The latest observed Airflow run was `scheduled__2026-11-07T23:00:00+00:00` (started 2026-11-08 06:11 Bangkok, succeeded). The next expected run ID is `scheduled__2026-11-08T23:00:00+00:00`. **Do not treat this as executed until independently found in Airflow metadata.** The scheduler may use a delay, catchup rules, or an unavailable runtime; inspect reality.
- Last warehouse snapshot ID: `774:774:`. Latest trade-date label for all five assets was `2026-11-05`. Row counts: XAUUSD 2582; XAGUSD 2582; `^GSPC` 2513; `^VIX` 2515; `DX-Y.NYB` 2514.
- Last read-only freshness output indicated `SOURCE_BAR_COMPLETION_CLOCK_UNVERIFIED`, `SESSION_CALENDAR_UNVERIFIED`, and `DATABASE_COMMIT_TIME_NOT_RECORDED`. All five assets were **forecast-commit ineligible**; XAGUSD was also `QUARANTINED_ANOMALY` for the unresolved 2026-01-29 extreme event.
- Phase 21 SQLite ledger has three pending historical-origin forecasts; previous file SHA256 `657f679a5f9380b6643669a954674d9cc6937deb0a1e22585953b124cd509d72` and chain head `289edc7321db52a1bea2c53cfc97596ab27bc807f21d07ee82e70218547cfa63`. Phase 24 ledger previously did not exist (zero commits). Preserve both states and detect drift without creating files.

## Governance & safety — mandatory

1. **Read-only verification only** for PostgreSQL and Airflow; commands may inspect logs, run metadata and query aggregate/instrument/date counts and digest evidence, but must not trigger DAGs, fetch providers, write PostgreSQL, alter scheduler state, create new forecast commitments, or mature/score forecast targets. No protected holdout/forward-target labels are to be queried. The existing `freshness` command is allowed if its read-only behavior is confirmed first.
2. Do not fabricate `provider_available_at`, `bar_completed_at`, `db_committed_at`, session calendars, or provider identity. Observation dates and fetcher wall-clock values do not authenticate these clocks.
3. Preserve Phase 21 ledger bytes and chain head; keep Phase 24 ledger absent unless a documented prior action created it. Never initialize a ledger simply to inspect it.
4. Keep XAGUSD quarantine unchanged. No feature search, model training/tuning, trading, or leakage-prone experiments.
5. `EDA_MISSION.md` is the only **shared agent-memory Markdown** and may be written **only by the chief-of-staff**. Subagents report via their returned tool output or assigned non-memory artifacts, not competing shared Markdown files. Historical reports remain immutable unless explicitly required for a factual correction.
6. Persist new run artifacts to `reports/figures/YYYY-MM-DD_HH-mm-ss_phase26_goal_check/`, including bounded machine-readable evidence, SHA-256 manifest, and concise human audit summary. Avoid dumping raw market data or sensitive connection strings.

## Execution Plan — perform in order

### G0. Baseline and runtime discovery

- Read the mission/checkpoint, Phase 25/26 reports, current DAG definition, cleaner change, and relevant `freshness` CLI code. Record repository revision, clean/dirty state, local/UTC time, container availability, current config (redacted), and hash anchors.
- Identify the actual Phase 25 cleaner fix commit/version and when it became available to the Airflow worker/scheduler execution environment. Distinguish **code on host** from **code in running containers**; inspect image tag, bind mounts, working dir, import path, source digest, and DAG task command if available.
- Avoid guessing where `docker compose` must run: discover the repository compose project and actual service names first.

### G1. Airflow run check (read-only)

Run the documented command, if environment permits:

```bash
docker compose exec -T airflow-scheduler \
  airflow dags list-runs quant_data_pipeline \
  --no-backfill -o json
```

- Find `scheduled__2026-11-08T23:00:00+00:00` and all subsequent runs, if any. Capture `run_id`, logical date, actual start/end, `state`, task-level states, and relevant failed/retried task logs (secrets redacted).
- If it has not started: check DAG pause state, scheduler heartbeat/health, timetable/timezone, next run, queued status and worker availability **read-only**. Distinguish `NOT_DUE`, `SCHEDULER_STALLED`, `PAUSED`, `WAITING`, and `UNKNOWN`. Do not treat a previously successful run as proof of post-fix execution.
- If it succeeded, validate that the actual task container used the corrected cleaner; compare code commit/digest, task logs, mount paths or container image evidence. `success` alone is insufficient.

### G2. Per-asset ingestion reconciliation

- Before running commands that emit files, confirm they do not mutate database tables or ledger bytes. Execute:

```bash
PYTHONPATH=src ./.venv/bin/python \
  -m quant.eda.multi_asset_forward_cli \
  freshness --output-root reports/figures
```

- Read and summarize its generated snapshot; compare against `774:774:`, previous row counts and latest label `2026-11-05` for each instrument. Compare **per-asset** counts, min/max labels, duplicates, missing/invalid OHLC, and available last-fetch timestamps.
- Reconcile (where evidence actually exists): provider acquisition attempt → raw file or immutable batch identifier → cleaner output per symbol → loader task outcome → PostgreSQL row presence and unique key. Record input/output digests and acquisition/run IDs. For each step label `VERIFIED`, `MISSING_EVIDENCE`, or `FAILED`.
- Specifically test whether the three previously dropped yfinance observations survive the corrected cleaner and appear in the expected cleaned outputs and warehouse, **without importing or rewriting them**. If original provider raw files no longer exist, mark that step unverified; do not infer a successful ingest from counts alone.
- Distinguish: (a) newly fetched but not newly dated rows; (b) actual new observation trade-date labels; (c) previously existing rows rewritten/upserted; (d) absence of new bars due to calendars; and (e) missing pipeline evidence. Do not call (a)–(c) 'new prospective observations' without the appropriate timing evidence.

### G3. Clock and calendar evidence audit

For each asset report: provider/source identity, native interval, session calendar and timezone, last accepted completed bar, `provider_available_at`, `fetched_at`, Airflow task start/end, PostgreSQL commit timestamp, raw row lineage, revision/version history, and precision/source of each fact. Mark unavailable fields `UNKNOWN`, not `VERIFIED`.

- **Market closure does not equal ingestion success or failure**. Distinguish metal FX-style sessions from US equity/index sessions; without authenticated calendars report assumptions only.
- Provider fetch timestamp stored in a row is neither authenticated bar completion nor PostgreSQL commit time.
- Forecast guard remains fail-closed unless existing protocol conditions are satisfied with contemporaneous evidence; no manual override.

### G4. Ledger and no-leakage checks

- Check Phase 21 file SHA-256 against the anchor above using byte-level read only; inspect chain head only if the established read-only verifier is available and no bytes are modified.
- Confirm no Phase 24 forecast ledger was implicitly created by the goal check. Record record counts, paths, file hashes and all changes, if any.
- Assert `0` new forecast commits, `0` maturity evaluations / QLIKE scores, `0` protected-target reads, `0` PostgreSQL writes or provider fetches caused by this goal check.

### G5. Validation and reproducibility

- Run only relevant existing tests for cleaner per-symbol end-date, reconciliation, freshness, forecast guard, and ledger integrity. If lightweight and practical, run full pytest suite; record passed, failed, skipped counts exactly. Do not report inferred outcomes.
- Confirm compilation, CLI help and `git diff --check` as appropriate.
- Produce manifest with SHA-256 and sizes; verify all artifacts against the manifest; include code revision and timestamps. Clearly distinguish historical facts from this new run.

## Bounded diagnostic follow-ups

Permit at most **two targeted diagnostic passes**, only when first-pass evidence exposes a specific, repairable observation gap. Each pass must state its hypothesis, bounded read-only check, observed result, and whether the verdict changed. **Do not** silently edit pipeline code, run backfills, trigger jobs or create a new Phase 27. If access to the running environment is unavailable, report `ENVIRONMENT_NOT_ACCESSIBLE` and provide exact commands for the owner to run, rather than claiming the gate passed.

## Decision table — choose exactly one

- `POST_FIX_VERIFIED_CLOCKS_VERIFIED`: a post-fix scheduled run demonstrably used corrected cleaner, per-symbol source→clean→warehouse evidence passes, and authenticated/source-specific bar completion + availability/session clocks are sufficiently evidenced. Forecast eligibility is a *separate* protocol check; no forecast commit here.
- `POST_FIX_VERIFIED_CLOCKS_PENDING`: a post-fix run demonstrably used corrected cleaner and reconciliation passes, but session/bar completion/provider availability/DB commit clocks are still incomplete.
- `FIX_INGESTION_BUG_PENDING_VERIFICATION`: no genuinely post-fix execution or warehouse reconciliation can be verified, and no concrete regression is demonstrated.
- `POST_FIX_REGRESSION_OR_INTEGRITY_FAILURE`: an evidenced cleaner regression, inconsistent warehouse reconciliation, unexpected ledger mutation, or another integrity violation occurred.
- `ENVIRONMENT_NOT_ACCESSIBLE`: required runtime evidence cannot be accessed; do not guess or collapse this into a pass.

If the post-fix DAG ran but the warehouse has no newer date labels due to non-trading days, do not automatically fail: evaluate cleaner deployment and per-symbol reconciliation independently, and flag `NO_NEW_NATIVE_OBSERVATION` as a separate result. If the first post-fix run successfully processed only already-seen observations, report what was proven and leave **new prospective observation** readiness pending.

## Deliverables

1. `EDA/Final_Report/Phase26_Goal_Check.md`: concise evidence-indexed report (run ID + actual times; post-fix code hash in execution environment; asset reconciliation table; clock evidence table; ledger byte anchors; verdict; exact missing prerequisites and next actions).
2. `reports/figures/<timestamp>_phase26_goal_check/`: redacted Airflow metadata summary, snapshot comparison, per-symbol reconciliation, clock audit, ledger integrity audit, test output summary, decision JSON, artifact manifest/hash checks. No raw market row dumps or secrets.
3. Update `EDA_MISSION.md` once via the chief only with the observed decision, proof anchors, unresolved issues and next gate. Do not rewrite old negative research decisions.

## Required final assistant output to owner

State exactly: **DECISION**, whether the Nov 9 scheduled run actually happened, whether corrected cleaner was executed, which specific asset rows changed (if any), whether clocks are independently verified, forecast-commit eligibility (do not commit), Phase 21/24 ledger integrity, exact test count, links/paths to artifacts, and the smallest next action. Clearly separate **DAG SUCCESS**, **POST-FIX CLEANER DEPLOYMENT**, **WAREHOUSE RECOVERY**, **PROSPECTIVE FORECAST READINESS**.

Start immediately with read-only discovery and the check. Never assume the schedule has fired solely because the calendar date has passed.
