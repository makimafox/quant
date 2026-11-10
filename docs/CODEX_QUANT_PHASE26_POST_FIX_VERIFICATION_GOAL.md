# CODEX QUANT — PHASE 26 MASTER GOAL
## Post-Fix Ingestion Verification, Per-Symbol Reconciliation & Source-Clock Audit

> Execution mode: long-horizon, hypothesis/evidence-first, bounded autonomous engineering and audit.
> Orchestrator: `$chief-of-staff`.
> Research baseline: Phase 25 decision `FIX_INGESTION_BUG_PENDING_VERIFICATION`.
> Do not present engineering tests or historical replay as proof of operational recovery.

## 0. Mission

Determine whether the Phase 25 **per-symbol market-window cleaner fix** has actually propagated through the ingestion path to **new PostgreSQL observations acquired after the fix**, while auditing the data/clock provenance required for safe forward forecast commitment. If a live scheduled run or later native observation is not available, produce an auditable **PENDING** decision, not a fabricated success. Implement only the minimal instrumentation, checks, and tests needed to resolve the missing evidence, without modifying protected ledgers or manufacturing forecasts.

**Required end states (select exactly one, with explicit evidence):**

- `POST_FIX_VERIFIED_CLOCKS_VERIFIED`: a new post-fix warehouse observation is proven with raw→clean→warehouse lineage and authenticated, complete-bar, availability/session clocks for the eligible feed(s). This status is **per feed**, not an unconditional global label.
- `POST_FIX_VERIFIED_CLOCKS_PENDING`: qualifying new post-fix warehouse observation(s) are verified, but source/session/completion/availability evidence remains insufficient for prospective commitments.
- `FIX_INGESTION_BUG_PENDING_VERIFICATION`: code fix and replay are confirmed, but no verified new post-fix warehouse observation exists.
- `POST_FIX_REGRESSION_OR_INTEGRITY_FAILURE`: credible evidence of dropped/duplicated/misdated data, unsafe writes, ledger mutation, or failed required verification.

Do not collapse feed-level outcomes into an unsupported all-feed claim. Distinguish `NO_NEW_NATIVE_BAR_EXPECTED`, `SCHEDULE_NOT_RUN`, `INGESTION_FAILURE`, `DATA_UNAVAILABLE`, and `UNKNOWN`.

## 1. Established context / guardrails

Prior phases are history, **not** independent validation:

- Phase 15.3 froze XAUUSD development observations: 2,076 rows through 2024-11-19; the 2024-11-20 exclusive cutoff was intentional, not a cleaning omission.
- Phase 21: SQLite forecast ledger contains three EWMA(0.94) entries for origin 2026-11-05 at h=1/5/20, still pending; preserve file hash, chain-head anchors, and contents. Those historical-origin commitments must never be silently relabeled on-time prospective.
- Phase 22–23: warehouse supports descriptive multi-asset EDA; source identity, authenticated session/calendar timing, PIT availability, and truly untouched labels are unverified. XAGUSD 2026-01-29 extreme log-change (~−30.5%) is unresolved; quarantine remains.
- Phase 24: multi-asset SQLite v2 ledger/identity/fixed EWMA(0.94)/maturity CLI implemented; no live eligible forecast commits. The Phase 24 ledger was reported not created during Phase 25; **discover and report current reality**, do not assume its existence.
- Phase 25: shared XAUUSD end-date cutoff in cleaner was confirmed to incorrectly remove **three existing yfinance rows**. Per-symbol market-window fix passed replay, but **no new post-fix PostgreSQL observations were verified**. Phase 25 tests: 521 passed, 1 skipped; PostgreSQL access was read-only; no provider fetch or forecast commit.
- Previous live inventory: `market_prices` = 12,706 across XAUUSD 2,582, XAGUSD 2,582, `^GSPC` 2,513, `^VIX` 2,515, `DX-Y.NYB` 2,514; last dates around 2026-11-05. `macro_indicators` 6,380; `cot_positioning` 522 GOLD rows; `quant_daily_features` derived 2,068 rows and `view_gold_eda_daily` is derived, not independent. **Re-query current counts; do not hard-code them as current.**
- Date context at prompt creation: Sunday 2026-11-08, Asia/Bangkok. Market-closed/weekend and exchange-local sessions must be considered; a missing Sunday daily bar is not by itself a pipeline failure.

**Hard protections:**

1. Empirical market observations come exclusively from authorized PostgreSQL and traceable existing raw files; synthetic fixtures only for software checks, never evidence of market recovery.
2. Default PostgreSQL to **read-only**; do not trigger writes, migrations, fresh provider requests, production schedules, backfills, inserts, merges, database corrections, or vendor API calls without an explicit authorized and scoped operational permission already present in the repo/owner instructions. If absent, stop at a proposed recovery operation and audit plan.
3. No target-label reads to score pending forward forecasts; no `quant-forward mature` against live data absent an independently justified, authorized maturity task. No forecast commits, no new training or tuning, no feature search, no historical backfill promotion, no trading system.
4. Preserve Phase 21 and Phase 24 ledger files as-is; fingerprint immutable anchors **before and after**. Read-only integrity inspection permitted, no mutation or schema migration to original ledgers.
5. No retrospective claims of `ON_TIME_PROSPECTIVE` or provider-authenticated PIT based solely on date labels, timestamps written by this project, latest-row availability, or successful test fixtures.
6. Never disable clock/freshness/quarantine gates just to make an asset eligible.
7. `EDA_MISSION.md` is the **only shared Markdown agent memory**, with `$chief-of-staff` as sole writer. Agents return structured findings to chief; they must not edit shared memory. Preserve past negative results.

## 2. Orchestration: agents and responsibilities

Chief first reads `EDA_MISSION.md`, Phase 24–25 reports, code, tests, Phase 21 anchors, current repo state, CLI help, and warehouse connection policy. Build a dependency graph and delegate independent read-only work in parallel if possible:

- **A — Ingestion Tracer:** entry points, schedulers, cleaners, raw file provenance, per-symbol end-window fix, date/calendar logic, operational logs, checkpoint lineage, failures and last successful run.
- **B — Warehouse Reconciler:** read-only per-symbol snapshot, max native dates, unique identities, missing-date/duplicate checks, raw→clean→warehouse row-level or aggregate-safe reconciliation.
- **C — Clock & Calendar Auditor:** session convention, timezone, native bar close, provider availability, poll/fetch/ingest timestamps, source auth, revisions, revision-vintage boundaries; evidence trust levels.
- **D — Monitoring/CLI Engineer:** minimal read-only status/check/verify commands with reason codes, non-invasive evidence registry, batch reports and safe exit codes.
- **E — Adversarial Test Engineer:** property/integration tests and failure-injection around cutoff regression, stale bars, absent session clocks, duplicates, timezone, hashes, readonly behavior.
- **F — Independent Auditor:** validate decisions, permissions, test provenance, negative-result preservation, ledger byte-for-byte invariants, manifests.

Agents own disjoint code/files; avoid concurrent overlapping edits. Chief integrates, resolves contradictions, records decisions and writes final reports. Do not assume tasks are complete just because a subagent reported completion.

## 3. Mandatory work loop (bounded)

Perform one broad inventory and **at most two evidence-triggered targeted follow-up passes**. Each pass must have a hypothesis, expected disconfirming observation, precise query/artifact, actual result and decision. No open-ended EDA loop and no model search.

### Pass 0 — Establish immutable baseline

- `git status`, repository/CLI topology, existing ingestion cron/scheduler and actual run logs.
- Capture Phase 21 ledger SHA-256, internal chain head, entry count, and pending statuses from existing documented anchors; discover Phase 24 ledger state safely. Audit protected files again at end.
- Validate Phase 25 raw-file replay artifacts and code diff: was per-symbol cutoff applied to all relevant symbols? Verify why exactly three rows were restored in replay and that restored rows are not automatically new provider observations.
- Record UTC current clock, local Asia/Bangkok clock and each instrument's **market-local** calendar, but never substitute current time for evidence of bar completion.
- Capture read-only warehouse snapshot metadata (transaction/snapshot if supported) and source-specific `MAX(observation_date)`, row count, ingestion timestamps if fields exist; record absent fields explicitly.

### Pass 1 — Full per-symbol reconciliation

For XAUUSD, XAGUSD, `^GSPC`, `^VIX`, and `DX-Y.NYB`:

- Trace: provider/raw file identity → file mtime **(weak evidence)** / authenticated fetch log if any → raw observations → cleaned observations → ingestion batch → warehouse primary/natural key → warehouse row → latest observable data.
- Check cleaner's **own per-symbol start/end window**, inclusive/exclusive boundary, unaligned symbol dates, duplicate dates, row order, NaNs, infinities, price consistency, nonpositive prices, frequency, interval labels and source columns.
- Produce before/after counts by symbol and dates, especially the previously dropped three rows; compare existing replay with actual DB; distinguish **replayed historical rows** from **new observations produced after the fix**.
- Detect duplicates and silent drops using `(provider, instrument, native_interval, session_date[, adjustment/price basis])` only where those fields truly exist; do not invent a universal key from the date alone.
- For each symbol list `last_native_observation_date`, `last_raw_acquired_at`, `last_cleaned_at`, `last_warehouse_written_at`, `last_successful_scheduled_run_at`, `expected_next_session`, **null/unknown for unavailable fields**.
- Report operationally meaningful distinctions: market closed vs missing expected completed native bar vs scheduler not run vs source not delivered vs cleaner dropped vs warehouse write absent vs ambiguous.
- Read and report aggregate data only where privacy, rights or owner instructions require it. Do not issue live provider fetches by default.

### Pass 2 — Temporal evidence and availability-clock audit

Build a versioned **per-feed evidence matrix** with independent provenance for:

1. **Source identity:** provider, symbol mapping, venue/underlying, trading basis, raw-file/source identifier, interval and price/adjustment convention.
2. **Session calendar:** exchange/venue/24×5 conventions, holiday/DST boundaries, date-label semantics, weekend handling, timezone and cross-asset alignment.
3. **Completed bar:** evidence source confirming OHLC finality (not merely a row label or DB arrival).
4. **Availability clock:** trusted time when complete observation became available to the process; distinguish event time, provider publication time, fetch time, clean time, warehouse commit time and forecast commit time.
5. **Revision/vintage:** update detection, overwrites, retroactive corrections, publication lags, as-of history, immutable raw snapshots and change history.
6. **Access history:** trustworthy logs that show whether labels were available before forecast commitment; no claim of untouched history without evidence.
7. **Native horizon contract:** define h=1/5/20 in **future eligible native observations**, calendar date vs trading index and missing-bar handling, with causal origin cutoff.

Assign each item `VERIFIED`, `PARTIALLY_EVIDENCED`, `ASSUMED`, `MISSING`, or `CONTRADICTED`; link exact artifact/query/log. Do not upgrade `PARTIALLY_EVIDENCED` because synthetic tests pass. Macro/COT release/vintage evidence is out of forecast-commit scope, but inventory its unresolved blockers if encountered; do not join macro/COT as same-day features.

### Pass 3 — Monitoring and safety hardening (minimal scope)

- Reuse existing `quant-forward` and ingestion CLI; discover actual command names and schemas before extending. Preserve backwards compatibility, avoid speculative CLI flags.
- Add/validate **read-only** diagnostic commands (e.g. `status`, `check`, `verify-ingestion` only if they fit existing architecture) with JSON output, stable per-symbol reason codes, UTC timestamps, versioned protocol, input evidence references, and nonzero exit for real contract/regression failures.
- Report states: `NEW_BAR_VERIFIED`, `NO_NEW_NATIVE_BAR_EXPECTED`, `SCHEDULE_NOT_RUN`, `MISSING_EXPECTED_BAR`, `SOURCE_NOT_AVAILABLE`, `POST_FIX_NOT_PROPAGATED`, `CLOCK_UNVERIFIED`, `QUARANTINED`, `UNKNOWN`.
- Implement careful freshness logic based on **asset-local eligible sessions** rather than wall-clock elapsed days. Distinguish observation recency from availability/operational freshness; no fixed universal 24h rule.
- Idempotent reruns: identical snapshot yields identical **semantic** audit outputs (exclude audit-generated runtime stamp); never generate duplicate or mutable forecast entries.
- Optional: add safe scheduling instructions/config **disabled by default**, not a new autonomous job that fetches or writes without permission.
- Refuse or halt if authorization constraints or evidence integrity make safe execution impossible. Emit actionable blockers rather than silently loosening gates.

### Pass 4 — Verification and adversarial scenarios

Required tests include:

- Per-symbol cleaner retains rows beyond shorter XAUUSD window; exact three-row replay case, no cross-symbol cutoff regression.
- Closed-market weekend, holidays and DST are not falsely flagged as ingestion faults; missing a genuinely expected completed session is flagged.
- Distinguish row date, fetch time, warehouse arrival and verified complete-bar time; no source clock ⇒ fail closed for `ON_TIME_PROSPECTIVE`.
- No new post-fix observation ⇒ decision remains pending even with passing synthetic lifecycle tests.
- Provider duplicate/correction/delayed upload: no unproven vintage; define how same-key changed OHLC is flagged.
- XAGUSD outlier/quarantine cannot be bypassed by fresh date alone.
- Warehouse access remains read-only; tests must not accidentally connect production for synthetic data.
- Forecast ledger byte integrity, hash chain and original anchors unchanged after all diagnostics.
- Repeated CLI use is deterministic and non-mutating; fail closed on missing/invalid identity or unknown instrument.
- No live target scoring or predictive training paths executed.

Run all focused tests and the full project suite, compilation, CLI help, `git diff --check`, and manifest hash/size verification. State exact passed/skipped/failed counts. A passing test suite does **not** imply successful live ingestion or verified source clocks.

## 4. Evidence threshold for declaring Phase 25 fix propagated

**Necessary evidence** for a given feed:

- The checked code version includes the per-symbol window fix, and its execution is linked to an actual post-fix ingestion batch/run.
- A **genuinely new source observation**, not merely an older row replayed, has immutable raw provenance or otherwise sufficiently auditable post-fix acquisition evidence.
- The observation flows through raw→clean→warehouse (or through a well-documented equivalent path), with consistent instrument/date/interval/price semantics and no silent drops.
- PostgreSQL read-only comparison after the batch confirms the corresponding observation exists and is not a duplicate/retroactive reinterpretation of an old row.
- Reconciliation/test evidence includes negative controls and passes integrity checks.

**Additional evidence required for on-time forecast eligibility:** authenticated identity and native session/calendar; completed-bar finality; trusted availability timestamp that precedes forecast commit; approved/reproducible forecast protocol and no intervening outcome leakage; quarantine clear. Recovery verification and forecast eligibility are **separate gates**. Never invoke a live forecast commit merely to test eligibility.

## 5. Permission and execution policy

Begin with the least-privilege available repository and PostgreSQL read-only credentials. If scheduler logs, raw-provider artifacts or DB metadata cannot be accessed, document the exact missing artifact and the minimal operator action needed. **Do not** create the missing data by manual editing, re-dating existing rows, making a hidden external fetch or altering a production schedule. Only execute write/fetch operations if independently pre-authorized for this exact scope, with rollback and auditability; otherwise provide a ready-to-run operator verification plan without executing it.

If the next scheduled ingestion is in the future or no eligible market session has completed, **finish now** with a blocked decision, verified code/tests and the next exact audit commands; do not promise background work or wait indefinitely.

## 6. Required artifacts

Create a timestamped directory:

`reports/figures/YYYY-MM-DD_HH-mm-ss_phase26_post_fix_ingestion_verification/`

Save (adjust format to actual repository conventions, never invent measured values):

- `protocol.json`: scope, read-only policy, decision gates, checked git revision, source evidence contracts, test protocol.
- `warehouse_snapshot.json`: actual read-only rows/counts/max dates, query and observation timestamp metadata; privacy-safe aggregation as needed.
- `per_symbol_reconciliation.csv`: raw vs clean vs warehouse windows/counts, overlap, missing/extra dates and status.
- `ingestion_trace.json`: discovered path, scheduler evidence, execution IDs and root-cause hypotheses.
- `source_clock_evidence.json`: provenance-backed per-feed matrix and uncertainties.
- `freshness_decisions.json`: per-feed states/reason codes/expected native session and missing evidence.
- `protected_ledgers_before_after.json`: SHA-256, hash-chain heads, presence/absence and invariant checks, without ledger mutation.
- `test_results.json`: commands, counts, skipped reasons and coverage of adversarial cases.
- `manifest.json`: file hashes/sizes, protocols, tool/commit versions, redaction notes.
- Clear, compact visual figures **only where they add diagnostic value**, including per-feed last date vs expected eligible session, reconciliation waterfall, evidence completeness matrix. Figures must use real observed data and label unknowns explicitly.

Report:

`EDA/Final_Report/Phase26_Post_Fix_Ingestion_Verification.md`

Sections: executive decision; previous phase context; baseline snapshot; confirmed/unconfirmed post-fix propagation; raw→clean→warehouse reconciliation; per-symbol clock/evidence matrix; calendar and outlier notes; code changes; adversarial verification; ledger invariants; operational runbook; exact outstanding blockers; reproducibility; next action gates.

Chief writes **only** `EDA_MISSION.md` for shared agent memory, with concise dated checkpoint, decision, evidence links, next unblocker and explicit 'no model/search/forecast/score executed' notes. Do not proliferate shared Markdown files.

## 7. Final response schema

Respond with the following completed fields, supported by actual evidence, never placeholders posing as observed facts:

1. **Decision** (exactly one of the four defined states; per-feed statuses if mixed).
2. **Did a truly new post-fix observation reach PostgreSQL?** Yes/No/Unverified; asset and dates; provenance path.
3. **Per-feed reconciliation** (five assets; explicit failure/unknown reason).
4. **Clock evidence** (what is verified vs still unknown; no blanket on-time claims).
5. **Safety** (PostgreSQL read-only status, provider fetch/write/target read/forecast commit count, Phase 21/24 immutable anchor checks, XAGUSD quarantine).
6. **Verification** (focused/full tests, skipped, compile, CLI, diff, manifest).
7. **Artifacts and report paths**, with exact repo-relative paths.
8. **The single next operator action**, if blocked (e.g., check after next eligible completed native session + scheduled ingestion), with a read-only command using **actual** supported CLI syntax.

## 8. Definition of done

This phase is done when the audit and technical verification have been completed and the decision truthfully reflects the current available evidence. **A pending/block decision is a valid successful research outcome.** Do not keep looping for new data, widen into asset modeling, loosen eligibility gates, or invent operational success to satisfy a positive milestone.

**Execute the bounded plan, delegate and audit, implement minimal safe verification improvements, run tests, report evidence, update `EDA_MISSION.md`, and stop.**
