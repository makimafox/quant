# Codex Goal — Phase 24: Multi-Asset Prospective Forecast Ledger & Evaluation Readiness

> **Execution mode:** Long-horizon implementation task, orchestrated by `$chief-of-staff`.
> **Research status:** `ACADEMIC_RESEARCH_ACTIVE`; findings remain `UNVERIFIED_EXPLORATORY_REAL` where historical availability is not authenticated.
> **Primary objective:** Extend the proven Phase 21 XAUUSD-only forward forecast workflow into a robust, auditable, multi-asset baseline forecasting and prospective evaluation system **without** fabricating forecasts, modifying historical ledger records, performing new feature search, or claiming trading readiness.

## 0. Required context and immutable historical findings

Before changing code, read `EDA_MISSION.md`, the Phase 21 and Phase 23 reports and protocol/manifests, and the relevant existing code. Locate exact paths from the repository; do not invent module names or interfaces.

- Phase 21 wrote three frozen EWMA(0.94) XAUUSD h=1/5/20 forecasts with origin **2026-11-05** into a distinct SQLite ledger, with zero matured forecasts at its completion. Preserve its records, hash-chain head, original timestamps, and classification. Distinguish `origin_bar_date` from `committed_at`: commitment after the origin date is **not** proof of an on-time origin forecast.
- Phase 23: PostgreSQL `market_prices` includes XAUUSD (2,582), XAGUSD (2,582), `^GSPC` (2,513), `^VIX` (2,515), and `DX-Y.NYB` (2,514), through 2026-11-05 as audited. Other warehouse tables include macro, COT and derived features. These numbers are **historical audit facts**, not current live-data assumptions.
- The XAGUSD close-log-change anomaly around **2026-01-29** (approximately −30.5%) remains unresolved; internally consistent OHLC alone does not authenticate it. No silent outlier removal, correction, or smoothing.
- Phase 23's multi-asset identity proof was synthetic-only, not a deployed workflow. The 3 Phase 21 forecasts are pending; no real QLIKE has been computed.
- Phase 15.3 found fixed EWMA(0.94) pooled-best among the tested XAUUSD development benchmarks at h=1,5,20, but that is adaptive exploratory evidence, not proof of superiority on silver/equities.
- Phase 20 and Phase 23 stopped new historical empirical hypothesis search: `STOP_NO_NEW_EVIDENCE`. Do not restart feature evolution, tuning, or model selection in Phase 24.

## 1. Scope and success definition

**Build and test**, not merely propose:

1. A versioned multi-asset identity and daily-bar observation contract.
2. A frozen fixed-parameter baseline forecast engine for each eligible asset, with explicit units, horizons, information cutoff, and origin semantics.
3. An append-only forecast ledger with atomic, idempotent commitments and independently verifiable integrity, reusing existing Phase 21 components where safe.
4. A maturity evaluator that only evaluates committed forecasts against genuinely later eligible observations, with clear blocked/pending outcomes.
5. Operational read-only status and integrity CLI commands, artifacts and tests.
6. Reproducible evidence and a truthful readiness decision.

**No live trading, execution endpoints, experimental new features, hyperparameter tuning, automatic backfilled commits, vendor/PIT promotion, or leakage-prone scoring.**

## 2. Source contract, research classification, and access policy

- **PostgreSQL is the only real empirical observation source.** Use existing read-only warehouse connection machinery. Do not fetch Yahoo, TradingView, Cboe, FRED, alternative CSVs or external APIs. Existing checked-in historic artifacts may be read as reference metadata, not as new empirical forecast data.
- The project owner confirms the warehouse may be used for academic ML research. Record this as **owner-provided authorization** in `EDA_MISSION.md`; do not relabel it as independently verified vendor documentation. Do not repeat a permission search as a prerequisite for this work.
- Historical PIT source availability, market sessions, bar completion, and revisions remain unverified. Use an explicit **assumed after-complete-bar research convention** where appropriate and label outputs clearly; never assert `VERIFIED_PIT`.
- SQLite is allowed **only** as the derived append-only forecast/assessment ledger and metadata store. It is not an independent source of empirical market observations.
- Treat database credentials as secrets: no credential logging, embedding in artifacts, or unnecessary copies of source OHLC rows. Avoid raw data and per-origin forecast exports when not necessary; audit hashes, aggregate metrics and essential ledger records are sufficient.
- Do not change source PostgreSQL tables. Keep any SQLite schema migration backed up, versioned and safe. Do not edit or rewrite existing Phase 21 ledger bytes.

## 3. Orchestration: `$chief-of-staff` and single shared Markdown

Use `$chief-of-staff` to create independent subagent tasks with explicit file ownership and test boundaries. Recommended agents:

- **Agent A — Protocol and asset identity:** inspect Phase 21/23, define canonical asset/provider/interval/price-type/timezone/calendar fields; reject ambiguous mappings and collisions.
- **Agent B — Forecast generation and persistence:** adapt existing EWMA(0.94) forecast engine and implement ledger integration/atomic append-only commitments.
- **Agent C — Outcome maturity and scoring:** define sufficient future returns, horizon alignment, target construction and QLIKE with strict one-time scoring.
- **Agent D — Data quality and anomaly controls:** ensure read-only PostgreSQL filtering, asset-wise data checks, silver anomaly policy, and robust gaps/session handling.
- **Agent E — Adversarial verification:** independently test chronology, integrity, ledger isolation, idempotency, replay resistance, source snapshot changes and bad inputs.
- **Agent F — CLI/operations/integration:** wire status/check/mature commands, reporting, manifests and full-suite execution.

**Shared memory:** `EDA_MISSION.md` is the **only shared Markdown file for agent-to-agent communication, decisions, checkpoints and handover**. Only the Chief writes it. Agents should return concise task results to the Chief, not edit competing memory files. Normal code, test, machine-readable run artifacts and the final requested report may be created; these are not agent memory files. Record ownership, blockers, exact test commands, artifact paths and restart state in the shared checkpoint.

## 4. Implementation stages and hard gates

### Stage 0 — Repository preflight and safety checks

- Inventory Phase 21 forecast and sealed collector implementations; inspect existing CLI (`quant-forward`) and SQLite data schema before design.
- Verify Phase 21 ledger integrity and baseline chain head **before** any changes.
- Confirm PostgreSQL queries are read-only and bounded, and that the existing three forecasts stay pending unless genuinely mature.
- Inspect prior Phase 23 synthetic asset identity tests and the exact anomaly record; preserve historical negative research decisions.
- Produce a short contract matrix: known, assumed, missing, forbidden. **Fail safely** on unknown connector or stored schema semantics; do not silently substitute behavior.

### Stage 1 — Versioned multi-asset identity contract

Define a stable immutable forecast-series key with, at minimum:

`source_namespace`, `provider_label`, `provider_symbol`, `canonical_symbol`, `instrument_type`, `venue_or_session_assumption`, `bar_interval`, `price_basis`, `calendar_id_or_assumption`, `timestamp_semantics`, `timezone`, `contract_version`.

Do not equate `^GSPC` with a tradable ETF, `^VIX` with variance itself, or `DX-Y.NYB` with another dollar-index instrument. Treat `1d` bar labels as **date labels**, not proof of common close times. Ensure identities for XAUUSD, XAGUSD, `^GSPC`, `^VIX`, and `DX-Y.NYB` cannot collide. Missing metadata must be represented explicitly as `UNVERIFIED`/`ASSUMED` and not invented.

Test schema version changes, aliases, collisions, interval mixes, daylight savings/timezone labels and deterministic identity hashing. Do not promote a derived view to an independent asset feed.

### Stage 2 — Asset-specific descriptive eligibility (no model search)

For each asset, assess:
- Sample count, date monotonicity, duplicates, OHLC integrity and weekday/session gaps.
- Close-to-close log-return construction using **each asset's own trading-observation sequence**, not unverified calendar-day forward fills.
- Enough trailing valid observations for fixed EWMA and each h=1/5/20 target; explicit missing/gap policy.
- XAGUSD January 2026 anomaly: preserve raw values, record sensitivity/status, and block that asset if a predeclared anomaly rule makes the forecast unsafe; do not use the anomaly to hand-optimize parameters.

Report eligibility per identity and horizon: `ELIGIBLE_EXPLORATORY`, `PENDING_DATA`, `QUARANTINED_ANOMALY`, or `BLOCKED_IDENTITY`, with reasons. Descriptive EDA is not evidence of future predictive validity.

### Stage 3 — Frozen baseline forecasts

- Start from **EWMA(0.94)** as a *fixed, unevaluated reference* across candidate instruments, not a selected asset-optimal model. No asset-specific alpha/lambda tuning.
- Verify the exact EWMA recursion and initialization against the existing implementation and independent unit tests.
- Predictions are cumulative unannualized **forward variance**, for h=1/5/20; the predicted variance must be positive, finite, and have the same units as later realized variance targets.
- Record the cutoff observation, data read time, forecast creation/commit time (UTC offset-aware), digest of eligible input window, model/version/protocol hashes, and research/clock classification.
- **No backfill masquerading as prospective forecasting:** a new forecast for an origin earlier than commitment must retain a truthful delayed-origin label and cannot be upgraded by changing a status field. If the policy requires on-time commitment, refuse and give a status report rather than inventing eligible origins.
- Assess freshness using actual warehouse observations and local execution time; do not infer that a given row is newly available from its date alone.

### Stage 4 — Append-only multi-asset forecast ledger

Build on Phase 21, without breaking or mutating it. Prefer a new versioned namespace or independent SQLite ledger with explicit linkage to legacy hashes. Implement:

- Uniqueness of `(identity_hash, model_version_hash, origin_key, horizon, protocol_hash)` and atomic commit-before-target-read guarantees.
- Idempotent re-runs; consistent duplicate treatment; immutable forecast values and timestamps.
- Hash chaining, chain verifier, transaction boundaries, partial-write recovery, and corruption detection.
- Explicit provenance classification: `ON_TIME_PROSPECTIVE` only when independently substantiated by captured clocks/access controls, otherwise `DELAYED_ORIGIN` or `PROSPECTIVE_UNVERIFIED_CLOCK` as applicable.
- Separate asset identities and safe cross-asset isolation.
- Ledger inspection/status commands that cannot change forecasts or retroactively seal/edit them.

Perform a full lifecycle on **synthetic fixtures in an isolated test ledger** first. Do not mix those fixtures with real warehouse forecasts.

### Stage 5 — Strict outcome maturity and evaluation

- Mature only when a qualifying, later sequence of actual observations exists under the frozen horizon and calendar convention.
- Calculate targets as `RV[t,h] = sum_{i=1..h}(log(C[t+i]/C[t+i-1]))^2` using the same identity/source sequence, with no unverified joins or future bars in the original forecast computation.
- Forbid scoring against historical observations already available to the process at forecast commitment. If the source clock evidence cannot prove prospectivity, label the evaluation `FORWARD_EXPLORATORY_UNVERIFIED`, never independent validation.
- Enforce exactly-once/idempotent scoring, keep event history immutable, refuse rewrites after a failed or successful scoring attempt per the versioned scoring contract.
- QLIKE: `y / vhat + log(vhat)` using the predeclared strictly positive finite forecast variance; verify units and floor policy independently. Report by asset/horizon, not pooled across different target scales.
- Until forecasts actually mature, return `PENDING_NEW_OBSERVATIONS` with counts and **no numerical real target or loss**.

### Stage 6 — CLI, monitoring and audit artifacts

Implement or extend existing CLI without breaking Phase 21 commands:

- `status` — asset/horizon counts, last observed date, last commit time, pending/matured/scored, staleness and quarantine flags.
- `check` — read-only data freshness, source identity, ledger hash-chain and protocol integrity.
- `forecast` — safe opt-in commit **only** when freshness/clock policy permits; no automatic retrospective backfill.
- `mature` — opt-in target eligibility/score for eligible recorded forecasts only; never implicitly re-fit or tune.

Discover actual argument conventions before implementing these names; expose help and comprehensive dry-run mode. Never run indefinite background loops or a scheduler unless separately requested and configured. Do not claim monitoring is deployed if only CLI exists.

Use timestamped `reports/figures/YYYY-MM-DD_HH-mm-ss_phase24_multiasset_forward/` directories for structured protocol, identity matrix, source quality summaries, lifecycle status, regression/verification summaries, plot(s) only when meaningful, and SHA-256 manifest. Never include secrets or unjustified raw-price dumps. Ensure collision-safe output dirs and deterministic core artifacts. Avoid plots implying real forecasting accuracy when all scores are pending.

### Stage 7 — Independent verification, reproducibility and delivery

Require focused tests for identity collisions, source-clock assumptions, constant/invalid values, XAGUSD anomaly handling, timezones, gaps, same-date mismatches, duplicate commits, commit-before-target-read, outcome maturity boundary, absent future bars, partial transactions, failed scoring, hash tamper, legacy-ledger non-mutation, fixed lambda, QLIKE reference calculation and database read-only behavior.

- Repeat isolated fixture runs and verify stable core hashes.
- For real warehouse access, record a bounded read-only evidence snapshot and count/hash metadata; never label it independent validation.
- Run `python -m compileall` or appropriate compilation checks, focused suites, full repository tests when safe, CLI help checks, `git diff --check`, and manifest integrity.
- If the full suite cannot be run safely, document exact unsafe paths and do not claim it passed.
- Compare Phase 21 legacy hash-chain head and 3 forecast records **before and after** implementation. They must remain unchanged.
- Chief updates `EDA_MISSION.md` with completed/blocked items, exact run path, commands, test counts, decisions and next observations required.

## 5. Fail-fast and integrity conditions

Stop or quarantine the affected asset/horizon (without blocking independent safe assets) on:
- Ambiguous identity or conflicting provider/interval/calendar metadata.
- Forecast-origins whose data availability is ambiguous under the predeclared research classification.
- Nonpositive/nonfinite forecast variance or inconsistent variance units.
- Target data already observed before commitment, or missing evidence needed to call a result prospective.
- Any attempt to edit historical Phase 21 forecasts or rewrite a hash chain.
- Outlier/constant-series failures that invalidate the affected model input under frozen quality rules.
- Inconsistent sample/forecast keys or unexplained data corrections.

A blocked or pending result is valid if accurately documented. **Never fabricate matured outcomes, forecasts or performance metrics to satisfy an acceptance criterion.**

## 6. Decisions and acceptance criteria

Choose one overall decision:

- `MULTI_ASSET_LEDGER_READY_PENDING_NEW_OBSERVATIONS` — identity, baseline, ledger and tests work; no eligible new target outcomes yet.
- `MULTI_ASSET_FORWARD_EVALUATION_ACTIVE` — genuinely future eligible observations have matured; only truthful scored records exist under explicit evidence classification.
- `PARTIAL_ASSET_READINESS` — some assets eligible, others quarantined/blocked; list each reason.
- `FIX_IDENTITY_OR_LEDGER_BUG` — contract/integrity bug prevents trustworthy operation.
- `BLOCKED_NEW_OBSERVATIONS_OR_CLOCKS` — no forecast can be newly committed or matured under the current clock/freshness contract.

Acceptance requires: an explicit versioned multi-asset contract; usable and tested isolated SQLite ledger; EWMA reference forecasts with common units/cutoffs; deterministic status and maturity handling; preserved legacy Phase 21 bytes/hash-head; no historical reclassification; sufficient adversarial tests; checksummed artifacts; Chief-owned `EDA_MISSION.md` checkpoint. No newly selected trading model is required.

## 7. Final output format for Codex

Return one concise final report containing:

1. Research decision and capabilities completed (implemented vs scaffold vs unverified).
2. Asset-by-asset eligibility and explicit session/source-clock assumptions.
3. Forecasts committed by asset/horizon, split into on-time, delayed-origin and unverified classes; any matured/scored counts, including zero.
4. What happened to the three legacy XAUUSD forecasts and the before/after ledger hash-chain head.
5. Executed tests, test counts, skipped tests, reproducibility and manifest verification.
6. Exact modified paths and output artifact directory, plus the `EDA_MISSION.md` checkpoint.
7. Clear next action when later PostgreSQL observations arrive.

**Do not stop at a design document. Implement and test within the existing repository. Do not start any new historical feature search or tuning.**
