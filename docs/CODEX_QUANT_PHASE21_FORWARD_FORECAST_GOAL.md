# Codex Master Goal — Phase 21: Prospective Forecast Ledger & Forward Evaluation

## Mission

Use **`$chief-of-staff`** to implement a reproducible, auditable **prospective forecast-recording and delayed-outcome evaluation workflow** for the existing Quant academic research repository. Build on the completed Phases 15.3–20 and the Phase 21 preflight. **Do not restart historical feature evolution, train/tune new models, or reclassify historical development observations as an untouched holdout.**

The practical milestone is to **record a frozen EWMA(0.94) XAUUSD forecast before its outcome exists**, then evaluate only after sufficient genuinely newer warehouse observations have arrived. Demonstrate the full lifecycle using **synthetic fixtures only** when genuinely forward real observations are not yet available. Do not fabricate a successful empirical forward evaluation.

## Established context — inspect, do not assume

- Real empirical source: existing **PostgreSQL**, read-only. The latest reported inventory includes XAUUSD daily records through **2026-11-05**, while earlier research inspected data through at least **2026-11-04**. The Nov 5 row is **not an authenticated untouched holdout**.
- The Phase 15.3 development benchmark used **2,076 rows through 2024-11-19**, h=1/5/20, and 5,322 matched forecast rows. EWMA(0.94) had the lowest pooled development QLIKE, but that result is not independent validation.
- Prior fixed-feature model searches and Phase 20 terminated with negative/no-new-evidence decisions. Respect those decisions.
- The repository contains `src/quant/eda/forward.py`, `src/quant/eda/acquisition/sealed_collector.py`, and `src/quant/eda/acquisition/ledger.py`, which concern **bar collection**, not prospective model forecast logging. Inspect code and contracts before extending them.
- The project owner confirms academic research use of the warehouse. Record this as **owner-provided authorization**, not independently verified provider evidence. PIT / source clock authentication remains unverified.
- Source knowledge: `EDA_MISSION.md`, `docs/`, `output/pdf/Complete_EDA_Compendium.pdf`, `EDA/Final_Report/Forecasting_Handover.md`, `output/pdf/XAUUSD_Volatility_Baselines_Classroom_Handout.pdf`, and relevant Phase 15.3–20 reports and manifests. If files are missing, note that and continue from existing reliable artifacts.

## Non-negotiable constraints

1. **PostgreSQL is the only empirical market-data source.** Use the existing connection configuration and query interfaces; market tables must remain **read-only**. No external providers, downloaded CSVs, hidden synthetic substitution, or independent market-source fallbacks.
2. Use only the **frozen EWMA(0.94)** forecast rule initially. Reproduce its exact state initialization, horizon aggregation, cutoff, positive-variance handling and units from the verified Phase 15.3 code/protocol. If any detail is ambiguous, fail preflight with an explicit report, not a guessed formula.
3. Build a **separate writable forecast/evaluation ledger** (local transactional SQLite is acceptable as a default if compatible with the repository); never modify warehouse tables. Treat the ledger as append-only for evidentiary records. File reports and manifests are derived artifacts, not a substitute for the durable ledger.
4. **Only genuinely prospective records can be labeled `PROSPECTIVE`.** Every forecast must be durably committed with trusted application/host UTC creation metadata and the selected source-row hash **before** any target outcome rows become visible/available to the evaluation workflow. If historical bars or future labels are already present for the target interval at forecast commitment, classify as `BACKFILL_DIAGNOSTIC` or reject; never silently promote.
5. Historical PIT remains **UNVERIFIED**. Observed warehouse read time does not reconstruct earlier historical availability. Do not claim live tradability, certified PIT, independent model validity or trading profitability.
6. No new feature generation, model family search, model fitting/tuning, changing frozen thresholds, or protected-holdout inspection for this phase.
7. **`EDA_MISSION.md` is the sole shared Markdown agent memory/communication checkpoint**; only the Chief edits it. Agents can create scoped code, tests, artifacts, structured ledger tables, and final research report files. Avoid multiple shared agent diaries.
8. Use timestamped outputs under `reports/figures/YYYY-MM-DD_HH-mm-ss_xauusd_phase21_forward/`; prevent collisions. Include protocol and code hashes, checksums, and reasoned status for every run.

## Orchestration with `$chief-of-staff`

Assign narrow file ownership and execute independent work in parallel where safe:

- **Protocol & Knowledge Agent:** inspect Phase 15.3 EWMA and prior forward contracts, freeze exact h=1/5/20 target semantics, cutoff, model state, forecast units, eligible-data rules, and research boundaries. Define the versioned protocol *before* any forecast.
- **Warehouse Read Agent:** implement/read-review bounded read-only PostgreSQL snapshot fetch, symbols/instrument identifiers, daily ordering, known bar status, source-row fingerprints, max-seen-row watermark, and explicit missing/duplicate/date-gap handling. No raw market rows in logs.
- **Ledger Agent:** design an atomic durable append-only forecast record and tamper-evident chain/manifest; enforce uniqueness, idempotency and origin immutability.
- **Forecast Agent:** call the frozen EWMA baseline, write a candidate forecast and commit its evidence **before outcome querying**; fail closed on wrong origin, stale snapshot, mismatched protocol, invalid variance or unavailable source information.
- **Maturity & Scoring Agent:** distinguish pending/eligible/scored/invalid records; independently match next 1/5/20 **observed bars** after origin (not calendar days), enforce data arrival and observation-completeness rules, and compute realized variance and QLIKE only on matured targets with a preserved scoring convention.
- **Adversarial Test & Integration Agent:** challenge temporal ordering, ledger replay, double commits, source mutation, wrong timezones, missing observations, future-label injection, duplicate timestamps and crash recovery; run suitable full regression tests and verify artifacts.

Chief integrates, resolves dependencies, prevents two agents writing same files, and updates the one memory document with evidence and next actions.

## Execution stages and gates

### Stage 0 — Preflight & frozen protocol

Inspect existing code, latest `EDA_MISSION.md`, Phase 15.3 reproducibility manifest, Phase 20 stop decision, PostgreSQL contracts and current tests. Describe what is implemented versus scaffolded. Freeze a **versioned protocol** specifying exact EWMA recursion, initialization, after-close convention, forecast horizon aggregation, floor policy, model parameters, UTC timestamp convention, data snapshot and source identity, and forecast origin.

**Gate:** independently reproduce EWMA on deterministic synthetic fixtures against the frozen reference. Do not accidentally change Phase 15.3 computation or re-evaluate historical data for model selection.

### Stage 1 — Minimal durable forecast ledger

Each ledger entry should carry at least:

- `forecast_id`, schema/protocol version, `created_at_utc` (captured at durable commit), optional clock-source diagnostic;
- source=`postgresql`, instrument, frequency, warehouse snapshot/watermark, latest observed origin label, observed read time, eligible row count and hashed input provenance;
- model ID `ewma_lambda_0_94`, code/config hashes, model-state hash, horizon, target definition and forecast variance (strictly positive finite);
- expected **next observed-bar count**, origin cutoff assumption, classification (`PROSPECTIVE`, `BACKFILL_DIAGNOSTIC`, `SYNTHETIC_TEST`), immutable evidence hash and chain predecessor;
- evaluation status in separate **append-only events** (`PENDING`, `MATURED`, `SCORED`, `INVALIDATED`), scoring time, target provenance and reason codes.

Use atomic transactions, an idempotency key covering model/protocol/instrument/origin/horizon/source snapshot, uniqueness constraints and restart-safe recovery. Reject contradictory writes and changes to committed forecast values. Avoid calling a hash chain an external trusted timestamp; state its limitations. Do not log credentials, raw rows or private connection strings.

**Gate:** a retry is idempotent, never creates a new prediction after learning the outcome, and never overwrites a committed one.

### Stage 2 — Forecast commitment

Before calculating any outcome target, read only rows **available in PostgreSQL at that execution time**, establish the current observed origin and row watermark, compute EWMA and commit h=1/5/20 forecasts in an atomic batch, with a frozen forecast snapshot and deterministic computation. If the warehouse already holds subsequent observations for an origin, prohibit prospective classification. Prefer an origin at the genuinely latest completed observed bar; if completion cannot be established, mark an assumption and do not claim confirmed completed-bar knowledge.

**Gate:** audit proves no query or helper reads outcomes for that forecast before the ledger commit. A full historical replay is `BACKFILL_DIAGNOSTIC`, not prospective evidence.

### Stage 3 — Outcome maturity and delayed scoring

On a **later invocation** (no implicit background scheduler is required), read new bars from PostgreSQL. For each pending forecast, require at least `h` subsequent eligible observed XAUUSD closes **and a post-commit observation/ingestion record** for newly seen rows. Avoid accepting rows preexisting at commit even if current access times appear later. Do not infer business-day counts from calendar dates. Detect changed/revised OHLC rows or reordered origins; invalidate or quarantine under the frozen policy, never quietly recompute prior predictions.

For h observations, calculate the target exactly as Phase 15.3 defined: cumulative sum of the next h squared close-to-close log returns, using frozen units and positivity/numerical policies. Compute QLIKE only once outcome is eligible, and preserve original event and scoring hashes. Separate missing observation (`PENDING`), bad data (`INVALIDATED`), and valid completed outcomes (`SCORED`).

**Gate:** forecasts are never scored early; a retry does not duplicate scoring or recompute a new model forecast.

### Stage 4 — Forward evaluation protocol

Show the status of pending and matured forecasts by horizon, the distribution of QLIKE losses and source/timing caveats. Do **not** claim comparative superiority from a single model; no paired model comparisons until genuinely concurrent prospectively committed comparator forecasts exist. With few matured records, report descriptive summaries only; do not fabricate confidence intervals, accuracy claims, or trading metrics. Overlapping horizons are serially dependent.

**Gate:** model performance metrics are clearly separated into historical development, synthetic tests, and genuine post-commit observations. Under the unverified-feed assumption, even a prospective ledger is not authenticated PIT proof.

### Stage 5 — CLI and automation readiness

Expose inspectable CLI entry points with operations conceptually equivalent to:

- `preflight` (no empirical model fit),
- `forecast` (commit new frozen forecasts),
- `status` (read ledger only),
- `mature` (detect eligible future observations and append evaluation events),
- `audit` (validate chain, protocol, source digests and manifests).

Inspect existing repository CLI style; choose actual module names/flags based on the codebase and document exact commands. Support `--dry-run` and synthetic fixture execution without mixing classifications. A scheduler/daemon, API endpoint, broker and trading engine are **out of scope**. Do not promise autonomous background operation; the CLI may be invoked manually or by an external orchestrator later.

### Stage 6 — Verification, output and decision

- Unit and adversarial tests for lookahead, immutable forecasts, source watermark, midnight/timezones, late/revised data, overlapping h=5/20 targets, missing observations, crashes, retries, duplicate origin and hash-chain tampering.
- Full repository tests if safe under existing test harness. If tests might contact unauthorized external providers or mutate persistent data, isolate those cases, disclose omissions and run all safe tests; do not claim full suite passed without running it.
- Deterministic synthetic replay, independent target/QLIKE reference implementation, fixed-seed/deterministic output where expected, `py_compile` or package syntax checks, `git diff --check`, SHA-256 manifest verification.
- Save a human-readable Phase 21 report in `EDA/Final_Report/` and all structured plots/metrics/manifests in the timestamped run directory.
- No accidental changes to historical Phase 15.3–20 files, research cutoffs or protected holdouts.

## Research decision contract

Return **exactly one**:

- `FORWARD_LEDGER_READY_PENDING_NEW_OBSERVATIONS` — implementation and tests pass but no genuine matured forecasts yet;
- `FORWARD_EVALUATION_RECORDED_EXPLORATORY` — actual post-commit warehouse observations matured and were evaluated; explicitly retain unverified historical PIT;
- `FIX_FORECAST_OR_ALIGNMENT_BUG` — temporal, formula, ledger or row-match failure detected;
- `BLOCKED_OPERATIONAL_PRECONDITION` — necessary warehouse access, transaction-safe ledger persistence, origin completeness, clock or protocol specification is unavailable.

Do not interpret lack of new observations as engineering failure, and do not require a commercial source-rights re-audit solely because the project uses owner-authorized academic PostgreSQL data. Do not waive data access controls or invent independently verified permissions.

## Acceptance criteria

1. Only PostgreSQL supplies empirical market observations and is never modified.
2. EWMA(0.94) is frozen, common h=1/5/20 forecast semantics are validated on independent synthetic fixtures, and source assumptions are documented.
3. New forecasts are **atomically persisted before** target data may be accessed; historical replays cannot be relabeled prospective.
4. Ledger is durable, append-only, idempotent, auditable, and safe across process restarts.
5. Maturity/scoring waits for genuinely later observed bars, preserves original predictions, and uses the frozen QLIKE formula and target units.
6. All applicable adversarial and repository tests pass, or clearly documented safe-test exclusions remain.
7. Timestamped run and manifest hashes verify; report includes actual status and exact commands.
8. `EDA_MISSION.md` is the **only shared Markdown memory** and records decisions and handoff.
9. No new feature evolution, hyperparameter optimization, unverifiable forward success claim, or live-trading implementation is introduced.

**Start by reading the repository and checkpoint, delegating code ownership, and executing the implementation. Do not stop at a plan.**
