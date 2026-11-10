# Codex Master Goal — Phase 13: Verified Data Foundation & Evidence-Driven Research Reset

> **Invocation:** `$chief-of-staff` — orchestrate independent subagents in parallel, integrate and verify their work, and maintain exactly **one shared coordination/memory Markdown file: `EDA_MISSION.md`**.
>
> **Mission:** Build the infrastructure and evidence contracts that will make future XAUUSD feature engineering and model evaluation trustworthy. **Do not resume feature evolution merely to find an apparent win.** Work as far as the repo's available evidence permits; stop cleanly at `BLOCKED_EXTERNAL_EVIDENCE` when external verification is required.

## 0. Ground truth at handoff (do not overwrite history)

- Phase 12 finished `STOP_NO_EVIDENCE`; no feature selected.
- Real provider-labeled XAUUSD exploratory history has not been authenticated for instrument/feed identity, bar completion, availability timing, revisions, or licensing.
- Existing exploratory features and Ridge comparisons did not reliably beat appropriate simple baselines. A favorable h=1 volatility comparison to parent Ridge did **not** beat the training-mean baseline.
- Cross-market sources exist in the project (gold OHLC, silver, DXY, equities, VIX, macro, COT) but historical session alignment and information availability are not verified.
- Macro/COT lack required release/vintage history. No prospective untouched same-feed XAUUSD holdout has been collected or scored.
- Phase 12 run: `reports/figures/2026-11-06_20-09-42_xauusd_phase12_exploratory/`; 272 repository tests passed at that checkpoint. This is a prior report, not proof of the current checkout.
- Classification remains `UNVERIFIED_EXPLORATORY_REAL`; **verified model training NO-GO; trading claims NO-GO**.
- Source of truth for project decisions: `EDA_MISSION.md`. Read it first and preserve Phase 9–12 findings and stop decisions.

## 1. Operating instructions for chief-of-staff

1. Inspect `EDA_MISSION.md`, repository structure, project config, CLI, relevant tests and Phase 9–12 artifacts before modifying code. Verify which paths exist rather than assuming every named file is present.
2. Read available project knowledge first: `output/pdf/Complete_EDA_Compendium.pdf`, `docs/`, existing data/source notes, schemas, connector code, and report manifests. If a path is missing or unreadable, record the gap; do not invent its contents. Apply relevant research methodology from these sources with references to their file paths/sections.
3. Produce a dependency graph, assign non-overlapping file ownership to subagents, and run independent investigations in parallel. Serialize changes to shared interfaces and tests during integration.
4. `EDA_MISSION.md` is the **only Markdown file used for inter-agent messages, running status, decisions, memory, and handoff**. The chief is the **only writer**; subagents return concise structured results to the chief, not direct edits. Other pre-existing Markdown docs are read-only knowledge; do not generate extra coordination `.md` files. Machine-readable code/data artifacts (JSON, CSV, Parquet, plots) are allowed.
5. Keep work long-horizon and restartable: before each major task and after each integration, update the single checkpoint with phase, owners, completed work, verified evidence, blockers, exact commands, paths, checksums, decisions, and next action. Resume from that checkpoint after compaction/restarts.
6. Prefer conservative correctness over apparent progress. Do not silently weaken fail-closed guards or relabel `UNVERIFIED_EXPLORATORY_REAL` as `VERIFIED_PIT`.
7. No paid vendor subscriptions, credential changes, licensing acceptance, or destructive writes without user authorization. Never commit keys or sensitive vendor payloads.

## 2. Outcomes (in priority order)

**P0 — Evidence-backed market source contract**

Implement or extend source evidence schemas and validation to capture:
- Provider and endpoint/feed identifier; vendor-backed documentation or contractual evidence reference; instrument/symbol, venue/OTC convention, quote currency, precision, session calendar, holiday/DST behavior and time zone.
- The difference between event/bar start, bar end, final/completed timestamp, provider published/available timestamp, locally ingested time, and revision/correction time.
- Evidence provenance: URI or local source reference, retrieval time, evidence type, SHA-256, validity interval, coverage interval, issuer, and explicit confidence/status; no user-entered string or unverifiable public label may auto-authenticate a feed.
- Licensing/redistribution constraints in a machine-checkable state where possible; unknown licensing stays unknown and cannot silently become approved.
- Rejection diagnostics when clocks are missing, non-monotonic, contradictory, future-dated, ambiguous across timezone/DST, or when an observation would not yet have been known at decision time.

**P0 — Point-in-time availability and lineage**

Construct a typed, versioned PIT contract for every observation and feature, including `event_time`, `bar_start_time`, `bar_end_time`, `completed_at`, `published_at`, `available_at`, `ingested_at`, optional `revised_at`, evidence link, and feature dependency lineage. Define an explicit *decision time*. Reject features whose required inputs became available after decision time. Treat unavailable historical clocks as `UNKNOWN`, not estimated facts. Include conservative fail-closed outcomes `PASS`, `BLOCKED`, `FAIL`, with reasons and coverage statistics.

**P0 — Prospective same-feed holdout collector**

Extend existing precommit/one-time unseal logic rather than replacing it. Provide an append-only acquisition and evidence ledger, content-addressed raw batches, monotonic ingestion observations, deduplication, conflict and correction policies, and immutable precommit reference. Preserve status-only access from ordinary commands. The collector must not parse holdout labels into the research/model-selection path before authorized one-time evaluation. Keep forward data sealed, report counts/coverage/status only, and never retroactively call already inspected data an untouched holdout. Collection is only trusted if vendor/source and availability proofs satisfy the gate; otherwise store as quarantined exploratory observations without upgrading their status. No speculative live network calls if no authorized credentials/config exist.

**P1 — Cross-asset session & availability alignment**

Inventory existing silver, DXY, equity index, VIX and gold records, frequencies, holiday calendars, price fields, vendor/source metadata and clock coverage. Implement a PIT-safe as-of join which uses `available_at <= decision_time` (plus explicit latency/embargo) and rejects missing/unverified clocks in verified mode. Detect stale values, session mismatches, DST edge cases, duplicated observations, data gaps, and mixed feed semantics. Build an **availability capability matrix** for each source. Do not turn cross-asset data into screened predictors until the required evidence passes.

**P1 — Macro/COT vintage readiness**

Define source contracts for FRED/macroeconomic release timestamps, as-of vintages/revisions, observation periods and timezone; for COT define reference date vs public publication time and revisions. Implement ingestion/adapters or fixture-based contract tests against existing project architecture if documented sources are accessible. Never use final revised values as though they were available historically. If reliable evidence is not available, block predictive features and report exact missing fields and credible acquisition options without fabricating vintage history.

**P1 — Reconciliation and operational reliability**

Create a reconciliation report comparing records across independent sources only when their instrument definitions, units, sessions and timelines are made comparable. Distinguish price mismatches from expected feed/session differences; do not imply agreement proves provenance. Add deterministic idempotent CLI runs, strict schemas, useful error codes, diagnostics, checksummed manifests, and reproducibility checks. Use existing architecture/paths in preference to large rewrites.

## 3. Agent delegation model

| Subagent | Ownership | Output to chief |
|---|---|---|
| **A. Knowledge & Source Scout** | Read PDF, `docs/`, connectors, provider evidence, licensing notes | Evidence inventory, authoritative-vs-unverified classification, missing information, cited local paths |
| **B. Provenance/PIT Contract Engineer** | Contracts, fail-closed rules, timezone and revision tests | Data schema, gate implementation, negative tests |
| **C. Forward Collection Engineer** | Append-only collector, sealed precommit lifecycle, idempotence | Safe collector & tests; no unsealing of real holdout |
| **D. Cross-Asset/Macro Analyst** | Market session matrix, as-of join, macro/COT vintage gap | Capability matrix, alignment tests, hard blocks |
| **E. QA / Adversarial Auditor** | Independent guardrail tests, artifact verification, lifecycle attacks | Findings, threat scenarios, test results |

Chief owns interface contracts, shared checkpoint, conflict resolution, final CLI integration and final status. Assign non-overlapping modules/tests; do not let agents overwrite each other's edits. If agent parallelism is unavailable, follow the same sequence with explicit workstream checkpoints.

## 4. Repository and output conventions

- Primary implementation: `src/quant/eda/`; add small modules under `src/quant/eda/acquisition/` if consistent with existing package design.
- Existing model modules (`src/quant/models/`) should remain unchanged except necessary contract integration; **do not undertake new feature search or tune models during Phase 13**.
- Add targeted automated tests under the project's existing `tests/` layout (inspect conventions before creating folders).
- Put run artifacts under `reports/figures/YYYY-MM-DD_HH-mm-ss_xauusd_phase13_data_foundation/` (timestamp is generated at **run time**, not hardcoded; unique collision handling).
- Keep figures, JSON audit, evidence matrix, quarantine counts, manifest and hash/size checks in the run folder. This is an audit run, not a model-performance report. Do not publish raw sealed holdout rows or labels in figures, logs, stdout, or model artifacts.
- Do not delete/overwrite previous experiment outputs or previous mission history.

## 5. Concrete implementation sequence

### Milestone M0 — Reconnaissance and frozen plan

- Inspect code, existing reports/fixtures/tests, project source providers and documented data sources.
- Write into `EDA_MISSION.md` a frozen Phase 13 plan: evidence gaps, exact modules to change, dependencies, agents, stop conditions and acceptance tests. Record the initial git state.
- Do **not** infer that a test count from the previous phase is current.

### M1 — Data capability inventory and trusted-source evidence

- Inventory source files / tables and describe coverage, format, feed label, PIT clock fields, revisions and license metadata.
- Build a deterministic `source_capability.json` + detailed `missing_evidence.json` with no claims of authentication unless independently supported by accepted evidence.
- Record requested external artifacts: provider statement/contract documentation, instrument conventions, bar completion and historical publication timing, revision policies and rights.

### M2 — Evidence contracts and PIT gate

- Implement versioned contracts and strict validators, preserving backward compatibility where possible. Use explicit unknowns and failure reasons.
- Include property/fixture tests for New York/Bangkok/UTC conversions, DST changes, inclusive/exclusive bar boundaries, publication lag, late revisions, duplicate bars, nonfinal bars, and unavailable information.
- Assert that a CLI flag or manually changing a status field **cannot** upgrade unverified real data.

### M3 — Forward collector and holdout security

- Integrate append-only, sealed, one-time lifecycle with existing forward collector and precommit. Enforce atomicity and crash-recovery behavior.
- Run adversarial synthetic tests for replay, late arrival, correction, tampering, failed attempt consumption, retry rejection and embargo.
- Do not collect, inspect, score, or unseal a protected real holdout during this engineering phase without separately grounded authorization and verified feed evidence.

### M4 — Alignment + macro/COT blockers

- Build capability reports and safe as-of join behavior. In verified mode, unknown availability -> blocked, not default-to-close timestamp.
- For macro/COT, keep vintage-dependent predictors disabled until point-in-time release/revision records exist.
- Include synthetic counterexamples demonstrating would-be leakage and correct rejection.

### M5 — Integration, independent audit and honest status

- Run focused and full repository tests; `git diff --check`; reproduce deterministic artifacts with fixed fixtures/seed.
- Audit output size and SHA-256 checksums; inspect any figures for data integrity and redaction; inspect meaningful run summaries.
- Write final status/evidence/missing-dependency checklist to `EDA_MISSION.md`, including exact commands, tests, observed outcomes, limitations, artifact directory and an unambiguous next authorized action.

## 6. Mandatory safety, research and statistical guardrails

1. Preserve `STOP_NO_EVIDENCE` on Phase 12 research; **do not start G2/G3, mutate more features, try arbitrary horizons, change models to chase lower RMSE, or reinterpret repeatedly inspected diagnostic segments as confirmation**.
2. Maintain strict isolation among synthetic, `UNVERIFIED_EXPLORATORY_REAL`, quarantined prospective records, and future `VERIFIED_PIT` records. Trust labels derive from verified evidence rules, not operator choice.
3. Predictors must be computable solely from evidence-proven inputs available at the decision timestamp; a causal-looking lag is not by itself proof of PIT availability.
4. Preserve protected holdout immutability and the precommit lifecycle. No opportunistic peek via logging, plots, EDA, model selection, retries, or exceptions.
5. Do not claim success based solely on hashes, test counts, deterministic output, EDA visuals, or cross-source agreement; those are engineering checks, not ground truth for temporal authenticity or trading edge.
6. No invented provider claims, vendor attestations, timestamps, vintages, or rights; do not assume historical availability from current API endpoints.
7. If blocked by external authentication or missing prospective observations, **complete all independent engineering tasks**, produce a precise evidence request, and then return `BLOCKED_EXTERNAL_EVIDENCE` without looping indefinitely.

## 7. Acceptance criteria / final decision gates

Engineering completion requires all of the following:
- [ ] Source/evidence contracts and explicit unknown status implemented and tested.
- [ ] PIT gate rejects missing, invalid, or future-known clocks in verified mode.
- [ ] Prospective append-only collection/precommit lifecycle verified with synthetic fixtures and negative tests.
- [ ] Gold and cross-asset capability matrix produced; no unknown-alignment predictor silently included.
- [ ] Macro/COT vintage requirements codified; predictive use blocked without evidence.
- [ ] Deterministic audit CLI + timestamped artifact folder + manifest hashes and sizes verified.
- [ ] Tests and `git diff --check` pass; audit findings resolved or listed.
- [ ] `EDA_MISSION.md` updated by chief with decisions, failed assumptions, remaining external evidence and restart instructions.

**Separate gates that engineering alone cannot satisfy:**

- `VERIFIED_PIT_DATA_GO`: only if authenticated source/feed/instrument identity, completed bars, feature availability/revisions, rights, and clock lineage are actually established.
- `PROSPECTIVE_HOLDOUT_READY`: only if truly new, same-feed observations are accumulated under prior precommit, satisfy required sample/coverage rules, and remain sealed until authorized evaluation.
- `VERIFIED_MODEL_TRAINING_GO`: only after upstream data/PIT and evaluation protocol gates pass. Do not auto-grant it as a side effect of infrastructure work.
- `TRADING_CLAIMS_GO`: never inferred from this Phase 13 effort.

If external requirements are unmet, final output must explicitly say:

> **Phase 13 infrastructure complete (or partially complete with stated failures); `BLOCKED_EXTERNAL_EVIDENCE`; verified model training NO-GO; trading claims NO-GO.**

If implementation fails for an internal reason, report `BLOCKED_ENGINEERING` with exact reproduction steps instead of misclassifying the failure as external.

## 8. Required final response from Codex

Report concisely:
1. Implementation summary with touched modules and CLI commands.
2. Which evidence fields/sources are `PASS`, `BLOCKED`, or `FAIL` — with reasons; never infer verification.
3. Tests run, counts, deterministic repeat and artifacts/manifest verification.
4. What was **not** done (e.g., no new feature selection, no real protected holdout scoring).
5. Current readiness labels and precise external evidence needed to proceed.
6. Location of the **single shared checkpoint** `EDA_MISSION.md` and the new timestamped report directory.

## 9. Start now

Invoke `$chief-of-staff`, read `EDA_MISSION.md` and repository knowledge, audit available data and infrastructure, assign independent workstreams, implement and verify the maximum safe scope, record the final checkpoint, and stop when external evidence is the only remaining dependency. **Do the work rather than merely proposing a plan.**
