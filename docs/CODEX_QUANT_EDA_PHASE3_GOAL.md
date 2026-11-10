# Codex Goal — Phase 3: Data Provenance, Point-in-Time Integrity & Forward Validation

## Invocation

Use `$chief-of-staff` to orchestrate this mission. Inspect the repository and the available chief-of-staff skill instructions before delegating. If the skill is unavailable, use native Codex subagent facilities if supported; otherwise execute independent workstreams sequentially, explicitly recording the limitation. Do not pretend to have spawned agents.

## Mission

Upgrade the existing Quant EDA system from reproducible exploratory screening toward **auditable, point-in-time-correct research data and forward validation**. Do not chase statistical significance or select features without valid evidence. Implement and test working code, not just a proposal.

The existing pipeline lives in `src/quant/eda/`. Preserve its interfaces, run artifacts, and existing tests unless changes are needed and justified. Read `output/pdf/Complete_EDA_Compendium.pdf`, relevant files in `docs/`, existing source code, tests, and `EDA_MISSION.md` before deciding implementation details. Treat the PDF and docs as reference knowledge, not evidence that source clocks are authenticated.

### Established baseline — do not reinterpret as success

- Cleaned XAUUSD daily series: **2,581 observations** through label **2026-11-04**.
- Latest screen: **29 candidate features × 3 horizons = 87 hypotheses**; **zero selected**.
- Lowest joint Holm-adjusted p-value: **0.4003**.
- Existing full repository suite: **86 passing tests** at the last reported run; rerun and report actual current totals.
- Heavy tails and changing volatility are descriptive findings, not deployable signals.
- Macro and COT inputs are excluded from predictive screening without historical availability, publication, and revision metadata.
- Source identity, bar completion and feature availability clocks have not been authenticated.
- There is **no untouched XAUUSD holdout**. An internal later segment was already examined; never relabel it as untouched. A recent unauthenticated TradingView request provided no bars after **2026-11-05** and no authoritative timing metadata.
- Overall **NO-GO** for model-training-readiness and trading/profitability claims. Exploratory engineering tests are allowed but must be explicitly labeled.

## Non-negotiable rules

1. **One Markdown coordination and memory file:** `EDA_MISSION.md` is the *only* agent-created or agent-maintained Markdown for plans, status, handoffs, decisions, lessons, and next actions. Do not create `TASKS.md`, `NOTES.md`, agent logs, or other coordination Markdown. Existing docs and the source compendium are read-only inputs unless explicitly required by the user. The current goal file is an external instruction artifact, not an extra agent memory file.
2. **Single writer:** only the chief-of-staff/coordinator edits `EDA_MISSION.md`. Subagents communicate findings through their completion messages; the coordinator integrates concise verified facts, artifact paths, blockers, and decisions. Avoid concurrent edits to this file.
3. **Source-first, evidence-first:** an unknown timestamp/source field stays `unknown` and blocks any claim of verified PIT readiness. Do not infer publication times, exchange calendars, source identity, or feed timestamps from bar labels.
4. **No data leakage:** no random time splits, future information, unpurged overlapping labels, adjusted series used without documented availability, or transformations fit across validation boundaries.
5. **Holdout firewall:** do not inspect, plot target relationships, tune, choose features, or report exploratory performance against newly acquired untouched holdout data. A holdout that is not genuinely unexamined is diagnostic only. Record a precommitted holdout policy and timestamp before collecting or evaluating it.
6. **No fabricated integrations or success:** if providers lack a real feed API, credentials, metadata, or access, implement interfaces and explicit failing/blocked validations; report the limitation. Never fabricate prices, metadata, holdout dates, or passing tests.
7. **Minimal dependencies / safe execution:** reuse repo stack; do not install packages or change infrastructure unnecessarily. No paid API, destructive actions, or live order execution. Do not leak credentials.
8. **Preserve traceability:** report evidence references, dataset fingerprints, configuration, exact commands, validation output and remaining gaps.

## Repository layout and output rules

- EDA implementation: `src/quant/eda/` (subpackages allowed).
- EDA tests: follow existing repository test conventions, preferably `tests/eda/` or current equivalent.
- Figures: `reports/figures/YYYY-MM-DD_HH-mm-ss/` using the run start timestamp in a clearly documented timezone (prefer UTC, use unique collision suffix or run UUID if necessary). Never overwrite a prior run.
- Within each timestamped run, write figures plus structured artifacts (e.g. `manifest.json`, `source_audit.json`, `pit_audit.json`, `feature_catalog.json`, `validation_metrics.json`) following current repo conventions. Atomic file writes where practical.
- Store output data or forward collections in existing data/artifact locations; do not place large raw datasets into Markdown or commit sensitive or licensed raw content by default.
- `EDA_MISSION.md` points to each run and summarizes outcomes; it is not a substitute for machine-readable manifests.

## Agent workstreams and dependency graph

Have `$chief-of-staff` inspect the skill instructions and repository, then launch **independent** code-owning agents in parallel where supported. Partition file ownership to minimize merge conflicts. Do not parallelize dependent integrations prematurely.

### Agent A — Feed provenance & market-time contract (P0)

- Inventory every XAUUSD feed path and connector, including TradingView, bar schema, timezones, session/calendar assumptions and historical adjustments.
- Specify explicit `source_id`, `instrument_id`, `event_time`, `bar_start`, `bar_end`, `bar_completed_at`, `available_at`, `ingested_at`, clock timezone, raw time encoding, provenance level and missingness. Distinguish observed clocks from inferred estimates.
- Add validation for ambiguous naive datetimes, UTC conversion, DST (e.g. New York), Bangkok, completed vs partial bars, duplicate/reordered bars, stale data and inconsistent session boundaries.
- Preserve the existing TradingView timezone regression fix and extend tests around it.
- Produce a machine-readable source audit and fail-closed PIT readiness verdict with actionable reasons.

### Agent B — PIT-aware join and feature availability (P0/P1)

- Define the decision cutoff for each sample and the earliest time each feature could have been known.
- Implement as-of/PIT-safe joins and lag semantics: for every predictive input, require `available_at <= decision_time`; maintain revision/version information where supported.
- Quarantine any field whose historical availability is unverified. Keep macro/COT predictive features blocked until vintage and release schedules are authoritative, including revisions and holiday delays.
- Ensure rolling features only use past completed bars and fitting (imputation, scaling, transforms, selectors) occurs strictly within training windows.
- Add adversarial synthetic tests: late releases, vintage revisions, delayed feed ingestion, time-zone boundary, incomplete bar and overlapping targets.

### Agent C — Forward collection & holdout firewall (P0)

- Implement or strengthen append-only, provenance-annotated collection for **future completed XAUUSD bars** from a verified source, if the repo has actual access. Do not claim completed bars if they cannot be verified.
- Record collection start time, source, retrieval time, raw response identifier/checksum, bar completion proof, availability and failure reasons.
- Prepare a **precommitted** holdout protocol: start boundary, eligible instrument/feed, target horizons, embargo/purge, minimum effective samples or power rationale, freezing feature/screening rules and one-time evaluation criteria.
- Keep forward holdout sealed from development analysis; provide only safe status/coverage/quality counts prior to unsealing. Internal later data and previously inspected data must remain labeled `diagnostic`.
- If no trusted feed or sufficient completed bars exists, return `BLOCKED` with a precise provider/metadata requirement rather than substitute unverified TradingView results.

### Agent D — Statistical reliability & screening controls (P1)

- Audit existing chronological splits, multi-horizon purging/embargoes, Holm family definition, baseline comparisons and stability checks.
- Keep all current 87 hypotheses as exploratory; do not reset the multiple-testing family or misrepresent the minimum adjusted p-value as significance.
- Add tests for serial dependence, sample sufficiency, data snooping, regime robustness, sensitivity to transaction costs and plausible assumptions, with no claim that illustrated costs represent executable profitability.
- If adding a new candidate hypothesis, register the theory, feature formula, availability requirement, expected sign, target horizon, correction family and evaluation protocol **before** looking at its test result. Prefer reliability fixes over broader feature mining.
- Generate interpretable diagnostics and clear warnings for untestable assumptions.

### Agent E — Integration, CLI, reproducibility & tests (after A–D contracts stabilize)

- Integrate prior agent changes without breaking `src/quant/eda/` public entrypoints or existing outputs.
- Add or extend commands for `audit`, `build-pit`, `screen`, `forward-status` and `run` if appropriate for existing CLI design. CLI operations should be deterministic on frozen inputs.
- Write timestamped artifacts under `reports/figures/`, with a manifest recording input checksums, dataset/time range, source/PIT readiness, config hash, code revision (if accessible), feature definitions, split boundaries, outputs and warnings.
- Run focused tests and full repository tests; report counts and failures truthfully. Add an end-to-end smoke test using synthetic fixture data, clearly marked synthetic.
- Ensure a fail-closed gate: invalid/unknown provenance or missing valid holdout cannot be described as model-/trading-ready.

## Execution order

1. **Discover:** read compendium, docs, `EDA_MISSION.md`, source and tests. Summarize current state, existing contracts and reproducible run commands in the single shared Markdown.
2. **Plan and delegate:** chief-of-staff assigns non-overlapping scopes, dependencies and acceptance conditions. Run A and C in parallel; B can begin on contract design and implement once A's contract is stable; D can audit independently; E integrates last.
3. **Implement:** small, testable increments; no placeholder-only completion. Agents deliver code/tests and evidence to coordinator, not separate Markdown reports.
4. **Verify:** unit + regression + synthetic adversarial + integration tests; rerun existing 86-test baseline where available. Examine schema/manifest consistency, idempotency and timestamp folder isolation.
5. **Report:** coordinator updates `EDA_MISSION.md` with decisions, verified evidence, failures, outstanding blockers, and exact next executable steps. Output a concise summary to the user.

## Acceptance criteria

- [ ] Provenance schema distinguishes authenticated, derived, and unknown timestamps and feed identity.
- [ ] Market timestamp/DST/completed-bar regressions pass, including the prior TradingView fix.
- [ ] PIT join / feature computation rejects look-ahead, revisions leakage and unavailable macro/COT values.
- [ ] Forward-only collection and holdout policy are implemented or honestly marked blocked; no previously inspected observations are reclassified as untouched.
- [ ] Screen remains exploratory and multiple-testing-aware, with no forced feature selection.
- [ ] Each run gets a unique timestamped figures directory, machine-readable audits and checksummed manifest.
- [ ] Existing EDA and full repo tests are rerun, with actual pass/fail counts in `EDA_MISSION.md`.
- [ ] Exactly one Markdown memory/coordination document is maintained by agents: `EDA_MISSION.md`.
- [ ] Readiness gate is **NO-GO** unless authenticated clocks, valid PIT checks, a genuine untouched holdout, and the precommitted validation protocol all pass. These are necessary, not sufficient, for trading claims.

## Final response format

Provide: (1) implemented changes and paths, (2) commands/tests actually run with pass/fail counts, (3) timestamped artifact folder, (4) objective readiness gate state, (5) blockers and specific next actions. Do not report speculative profitability, deployed strategies or verified holdout unless substantiated.

**Start now:** invoke `$chief-of-staff`, inspect the repository and `EDA_MISSION.md`, then coordinate implementation with the above constraints.
