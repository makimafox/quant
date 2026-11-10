# Codex Goal — Quant EDA Phase 2: Point-in-Time Integrity, Feature Discovery & Model Readiness

> **Execution instruction:** Activate `$chief-of-staff` as the coordinator for this mission. Work in the existing repository. Implement and validate code, not just a plan. Respect repository instructions and avoid claiming predictive or trading readiness without evidence.

## 1. Mission

Convert the current repeatable financial EDA research pipeline into an **auditable, point-in-time-aware feature research system** capable of producing reliable candidate features for later quant model development. The immediate objective is **research readiness and evidence quality**, not profitable trading claims or forced feature selection.

Keep all EDA production code under **`src/quant/eda/`** (the actual existing project path). Preserve and extend the working pipeline rather than reimplementing it elsewhere.

Primary source material:
- `output/pdf/Complete_EDA_Compendium.pdf`
- `docs/` (the project's existing research knowledge and standards)
- Existing code, tests, artifacts, configuration, and pipeline outputs in the repository

First verify that these sources exist and review the relevant sections. Cite exact local paths and, where practical, page/section references in the shared mission file. Treat external research as supplemental, not a substitute for these sources. Do not assume missing provenance metadata is available.

## 2. Current Baseline (do not overstate)

According to the previous EDA execution report:
- `src/quant/eda/` audits market, macro, and COT datasets, builds lagged feature candidates, runs chronological splits with label purging, and outputs charts, diagnostics, manifests, and a development-fit dataset.
- Heavy tails, volatility clustering, and changing volatility periods were observed; weekday/month breakdowns and cross-asset correlations are **descriptive**.
- Preliminary candidate signals did not pass selection after baseline comparison and multiple-testing adjustment. **Selected features = 0**.
- Macro and COT predictors were excluded from predictive screening due to missing historical release/revision availability.
- A TradingView naive-local-as-UTC timestamp bug was fixed; regression tests cover New York, Bangkok, and UTC.
- Historical feed identity, bar completion time, and feature availability remain incompletely authenticated.
- There is **no untouched XAUUSD holdout**. The inspected internal later segment is *diagnostic only*.
- Previously reported tests: 23 EDA tests and 50 full-repository tests passing. Re-run tests; these numbers are historical, not current guarantees.

**Initial state: NO-GO for live trading and NO-GO for claims of model readiness.** Never convert this status to GO merely because tests pass or in-sample metrics improve.

## 3. Non-negotiable Working Rules

1. **One Markdown file only for cross-agent communication, durable memory, decisions, and progress: `EDA_MISSION.md` at repository root.** Do not create additional agent notes, plans, handoff Markdown, status Markdown, or agent-specific memory files. Other existing `docs/` Markdown files are *read-only knowledge sources*, not collaboration surfaces. Source code, config, tests, plots, machine-readable manifests, and datasets are allowed as implementation artifacts.
2. **Single writer:** Only the `$chief-of-staff` coordinator edits `EDA_MISSION.md`; subagents report through their returned messages. No parallel writes to this file.
3. Every agent must read the most recent `EDA_MISSION.md` and relevant repository code before starting. At handoff / compaction / restart, reload it first. Keep it concise and fact-based, with links to artifacts and exact test commands.
4. Execute independent tasks in parallel; serialize dependent work. Give subagents non-overlapping file ownership to avoid merge conflicts. Do not spawn redundant agents or duplicate research.
5. Make the smallest viable changes. Prefer existing libraries and workflows. Do not upgrade dependencies or install new packages unless justified and compatible with repository policies. Do not perform destructive actions or access paid APIs without explicit authorization.
6. Prevent leakage: preserve chronological order, respect publication/availability delays, shift features to the earliest tradable decision time, purge overlapping label horizons, and apply embargo where justified. **Never relabel unavailable historical data as point-in-time verified.**
7. No fabricated statistics, unavailable holdout, trades, cost models, feed credentials, tests, or citations. If a gate cannot be met, record `BLOCKED` / `UNVERIFIED` and the precise missing evidence.
8. Keep output deterministic where feasible: fixed seeds, frozen config, input hashes or fingerprints, source versions, cutoff times, and complete run manifests.

## 4. Required Repository Layout

Use the existing package layout and adapt names to match real code; do not generate placeholder modules unnecessarily.

```text
src/
  quant/
    eda/                   # ALL EDA and feature-research pipeline implementation
      ...                  # extend existing modules for provenance, PIT joins,
                           # validation, feature screening and reporting
reports/
  figures/
    YYYY-MM-DD_HH-mm-ss/   # one new subfolder per run (timezone captured in manifest)
      ...png               # diagnostic plots for that run
      manifest.json        # input/output fingerprints, settings and provenance flags
      ...                  # optional machine-readable diagnostics
EDA_MISSION.md             # ONLY collaboration / memory Markdown
```

- Store figures under `reports/figures/<run_timestamp>/`. Use `YYYY-MM-DD_HH-mm-ss` as requested; if a collision occurs, append an unambiguous suffix rather than overwrite. Timestamp must be timezone-aware; capture timezone and full ISO timestamp in the manifest.
- Avoid mixing charts from different executions. Save all plots using a noninteractive/headless renderer; close figures after saving.
- Put intermediate/model-ready datasets where current repository conventions specify; reference their paths and checksums in the run manifest. Do **not** treat an output folder's existence as proof of validity.
- Do not move the package to `src/eda/`: `src/quant/eda/` is the authoritative existing location.

## 5. Workstreams & Subagent Delegation

`$chief-of-staff` should inspect the codebase, identify interfaces/dependencies, then assign bounded tasks with explicit files, deliverables, validation criteria, and no shared write ownership.

### Agent A — Provenance & Timestamp Audit (highest priority)

- Trace each dataset/connector (especially TradingView, macro, COT): provider, feed/symbol/venue, bar convention, timezone, sampling frequency, revision characteristics, and ingestion path.
- Distinguish `event_time`, `bar_open_time`, `bar_close_time`, `published_at`, `available_at`, `ingested_at`, and `decision_time` where applicable. Represent unknown times as **unknown**, not inferred facts.
- Audit DST transitions, New York/Bangkok/UTC conversions, bar completion and duplicate/partial bars; test relevant edge cases.
- Define source-level provenance statuses, e.g. `VERIFIED`, `PARTIAL`, `UNVERIFIED`, `EXCLUDED`, with evidence links.
- Document what can be established from the feed versus what requires external vendor proof.

**Done when:** provenance checks produce structured diagnostics and automated regression tests; unknown feed/completion/availability status is surfaced, not silently accepted.

### Agent B — Point-in-Time Data Assembly

- Implement or extend **as-of joins** and feature availability gates using only information available at the target decision timestamp.
- Correctly lag market features relative to bar completion and decision point; avoid forward-filled future observations.
- **Exclude macro/COT from predictive screening until actual historical release/revision timestamps and an explicit vintage policy are verified.** They may remain in descriptive reports with visible labels.
- Ensure feature timestamps, decision timestamps, label start/end and split boundaries are explicit and testable.
- Support missingness flags rather than quietly imputing inaccessible observations.

**Done when:** synthetic fixtures demonstrate that future releases, revised values, incomplete bars, and other unavailable data cannot enter model inputs.

### Agent C — Statistical Feature Research

Research bounded, interpretable feature families grounded in the PDF/docs and available data:
- Returns, log returns, rolling realized volatility, range-based volatility if OHLC coverage allows.
- Momentum/trend, mean reversion, autocorrelation and rolling quantiles.
- Volatility regime descriptors, drawdown/risk, jump/outlier or distribution-shape proxies.
- Cross-asset relative changes, spreads and rolling dependence **only when source clocks and data availability align**.
- Calendar features as descriptive diagnostics first; promote to predictive candidates only through valid temporal evaluation.
- Macro/COT concepts may be catalogued as **blocked candidates**, not used as verified predictors.

For each candidate, record: formula, inputs, lookback/horizon, timing assumption, expected mechanism, failure modes, missingness, leakage checks and computational cost. Avoid unbounded feature proliferation.

**Done when:** candidate features have machine-readable metadata and targeted unit tests; no signal is called selected before evaluation.

### Agent D — Validation & Multiple-Testing Controls

- Keep a strictly chronological research/evaluation design with purging of overlapping event labels; use embargo where defensible.
- Compare against naive/null/simple baselines; quantify uncertainty, effect size, temporal stability and sensitivity to reasonable costs.
- Correct or control for multiple testing / data snooping, explicitly recording the tested search space.
- Report robust negative findings, sample-size limitations, overlap/dependence, regime sensitivity and failures.
- Distinguish **development**, **internal diagnostic**, and **untouched external/forward holdout** with immutable labels.
- **Never reuse the already inspected later segment as untouched holdout.** If there is insufficient new XAUUSD data, generate an evidence-based collection plan and keep the holdout gate BLOCKED.

**Done when:** reproducible screening output gives pass/fail/uncertain with evidence and no optimistic default selections.

### Agent E — Pipeline Integration, Reporting & Tests

- Integrate the four workstreams into a reliable CLI/library workflow under `src/quant/eda/`.
- Retain existing data quality audit and plotting functionality; strengthen input validation, structured logging, error handling and manifests.
- Produce timestamped figures and machine-readable tables/diagnostics; label exploratory results as such.
- Add tests for timestamp correctness, PIT joins, label purge, blocked-source exclusion, run folder collision, and manifest reproducibility.
- Run EDA tests and the full suite; report actual command, exit code, pass/fail counts and unresolved issues.

**Done when:** a single documented existing CLI entry point can run the pipeline and produces auditably traceable outputs without silently changing source semantics.

## 6. Execution Order & Parallelism

**Stage 0 — Audit:** Chief of Staff checks repository, current pipeline, available data, `Complete_EDA_Compendium.pdf`, `docs/`, existing tests, output layout and known findings. Populate `EDA_MISSION.md` with actual evidence, not assumptions.

**Stage 1 — Parallel:** Agent A audits provenance; Agent C designs candidate feature metadata from currently admissible sources; Agent D specifies validation contracts/tests. Agent E reviews integration/test coverage without modifying files owned by others.

**Stage 2 — Dependency gate:** After A defines time semantics, Agent B implements PIT assembly. Agent C implements admissible features; Agent D wires evaluation against the PIT dataset. Do not screen historically unavailable sources just to keep workers busy.

**Stage 3 — Integration:** Agent E integrates and runs tests. Chief of Staff resolves conflicts, reviews evidence, and confirms figures/manifests and status labels.

**Stage 4 — Final decision:** Chief of Staff writes results, outstanding evidence, and next steps to `EDA_MISSION.md`; reports GO/NO-GO separately for each readiness gate. Do not force a global GO.

For speed: use small independently testable increments, run targeted tests first, avoid repeated heavy full-data EDA during code edits, and execute one full representative run only after core tests pass.

## 7. Acceptance Gates

| Gate | Required proof | Default |
|---|---|---|
| G1: Source provenance | Feed identity and timestamp conventions traceable to evidence | UNVERIFIED |
| G2: PIT correctness | Proven availability rules plus synthetic anti-leakage tests | NO-GO |
| G3: EDA reproducibility | CLI successful; dated figures; complete manifest; repeatable tests | PENDING |
| G4: Candidate research quality | Baseline comparison, chronological validation, multiple testing, stability | EXPLORATORY |
| G5: Untouched holdout | New truly unseen completed XAUUSD observations or independently governed holdout, with no prior inspection | BLOCKED |
| G6: Model training readiness | G1–G4 passing for used sources; clear target/horizon; tested feature timing | NO-GO |
| G7: Trading readiness | G1–G6 plus defensible realistic execution/cost analysis and independent validation | NO-GO |

A candidate may remain **rejected or inconclusive**; zero selected features is an acceptable outcome. `G6` is about integrity of a research training dataset, not proof of model profitability. Do not claim verified holdout from an internal inspected split.

## 8. `EDA_MISSION.md` — Single Shared Memory Contract

If absent, Chief of Staff creates this one file. If present, update it in place and preserve prior decisions. Keep these sections, pruning superseded detail into concise decision records rather than creating extra Markdown:

```markdown
# EDA Mission — Shared Operational Memory

## Mission & hard constraints
- Goal:
- Repo paths:
- Single-writer rule:
- Current global state: NO-GO for trading

## Verified baseline & sources
| Fact | Evidence path / page / test | Confidence |
|---|---|---|

## Agents / ownership / dependencies
| Workstream | Owner | Files | Depends on | Status |
|---|---|---|---|---|

## Readiness gates
| Gate | State | Evidence | Missing proof / next action |
|---|---|---|---|

## Decisions & blockers
| ID | Decision or blocker | Rationale | Evidence | Owner |
|---|---|---|---|---|

## Runs, datasets & figures
| Run ID | Timestamp/timezone | Data cutoff | Manifest | Result |
|---|---|---|---|---|

## Commands & test results
- Command:
- Exit code:
- Passing / failing:
- Known caveats:

## Next actions (priority ordered)
1.

## Last handoff snapshot
- Current branch / commit:
- Completed:
- In progress:
- Exact next step:
```

Subagents must return concise structured results to Chief of Staff: **changed files, evidence paths, tests, blockers, and recommended gate changes**. The coordinator alone reconciles those messages into the shared file. Source artifacts such as `manifest.json` are machine-readable outputs, **not** additional collaboration memories.

## 9. Required Final Deliverables

1. Working, tested code additions in `src/quant/eda/` without breaking existing functionality.
2. Timestamped figure run under `reports/figures/YYYY-MM-DD_HH-mm-ss/` with `manifest.json` and clear diagnostic labels.
3. A structured **source-provenance and PIT eligibility report** for market, macro, and COT data.
4. A machine-readable candidate-feature catalog with formulas, clocks, and admission status.
5. Chronological screening results with honest null/negative findings and multiple-testing accounting.
6. Anti-leakage regression tests and real test results.
7. Updated **`EDA_MISSION.md` only** for long-horizon memory / agent coordination, with explicit GO/NO-GO gates and unresolved evidence.
8. A concise final Codex response describing actual changes, commands run, output locations, blocked gates and the *single next best action*.

## 10. Start Command for Codex

> Use `$chief-of-staff`. First inspect `output/pdf/Complete_EDA_Compendium.pdf`, `docs/`, current `src/quant/eda/`, existing reports and tests. Create or update only `EDA_MISSION.md` for shared coordination. Delegate bounded independent workstreams in parallel and implement this Phase 2 mission inside the existing codebase. Keep figures under timestamped `reports/figures/` run folders. Prioritize authenticated time semantics and PIT exclusion before feature screening. Run targeted and full tests, then report verified evidence and gate decisions. Do not fabricate point-in-time readiness, a fresh XAUUSD holdout, selected features, or trading profitability.
