# Codex Goal — Phase 20: Evidence-Driven Research Reset & New Hypothesis Protocol

> **Execution mode:** Long-horizon, multi-agent, diagnostic-first research planning and bounded implementation.  
> **Orchestrator:** `$chief-of-staff`  
> **Project:** Academic Quant Research / XAUUSD volatility forecasting  
> **Current decision:** `STOP_CURRENT_FEATURE_FAMILY → RESEARCH_RESET`  
> **Empirical source:** Owner-authorized PostgreSQL warehouse **only** (read-only).  
> **Evidence class:** `UNVERIFIED_EXPLORATORY_REAL`; no independent validation or trading claim.

## 1. Mission

Continue the existing Quant research repository from Phase 19.6. **Do not restart the project, do not silently overturn negative results, and do not launch a new feature-search cycle immediately.**

The Phase 19.6 audit found that the previously frozen OHLC gap/range-asymmetry family did not pass its continuation rules on the existing development sample:

- 54 G1 evaluation identities: **30 comparable, 24 `NOT_COMPARABLE` due to constant-vector comparisons**.
- All 30 comparable identities passed coverage and correlation checks, but **none passed every continuation gate**.
- No feature was selected; G2/G3 and outer candidate scoring were not run.
- Pooled loss effects were tail-sensitive; do not convert these diagnostic observations into proof of predictive performance.
- The last reported repository verification was **414 passing tests and one skipped**, with manifest and diff checks passing.

**Phase 20's objective** is to explain where the next *distinct, scientifically justified* research question should come from, assess whether the existing real warehouse data can support it, and produce a **frozen, auditable protocol for a future experiment only if justified**. A defensible `STOP_NO_NEW_EVIDENCE` is a successful outcome.

## 2. Non-negotiable policies

1. **PostgreSQL is the sole empirical data source.** Use the existing repository warehouse connectors and existing read-only credentials. Do not fetch from TradingView, Yahoo, FRED, CFTC, or other network providers; do not substitute CSV files or synthetic observations for empirical results. Synthetic fixtures are allowed for tests only.
2. The owner has affirmed authorization to use the warehouse data for academic ML research. Record it as **owner-provided authorization**, not independently authenticated vendor permission; **do not repeatedly block exploratory work on an external permission/PIT gate**.
3. Keep historical PIT availability **unverified**. Specify after-close timing assumptions, source/session alignment and release-lag limitations. Missing PIT verification must not be rebranded as verified.
4. Do **not** touch protected holdout labels or pretend that already inspected observations are untouched. All existing-sample findings are adaptive development diagnostics.
5. Do **not** change historical frozen thresholds, retroactively promote earlier candidates, relabel old failures, or silently turn protocol development into feature selection.
6. Do **not** run G2/G3 for the rejected Phase 19.2 gap/range family. A new feature family must be supported by new rationale and must be checked against the full prior experiment ledger.
7. Use **`EDA_MISSION.md` as the only shared Markdown communication, decision log and persistent agent memory**. Only `$chief-of-staff` edits that file. Agent-owned code, tests, protocol JSON, figures, and report artifacts are permitted; do not create additional agent-memory Markdown files.
8. Maintain no-live-trading, no-profit-claims, no-independent-validation status throughout.

## 3. First action: inspect the repository, not assumptions

Before creating or modifying code, inspect the actual structure and read:

- `EDA_MISSION.md` (latest checkpoint and prior decisions)
- `EDA/Final_Report/Phase19_6_Failure_Attribution.md`
- Phase 19.5, 19.4, 19.3, 19.2 reports and frozen protocol artifacts, as actually present
- Phase 15.3 fair-cutoff result, `EDA/Final_Report/Forecasting_Handover.md`
- `docs/` and `output/pdf/Complete_EDA_Compendium.pdf`
- Relevant source code in `src/quant/eda/`, `src/quant/models/` and warehouse adapters
- Feature registry, target definitions, experiment ledger, tests and output manifests

Treat filenames in this prompt as suggested discovery paths; verify them. Extract a **source-to-hypothesis map** with exact file/section references and clearly distinguish existing evidence, theoretical conjecture and missing evidence. Avoid recreating utilities already implemented.

## 4. Chief-of-staff delegation and ownership

Delegate independent tasks in parallel where there is no write conflict; cap concurrency according to the actual Codex environment. Each agent submits a concise evidence-backed finding to the Chief, with paths and reproducible checks, without editing `EDA_MISSION.md`.

| Agent | Responsibility | Allowed outputs |
|---|---|---|
| A — Research Historian | Reconstruct Phase 9–19.6 targets, families, sample reuse, protocol revisions and negative results. Flag duplicate proposals. | Structured audit artifacts in the run directory |
| B — Warehouse EDA | Read-only inventory of actual tables/instruments, dates, OHLC quality, frequency, missingness, distribution, regime coverage and temporal assumptions. | Aggregate summaries and figures, no raw row dumps |
| C — Hypothesis Designer | Extract distinct finance/statistics hypotheses from `docs/`, EDA compendium and earlier evidence. Produce mechanisms, causal-time definitions and falsifiers. | Candidate protocol entries, not fitted model scores |
| D — Statistical Protocol Reviewer | Check sample size, effective sample size for overlapping labels, multiplicity, walk-forward design, uncertainty, stopping rules and selection leakage. | Protocol checks/tests |
| E — Adversarial Audit & Integration | Test cutoff alignment, transformed-feature timing, no holdout access, no raw row persistence, reproducibility and manifests. | Focused tests and run artifacts |

The Chief owns the final protocol, conflicts, dependency order, stop/go decision, and sole update to `EDA_MISSION.md`. If a subagent discovers a blocking bug, prioritize repair and regression tests over feature generation.

## 5. Phase 20 stages and deliverables

### Stage 0 — Evidence and continuity freeze

- Capture the current revision, relevant protocol hashes, development data snapshot identity and prior decisions without modifying historical files.
- Preserve Phase 19.6 `STOP_CURRENT_FEATURE_FAMILY` as the canonical outcome for the old family.
- Build an index of already tried targets/features/models and the data segments used. Explicitly tag **adaptive reuse**.
- Identify any currently protected test or holdout partition and prohibit access to its labels.

**Gate 0:** If the research history cannot be reconciled, stop feature proposal execution and report `BLOCKED_RESEARCH_PROVENANCE`; do not fabricate a canonical history.

### Stage 1 — Read-only PostgreSQL capability and EDA audit

- Inventory available real tables and sources, instruments and time spans using bounded read-only queries; do not assume additional instruments actually exist.
- Audit completeness, duplicates, bar/date convention, OHLC validity, constant vectors, outliers, market-session gaps, sample intersections and missingness.
- Audit existing study panel: 2,076 XAUUSD daily observations from 2016-11-06 to 2024-11-19, exclusive 2024-11-20 cutoff **if and only if the warehouse query and frozen snapshot confirm it**.
- Review daily heavy tails, clustering, structural shifts, tail event influence and target distribution for h=1/5/20. Present descriptive outputs, not fitted candidate returns.
- For macro/COT/cross-market families, state the assumed lag/session/availability rule; if timing cannot be bounded credibly, restrict to descriptive diagnostics or mark ineligible for predictive testing.
- Store only aggregate audit and safe visualization outputs; do not persist raw warehouse rows or per-origin predictions in this Phase.

**Gate 1:** Stop claims dependent on unsupported data granularity or alignment (e.g. intraday co-jumps from daily bars).

### Stage 2 — Target and model-purpose reassessment

Consider **separately** whether the existing dataset supports:

- Cumulative forward realized variance (existing primary target)
- Relative or normalized volatility levels
- Tail-risk proxy or exceedance probability
- Regime persistence or transition indicators
- Volatility-of-volatility, conditional shock magnitude or drawdown-related risk

For each, provide:

1. Exact target equation, units, horizon, forecast origin and causal cutoff.
2. Whether the objective overlaps with an already tested target or is materially distinct.
3. Label availability, positivity, balance, number of independent episodes and effective sample size.
4. A non-ML benchmark suitable for the target (EWMA/GARCH for variance, training prevalence or persistence for classification, etc.).
5. Explicit failure criteria and what a null result would imply.

**Do not fit or tune new target models during the target-design stage.** Keep exploratory EDA descriptive and avoid selecting a target by inspecting which one gives the best result on the reused development sample.

### Stage 3 — Hypothesis-family design (not brute-force mutation)

Generate **at most three distinct candidate families for documentation**, not three mandatory experiments. Examples to examine only if not duplicates of past work:

- Volatility-of-volatility or shock persistence with fully lagged history
- Extreme-return/tail-event proxy using daily OHLC (not intraday jump identification)
- Regime-transition persistence under train-only thresholds
- Multiscale or asymmetric volatility dynamics only where mechanically different from earlier OHLC and HAR candidates

For every proposed family, require a compact hypothesis card:

- Economic/statistical mechanism and citations to repository knowledge
- Parent families and explicit novelty relative to Phase 9–19.6
- Formulas, lag indices and information cutoff (no future observations)
- The falsifiable incremental claim against fixed EWMA(0.94) and relevant parent baselines
- Expected failure modes, redundancy/constant-vector conditions, regime dependency
- Effective-sample-size and overlapping-label assumptions
- Research cost and multiplicity budget
- **Proceed / Defer / Reject** recommendation

The Chief must reject mere window/alpha changes or renamed transformations as new families. No requirement to nominate any eligible family.

### Stage 4 — Frozen protocol for one later controlled experiment, only if justified

If one genuinely distinct, feasible, predeclared question survives review, produce a **future-execution protocol** as a machine-readable artifact (JSON/YAML) including:

- Immutable dataset query/snapshot hash and development cutoff
- Fixed target, origin/cutoff, candidate family and formulas
- A strict total budget: **maximum one family, three feature definitions and two model configurations for the next phase** (not Phase 20 training)
- Matching model information sets across Ridge/ElasticNet and suitable baselines
- Chronological nested walk-forward folds, purge and embargo with horizon-overlap verification
- Train-only normalization, imputation, transformations and tuning
- QLIKE for positive cumulative-variance forecasts; another predeclared proper score if using classification or a different target
- Forecast units, positivity floors and independent metric reference implementation
- Multiple-testing adjustment across all attempted candidates/configurations/horizons
- Primary gate relative to baseline; confidence intervals with time dependence; sensitivity to tail observations
- Negative controls, replay rules, immutable attempt ledger, no post-hoc hyperparameter widening
- Explicit requirement for a **new independent evaluation sample before any confirmatory claim**

If nothing meets the novelty/feasibility/validity criteria, **freeze no new empirical search** and return `STOP_NO_NEW_EVIDENCE`.

### Stage 5 — Engineering and independent checks

Implement only necessary audit/protocol-generation utilities, with file ownership:

- Existing `src/quant/eda/` / `src/quant/models/` conventions
- Read-only PostgreSQL connector reuse
- Focused tests for constant vectors, unavailable alignments, expected label horizons, causal lagging, provenance/snapshot mismatches, and independence of test data
- Deterministic protocol-generation checks and stable summary outputs

**Do not train a new model family, tune hyperparameters against real data, score protected holdout, or begin new feature evolution in Phase 20.** A separate Phase 20.1 execution goal can be proposed after the decision.

## 6. Fail-fast and adversarial test requirements

- Reversing or shuffling input chronological order cannot silently change labels or lead to hidden leakage; reject or canonicalize deterministically.
- A feature evaluated at time `t` cannot depend on `t+1` or later; test by perturbing future rows and checking pre-existing feature values.
- All transforms and any regime thresholds are fit on training history, not the full sample.
- A constant or all-missing pair must not be assigned Pearson correlation `1.0`; `NOT_COMPARABLE` remains explicit where needed.
- No non-empirical fixture enters an empirical summary.
- Same inputs and frozen seed must reproduce aggregate tables, protocol hash and plots; only allow expected timestamp/path differences.
- Report if the full suite is unsafe to run; otherwise run `PYTHONPATH=src ./.venv/bin/python -m unittest discover -s tests -v`, focused tests, compile checks and `git diff --check`.
- Do not invent performance improvements or external authorization/PIT evidence.

## 7. Output conventions

Write each run under:

`reports/figures/YYYY-MM-DD_HH-mm-ss_xauusd_phase20_research_reset/`

Retain relevant non-Markdown run artifacts (exact filenames may follow repository conventions):

- `run_summary.json` with stage gates, empirical vs theoretical evidence types and final decision
- `research_history_index.json` documenting prior experiments without overwriting them
- `warehouse_capability.json` with aggregate sample audit only
- `hypothesis_catalog.json` (including rejected/duplicate candidates)
- `target_feasibility.json`
- `next_experiment_protocol.json` **only if approved**
- Figures for data availability and descriptive diagnostics only
- `manifest.json` with SHA-256 and file sizes for retained artifacts

Do not duplicate the shared `EDA_MISSION.md` into run folders. Add a final human-readable phase report in the repository's existing `EDA/Final_Report/` convention if needed; it is a deliverable, **not a second shared agent memory**.

## 8. Research decisions (choose exactly one)

- **`PROTOCOL_READY_FOR_SEPARATE_EXECUTION`** — a demonstrably distinct, feasible, frozen research question is prepared. **No real-data model fitting performed in Phase 20.**
- **`STOP_NO_NEW_EVIDENCE`** — no defensible new information/family available on reused data; stop safely and preserve negative evidence.
- **`FIX_DATA_OR_EVALUATION_BUG`** — a material integrity/alignment defect prevents reliable protocol design; fix it, test it and report what remains affected.
- **`BLOCKED_RESEARCH_PROVENANCE`** — cannot reconcile prior protocol/sample identity; do not proceed until the internal evidence is repaired.

None of these decisions changes `UNVERIFIED_EXPLORATORY_REAL`, proves PIT authenticity, establishes independent validation, or authorizes trading claims.

## 9. Chief-of-staff checkpoints and completion criteria

At stage transitions, update **only** `EDA_MISSION.md` with: current objective, owner/subagent task table, bounded audit scope, evidence paths, tested/rejected hypotheses, remaining budget, blockers, tests, reproducibility checks and the next action. Preserve historical entries.

The Phase is complete when the repository history and data capability have been audited; old and new families are deduplicated; the proposed research question is falsifiable or no-go is documented; protocol output (if any) is frozen and independently checked; all safe tests/manifest checks have been executed and reported; and the Chief has selected exactly one of the four terminal decisions.

## 10. Final instructions to Codex

Begin by inspecting `EDA_MISSION.md`, the actual repository and Phase 19.6 artifacts. Delegate parallel audits through `$chief-of-staff`, gather evidence before code changes, minimize unnecessary edits, and complete the diagnostic-first workflow in this session.

**Success is a trustworthy research decision, not a positive model score. Never resume the rejected feature family merely to force an apparent improvement.**
