# CODEX MASTER GOAL — Phase 4–8: Verified Data → Feature Engineering → Model-Ready Quant Research

> **Execution prompt for Codex with `$chief-of-staff`**  
> Repository root is the working directory. **Implement, test, and document actual code**; do not stop at a design document.  
> **Research target:** XAUUSD daily market data, extensible to multi-asset, macro, and COT.  
> **Canonical agent memory and coordination file:** `EDA_MISSION.md` **ONLY**.

## 0. Starting point: preserve verified Phase 3 outcomes

Existing implementation in `src/quant/eda/` provides timestamped EDA runs; provenance and PIT fail-closed gates (`provenance_contract.py`, `pit_features.py`); precommitted forward holdout lifecycle (`forward.py`, `pipeline.py`, `cli.py`); feature catalog, source/PIT audits, checksummed manifests; and synthetic one-time scoring tests.

Known evidence as of 2026-11-06:

- XAUUSD: **2,581 cleaned daily observations through 2026-11-04**.
- **29 candidate features × 3 horizons (h=1/5/20) = 87 hypotheses** screened; **zero selected**; minimum joint Holm-adjusted p-value **0.4003**.
- Heavy tails and changing volatility are **descriptive**, not proven alpha.
- **93 EDA tests, 127 repository tests passing** at end of Phase 3 (baseline, not a guarantee of current state).
- Market feed identity, bar-completion/availability clocks remain **UNVERIFIED**; PIT audit **BLOCKED**.
- No untouched XAUUSD holdout. An internally inspected later segment **cannot be reused as untouched holdout**.
- Macro and COT historical release, revision, and availability timestamps are unavailable; **exclude from predictive training**.
- One-time holdout flow has been tested on synthetic fixtures only; **no real holdout has been collected or scored**.

**Do not rewrite these facts as success.** Never invent provider authentication, datasets, holdout results, selected features, model skill, Sharpe, or trading profitability. Do not lower an integrity threshold to force a GO.

## 1. Ultimate mission

Build a **reproducible, causal-time-safe quant research pipeline** that:

1. Collects and authenticates market-data provenance when evidence is available.
2. Produces PIT-safe feature matrices with explicit availability timestamps, mathematical definitions, lineage, unit tests, and versioning.
3. Benchmarks feature families with statistically disciplined, purged chronological validation.
4. Exports frozen **model-ready** data contracts and train/validation/test split definitions.
5. Implements baseline model training and evaluation code that can run on **synthetic and explicitly exploratory/dev data**, without pretending the production training gate is open.
6. Gates any **validated model-training claim or trading-readiness claim** behind authenticated PIT data and a truly untouched prospective holdout.

**Important distinction:** "model-ready engineering artifact" means schema/loader/features/training interface/tested pipeline exist. "approved data for validated training" requires data provenance and PIT gate. "Trading ready" requires much more: genuine untouched evaluation, robust costs, execution feasibility, stability, and independent approval. These are separate states.

## 2. Agent orchestration and strict single-file memory protocol

Invoke `$chief-of-staff` to act as **sole orchestrator and sole writer** of `EDA_MISSION.md`.

Create parallel specialist subagents where task independence permits:

| Agent | Responsibility | Ownership boundary |
|---|---|---|
| A — Source & Clock | Feed adapters, provenance, PIT source contracts | `src/quant/eda/acquisition/`, source interfaces |
| B — Feature Engineering | Causal transforms, catalog, feature tests | `src/quant/eda/features/` |
| C — Statistical Validation | Purged splits, feature screening, multiple testing, robustness | `src/quant/eda/validation/` |
| D — Dataset & Model API | Frozen dataset format, benchmark training/evaluation | `src/quant/eda/datasets/`, `src/quant/models/` |
| E — Integration & QA | CLI integration, regression/performance tests, manifests, documentation | cross-cutting integration (coordinate before edits) |

Requirements:

- **Only chief-of-staff edits `EDA_MISSION.md`.** Subagents send short structured summaries to the chief-of-staff using native agent messages; no other `.md` or scratch files for inter-agent communication, task plans, or memory.
- Do **not** create `TASKS.md`, `PLAN.md`, `STATUS.md`, `AGENT_MEMORY.md`, or agent-specific journals. Existing research `docs/` and PDF are reference material and can remain untouched; repository user-facing technical documentation may be updated only if essential, but **not used as agent memory**.
- No overlapping file ownership in parallel. Each agent reports: changed paths, tests, evidence, blockers, decision requested.
- Chief-of-staff merges work, resolves interfaces, runs integration tests, and writes a short compacted checkpoint in `EDA_MISSION.md` after each phase.
- On context reset/restart: read `EDA_MISSION.md` first; inspect repository for ground truth, reconcile differences, resume next unblocked task.
- Keep the mission file concise but auditable using the following sections: `Mission`, `Verified baseline`, `Phase gate ledger`, `Agent assignments`, `Decisions`, `Artifacts & commands`, `Evidence/metrics`, `Blockers`, `Next actions`, `Handoff checkpoint`.
- Limit work to local, permitted tools and documented data access. **Do not purchase subscriptions, expose secrets, send credentials, or claim paid vendor access.** If external dependencies are blocked, implement adapter contracts, fixtures, and truthful blocked statuses.

## 3. Source of truth and constraints

Read first:

1. `EDA_MISSION.md` and source/tests in `src/quant/eda/`.
2. `output/pdf/Complete_EDA_Compendium.pdf`.
3. `docs/` (knowledge, research notes, interfaces, constraints).
4. Existing CLI usage, dataset storage and repository conventions.

Treat knowledge documents as theoretical references, **not validation of live data feeds**. Preserve existing Phase 3 semantics and pass all pre-existing tests. Prefer incremental refactoring to a destructive rewrite.

### Directory conventions

```text
src/quant/eda/
  acquisition/        # source adapters, clocks, provenance, reconciliation
  features/           # causal feature definitions, registry, transforms
  validation/         # chronological splits, purging, feature testing
  datasets/           # schema, PIT joins, dataset build, immutable exports
  provenance_contract.py
  pit_features.py
  forward.py
  pipeline.py
  cli.py
src/quant/models/     # small baseline training/evaluation interfaces
reports/figures/
  YYYY-MM-DD_HH-mm-ss/ # unique run-specific plots, diagnostics, manifest
EDA_MISSION.md        # only shared memory / coordination Markdown
```

Keep existing module paths backward compatible when possible. Do not add modules unless there is a real need; adapt to actual repository layout and conventions.

For each run, create a **collision-safe timestamped** output directory, e.g. `reports/figures/2026-11-06_14-30-05/`, with a suffix/unique run ID if needed. Never overwrite an earlier run. Save plots, machine-readable metrics, feature catalog snapshot, source/PIT audit, config, hashes, input fingerprints, warnings, run status and checksummed `manifest.json`. Use a documented timezone consistently (UTC recommended in metadata). Atomic-write outputs where practical. No arbitrary figure values or charts based on fabricated market data.

## 4. Phases, gates, and execution strategy

**Parallelize independent engineering work**, but respect these gates. Continue to next phase's **engineering-only/synthetic tasks** when external validation is blocked; never mark dependent real-data results as passed.

### Phase 4 — Acquisition contracts and authenticated provenance

Implement:

- Source adapter interface for historical/live bars with feed/vendor ID, symbol/instrument spec, price basis, bar interval, sessions/calendars, exchange/vendor time, timezone and UTC normalization, DST behavior, bar start/end, completion status, source issue/revision/version, and request metadata.
- Source evidence object distinguishing `VERIFIED`, `UNVERIFIED`, `MISSING`, `CONFLICTED`; evidence origins must be auditable. **Config strings or ordinary provider responses are not vendor authentication by themselves.**
- Explicit `event_time`, `bar_end_time`, `published_at` (if applicable), `available_at`, `ingested_at`, and `as_of` handling with missingness preserved; do not fabricate timestamps from date labels.
- Fail-closed acceptance if bar is incomplete, availability missing/late, feed ambiguous, timestamp inconsistent, or clock evidence insufficient.
- Idempotent append-only prospective collection ledger with immutable checksums, duplication/gap detection, timezone/DST regression cases, and no lookahead repair.
- Optional cross-feed reconciliation **for diagnostics only**: differing feeds/instruments are not automatically interchangeable or a same-feed holdout.

**P4 PASS:** authenticated source & valid clocks on the target dataset, with reproducible evidence and tests.  
**P4 BLOCKED:** no authentic source clocks: keep source `UNVERIFIED` and PIT `BLOCKED`; continue other work using synthetic fixtures.

### Phase 5 — PIT-safe feature engineering platform

Implement feature registry and dependency-aware, causal transforms. Each feature must declare:

- `feature_id`, semantic version, mathematical formula, required inputs, sampling frequency, units, lookback window, minimum history, fill policy, lag/offset, transformation fit period, computation time, **earliest availability rule**, applicable markets/sessions, PIT assumptions and lineage.
- Reject negative lags, centered rolling windows, future joins, incorrect resampling and any feature with `available_at > decision_time`.
- All rolling statistics use trailing windows; features requiring full-session/bar completion can be used only after authenticated completion+availability.
- Fit scalers/imputers/outlier cutoffs **only on each training fold**, then transform later periods; never fit these globally.
- Handle missingness without forward-filling across unknown announcements/market closures unless justified and time-safe.

Feature families to implement **as candidates, not assumed signals**:

1. **Returns/Trend:** lagged log/simple returns, trailing cumulative returns, EMA/SMA gaps, time-safe momentum.
2. **Volatility/Tails:** realized volatility, EWMA volatility, range-based volatility only if authentic OHLC are present, trailing drawdowns, downside semivariance, rolling skew/kurtosis, tail quantiles (adequate sample-size checks).
3. **Mean Reversion/Serial Dependence:** trailing z-score, lag-1 autocorrelation, deviation from rolling baseline, variance ratio (correctly lagged).
4. **Market Structure/Calendar:** observed session patterns, gaps, seasonality indicators; calendar relations are descriptive until session/source alignment is verified.
5. **Cross-Asset:** lagged, aligned price/return/spread/correlation features only if decision-time availability and asset calendars are both verified.
6. **Macro/COT:** design PIT vintage/period-release joins but **do not enable predictive features** without historical first-release time, available time, revisions and source evidence.
7. **Regime descriptors:** trailing volatility/trend states; any learned clustering/HMM must be fit only inside training folds, with no hindsight regime labels.

Produce a machine-readable versioned feature catalog with `eligible_for_predictive_screening`, `eligibility_reason`, and `availability_evidence`. Add unit tests with tiny hand-calculated examples, future-value perturbation tests, shifted timestamp tests, edge cases (holidays, missing bars, DST, zero denominators, short windows) and explicit causal-invariance checks.

**P5 ENGINEERING PASS:** all definitions, tests, lineage, availability checks, registry/export function.  
**P5 DATA GO:** only feature columns whose full dependency chain passes P4 and PIT checks may enter authenticated predictive evaluation.

### Phase 6 — Feature evaluation and selection discipline

Implement a reproducible feature research protocol:

- Define prediction targets and horizons (e.g. h=1/5/20) with unambiguous time ranges; never use forward target values as features.
- Chronological walk-forward or expanding-window evaluation with purging and embargo **derived from target overlap and decision timing**; avoid random split and leakage-prone cross-validation.
- Freeze the screening family and hypothesis count in advance; preserve all trials including failures and changes, not just winners.
- Compare features against realistic naive baselines (zero return, persistence as appropriate), randomized/shifted negative controls, and conditional regimes.
- Report effect size, uncertainty intervals, significance with Holm/FDR as appropriate, coverage, missingness, turnover, feature correlation/redundancy, temporal stability, and robustness to plausible costs/latency.
- Nested selection when tuning feature subsets or hyperparameters; no reusing the final holdout for feature iteration.
- Publish a feature decision table with `REJECTED`, `EXPLORATORY`, `ELIGIBLE_FOR_MODELING`, `BLOCKED_PIT`, `HOLDOUT_NOT_AVAILABLE` and concise rationale.
- **Never select a feature merely because some unadjusted p-value is small**. Zero selected features is a valid outcome.

**P6 ENGINEERING PASS:** evaluation code/tests/reports work on known synthetic examples.  
**P6 EVIDENCE PASS:** any real-data feature selection requires verified PIT availability, a frozen protocol and statistically defensible development/OOS evidence; describe development findings as exploratory.

### Phase 7 — Model-ready dataset and data contracts

Create stable and inspectable export APIs for **X/features, y/targets, sample metadata**, and versioned split definitions:

- Per-row keys: instrument, source/feed ID, decision timestamp, event interval, feature availability cutoff, target horizon/end, label availability timestamp, run/config version.
- Stable feature order/types/dtypes; missingness flags; explicit policies for warmup rows, NA, stale observations, differing asset sessions, and class balance (if classifying).
- Dataset hashes, source fingerprints, registry version, code commit when available, processing config and dependency versions.
- Training preprocessing API fit **only on training folds**, serialized with the model artifact.
- Immutable chronological development splits, purge/embargo, and a separate prospective holdout descriptor that cannot be opened by ordinary exploration commands.
- Assertions that all features were available before the decision and all labels used to fit were available by the relevant training cutoff.
- A clearly labeled **`engineering_demo` / `exploratory_only` export** for synthetic/unverified data, distinguishable from `verified_pit_trainable`.
- A strict `readiness.json` or equivalent machine-readable gate report explaining failed checks and blocking production claims.

**P7 ENGINEERING PASS:** schema, loaders, reproducibility, tests, exploratory export work even if sources blocked.  
**P7 VERIFIED TRAINING GO:** only if P4/P5 timing gates pass on actual data **and** the required untouched evaluation protocol is established. Otherwise explicitly keep `NO-GO` for validated model training and trading claims.

### Phase 8 — Baseline model sandbox (implement now; do not claim alpha)

Implement thin modular baselines under `src/quant/models/`:

- Baselines: constant/zero or persistence where justified; ridge/elastic-net linear model; optional tree-based model if already supported by repository dependencies. Avoid unnecessary deep-learning infrastructure.
- Regression targets (forward return) as the default; optional classification only with an explicitly time-safe label definition and threshold.
- Training CLI reads the P7 contract and refuses normal **validated/production mode** for unverified PIT data. Explicit `--mode engineering-demo` may train only on synthetic fixtures or prominently labeled exploratory data, with outputs stamped **NOT VALIDATED / NOT FOR TRADING**.
- Chronological nested or appropriately separated train/validation splits, with fold-local preprocessing/selection; save seeds/configs, fitted pipeline, metrics, predictions, data manifest linkage, and fold boundaries.
- Metrics: MAE/RMSE, directional accuracy (with prevalence baseline), rank correlation/IC with uncertainty, calibration where applicable; add naïve cost-aware paper portfolio metrics only as illustrative, including costs/slippage/turnover assumptions and warnings.
- Compare to simple baselines; no financial-performance headline without verified OOS, consistent executable timestamps and realistic cost data.
- Provide a "model card" as structured JSON in run outputs, not an additional inter-agent markdown file.

**P8 CODE PASS:** synthetic end-to-end `ingest → causal feature build → PIT gate → chronological split → train baseline → evaluate → figures + checksummed manifest` with negative leakage tests.  
**P8 VERIFIED MODEL PASS:** contingent on the external data and holdout evidence above; otherwise keep code complete and status `RESEARCH_SANDBOX / NO-GO`.

## 5. Untouched forward holdout: inviolable rules

- Do not retrospectively relabel inspected data as untouched.
- Precommit immutable source/feed identity, instrument, as-of cutoff, horizon, target construction, features, model version, scoring code hash, embargo, decision criterion and permitted scoring window **before values are read**.
- Ordinary `--holdout-input` must stay status-only. Preserve Phase 3 one-time unsealing semantics. A failure consumes the attempt. No retries to optimize results.
- Keep prospective holdout values sealed from feature engineering, tuning, exploration and model selection.
- If genuine same-feed, completed, authenticated prospective rows are unavailable, **report BLOCKED**, continue tests/implementation with synthetic fixtures only.
- Never silently substitute data from an alternative vendor, an earlier inspected period, or simulated returns.

## 6. CLI & deliverables

Design CLI commands consistent with existing interface; adapt spelling to repository conventions. Desired capabilities:

```bash
# Examples of intended operations; verify actual CLI syntax before presenting as executable
python -m quant.eda.cli provenance-audit --input <path>
python -m quant.eda.cli features-build --input <path> --mode exploratory
python -m quant.eda.cli feature-screen --input <path> --horizons 1 5 20
python -m quant.eda.cli dataset-build --mode engineering-demo
python -m quant.models.cli train --mode engineering-demo --dataset <path>
python -m quant.eda.cli readiness-status
```

Every actionable command should return non-zero on invalid input; **explicit blocked statuses** should be machine-readable. Default behavior must not weaken the original fail-closed safeguards.

Deliver:

1. Implementation and usable CLI/API.
2. Unit, integration, leakage, synthetic lifecycle, timestamp, and smoke tests.
3. One representative full synthetic/demo pipeline run (if real evidence remains blocked), with timestamped figures and checksummed manifest.
4. Machine-readable PIT audit, feature registry, screening decisions, dataset schema, readiness report, benchmark metrics and warnings.
5. `EDA_MISSION.md` updated with verified work, exact commands, tests, artifacts, unresolved source requirements and **GO/NO-GO** decision.

## 7. Test & acceptance matrix

Must verify:

- Existing 127-test Phase 3 repository baseline still passes, plus new tests; if baseline differs, investigate and report actual counts rather than guessing.
- A missing feed clock or unverified bar completion **blocks** data eligibility.
- Changing a future observation **cannot change earlier feature outputs**.
- Training-fold scaling/imputation/selection never sees held-out future rows.
- Label overlap purging and embargo remove contaminated observations.
- Macro/COT without release vintage timestamps never enter predictive datasets.
- No modification to original forward one-time precommit and unsealing guarantees.
- Same config/input hash produces the same feature values and deterministic model metrics (within declared tolerance).
- A fresh run creates a fresh figure subdirectory and checksummed manifest; identical timestamp collision cannot overwrite.
- CLI reports blocked prerequisites without pretending a valid holdout or validated model exists.

**No pass by test count alone.** Inspect generated artifacts and ensure meaningful negative tests.

## 8. Working instructions and priority order

1. Read current repo and `EDA_MISSION.md`, inspect PDF/docs, run baseline tests; write plan/gates in existing mission file.
2. Chief-of-staff delegates non-conflicting feature, acquisition, validation and model-interface work in parallel.
3. Integrate one narrow vertical slice early: synthetic bars → PIT-safe feature → dataset → baseline model → reproducible outputs.
4. Expand feature families and quality controls; keep source-dependent components blocked as appropriate.
5. Verify actual market evidence separately; do **not** block synthetic engineering progress due to missing vendor access.
6. Run full test suite and inspect manifests/figures. Summarize exact source status, number of tested/selected candidates, synthetic vs real metrics, and readiness.
7. Only chief-of-staff records final checkpoint and next phase in `EDA_MISSION.md`.

Optimize for **correct, incremental, parallel implementation**, not superficial speed or optimistic readiness labels. Work until the implementable scope is complete or truly blocked by external evidence; make blockers explicit and actionable.

## 9. Definition of done and final response format

At end, report:

- **Code:** changes by path, CLI entrypoints, test counts.
- **Artifacts:** latest `reports/figures/<run>/`, manifests, registry, dataset export, model-demo results.
- **Evidence:** exact source provenance and clock verification; no invented claim.
- **Feature outcomes:** number proposed, actually screened, selected; correction method; evidence limitations.
- **Gate matrix:** P4 provenance, P5 feature engineering, P6 validation, P7 model-ready engineering, P7 verified training, P8 model demo, real untouched holdout, trading readiness — each `PASS`, `BLOCKED`, or `FAIL` and why.
- **Next external action:** specific vendor metadata / prospective data required to unblock, without asking to weaken gates.

**Final requirement:** If feed and forward holdout are still unverified, a successful implementation must still state: **"Feature engineering and baseline model sandbox complete; verified model training NO-GO; trading claims NO-GO."**
