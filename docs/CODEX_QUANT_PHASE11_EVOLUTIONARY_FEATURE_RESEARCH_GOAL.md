# CODEX MASTER GOAL — PHASE 11
## Evolutionary Feature Engineering, Conditional Research, and Evidence-Driven EDA

> **Execution mode:** Autonomous implementation and bounded research using `$chief-of-staff` orchestration and specialized subagents.
>
> **Single shared operational memory:** `EDA_MISSION.md` — the **only** shared Markdown file for agent coordination, research decisions, progress, status, and session handoff. Other existing project documentation may be **read** as knowledge; do not create parallel status/agent-memory Markdown files.
>
> **Current classification:** `UNVERIFIED_EXPLORATORY_REAL` · `NOT VALIDATED / NOT FOR TRADING`.

## 0. Mission

Continue the existing quant research repository after Phase 10. **Implement and run an evidence-driven evolutionary feature engineering system for XAUUSD** that iteratively proposes, constructs, diagnoses, evaluates, and retains/rejects feature hypotheses, with appropriate time-series and multiple-testing controls. In parallel, investigate whether apparent predictability is conditional on forecast horizon, volatility/trend regimes, or feature interactions. If no robust evidence emerges, proactively dispatch dedicated EDA and literature/knowledge agents to reassess the data, target, market microstructure assumptions, existing docs, and available project data rather than simply adding more models or random features.

**Success means a more reliable and reproducible research system and actionable negative or positive findings, not necessarily a selected feature or trading edge.** Do not optimize for obtaining significance. Do not declare trading readiness.

## 1. Known baseline — do not erase or misrepresent

- Phase 9 real cleaned XAUUSD sandbox: 2,516 exported observations; 14 causal close-derived features from 23-feature registry. Dataset contract v1.6.0; registry v1.4.0.
- Phase 9: on the already-inspected 504-row internal diagnostic segment, Ridge RMSE 0.0150777 vs zero-return baseline 0.0150679 (Ridge slightly worse). It was **not** an untouched holdout.
- Phase 10: no feature selected; Holm-adjusted feature IC did not pass 0.05; maximum absolute feature-pair correlation about 0.945–0.957; training-fold mean slightly outperformed zero at h=1 and h=5; persistence baseline weak at longer horizons. Shuffled-label control did not meet predeclared reproducible-improvement threshold, but this does not prove absence of leakage.
- Phase 10 artifacts: `reports/figures/2026-11-06_11-41-00_xauusd_phase10_exploratory/` with 37 verified artifacts, 21 model cards, experiment ledger, feature report and plots. 238 repository tests passed at that checkpoint.
- Real feed/vendor identity, bar completion and feature-availability clocks, revision/vintage history, licensing, FRED/COT point-in-time data, and prospective untouched same-feed holdout remain unverified or missing. **Verified training = NO-GO. Trading claims = NO-GO.**

Verify actual repository state and references before editing; prior numbers are historical checkpoints, not fresh test claims.

## 2. First actions — `$chief-of-staff`

1. Read `EDA_MISSION.md` in full, reconcile its latest status with this goal, inspect git status, code/tests/CLI and current artifacts. Preserve all historical checkpoints.
2. Read `output/pdf/Complete_EDA_Compendium.pdf`, relevant `docs/**`, existing project notes/configuration, feature catalogs, data contracts, previous run summaries and experiment ledgers **as references**. Inspect available datasets under the repository, recording lineage and limitations. If any source is missing or unreadable, log it and proceed from verifiable sources without inventing citations.
3. Write a concise Phase 11 plan, hypotheses, experimental budget, task ownership, and gates **only to `EDA_MISSION.md`** before running the first experiments.
4. Delegate independent tasks to subagents in parallel where safe. Establish **single-writer ownership** for `EDA_MISSION.md` (chief only), clear source-file ownership, and concise agent returns; no subagent may independently modify shared memory.
5. Implement, run, test, inspect at least representative figures, verify output hashes, and publish a clear final evidence-based result. Do not merely create a design document.

## 3. Subagent roster and task boundaries

The chief may combine roles if resource limited, but should parallelize truly independent work.

| Agent | Primary responsibility | Suggested ownership |
| --- | --- | --- |
| A — Knowledge & Research | Retrieve and critically synthesize `docs/**`, PDF, project data contracts, established features; propose **mechanism-backed** hypotheses with exact source references | Read-only sources; return hypotheses to chief |
| B — Deep EDA & Data Audit | Additional target, temporal, regime, outlier, alignment, drift, missingness, market-hours and negative-control diagnostics | `src/quant/eda/` diagnostic modules + tests |
| C — Feature Evolution | Registry, typed feature specifications, mutation/composition, causal availability checks, redundancy filters, feature provenance | `src/quant/eda/` feature-evolution modules + tests |
| D — Statistical Validation | Nested chronological evaluation, purging, embargo, selection bias, multiple testing, stability and placebo controls | validation modules + tests |
| E — Model & Horizon Research | Small interpretably constrained benchmark families per horizon and regime; fixed baselines and fold-only tuning | `src/quant/models/` + tests |
| Chief — Integration | Dependencies, conflicts, consolidation, release gating, single shared memory, full-suite tests, reproducibility | `EDA_MISSION.md`, CLI glue and final checkpoint |

Agents should not contend for the same source files; chief must assign ownership before parallel edits. Instruct each subagent to return: changed files, precise commands/tests, artifacts, empirical findings, uncertainty, and next experiments. The chief alone logs these in `EDA_MISSION.md`.

## 4. Experimental protocol — freeze before searching

- Declare prediction horizons (h=1/5/20 initially), target equations, decision timestamp, baseline definitions, fold boundaries, purge/embargo assumptions, primary metrics, and stopping criteria **before** a trial batch.
- Freeze existing inspected diagnostic periods as *development only*. Never reclassify them as untouched holdout. Do not score any existing forward holdout without the authorized precommitted one-shot workflow.
- No random cross-validation, shuffling in temporal splits, whole-dataset scalers/imputers/feature selection, or future-leaking labels. Fit every preprocessing step within its training fold and apply causally to validation observations.
- If the real feed time meaning is not verified, label all corresponding results `UNVERIFIED_EXPLORATORY_REAL`. Do not bypass fail-closed `provenance_contract.py`, `pit_features.py`, or the protected forward workflow.
- Maintain an **append-only experiment ledger** recording every candidate and comparison, including failed, null, repeated, and pruned trials; distinguish feature-horizon hypotheses and model/hyperparameter searches. Keep lineage to source data, code revision, seed, transforms, folds, costs, and multiplicity family.
- Apply Holm or other justified family-wise/FDR correction for pre-specified hypothesis families, with explicit accounting of adaptive feature/model/regime search. Treat corrected p-values after adaptive redesign as descriptive unless a fresh independent confirmatory sample is available. Report effect sizes, uncertainty intervals where justified, stability, and baseline deltas—not p-values alone.
- Use negative controls (lag/placebo/shuffled labels with preserved temporal structure where appropriate) as sanity checks only; passing does not prove absence of leakage.
- **Do not auto-select winners on the inspected diagnostic segment.** Research ranking is permitted when clearly exploratory; final selection requires a separately preserved evaluation protocol and eventually genuinely untouched verified data.

## 5. Workstream A — Evolutionary feature engineering

Build a **bounded, traceable evolutionary search**, not an unconstrained genetic algorithm optimizing the same holdout.

### 5.1 Feature specification

Each feature must carry:

- Stable ID and version, human-readable name, formula, type, units, source columns, lookback/lag/window, horizon applicability, fill and missingness policy.
- Decision-time information set and conservative `known_at` / availability rule; dependency lineage down to original source fields; explicit PIT gate status.
- Economic/statistical mechanism, expected directional/conditional relationship, possible failure modes, and evidence source (local doc/PDF/page/section or code/data origin).
- Guardrails: minimum lookback and observations, no future offsets, maximum complexity, bounds on numerical instability, cost estimate, and whether real-data exploratory use is permitted.

No feature may acquire `VERIFIED_PIT` status by editing a flag. For unauthenticated fields, preserve excluded/research-only status. A causal-looking close-derived formula is not proof the close was actually available at the decision time.

### 5.2 Candidate families, only when justified

- Returns, lagged momentum, trend strength/slope, moving-average displacement, breakout and mean-reversion proxies.
- Volatility (realized/rolling/EWMA), downside semivariance, jump/tail proxies, drawdown and recovery, range/volume **only if appropriate fields and point-in-time availability are documented**.
- Distribution shape and robust statistics: rolling quantiles, asymmetry, tail concentration, normalized shocks, robust z-scores.
- Regime-sensitive interactions: lagged volatility × trend, volatility-normalized returns, lagged drawdown × short-term momentum, interactions justified by mechanism.
- Cross-asset or calendar/session features only after source alignment/availability analysis; otherwise **diagnostics only**.
- Macro/COT features remain **excluded from predictive screening** without historical publication/revision/availability evidence.

### 5.3 Evolution operators

Implement typed, deterministic, bounded operators as appropriate:

1. **Seed:** existing registry + vetted hypotheses from docs/EDA.
2. **Mutate:** vary lag, window, normalization, robustification, threshold, smoothing or scale within an explicitly enumerated search space.
3. **Compose:** safe interactions/ratios/differences of causally available parents; guard divide-by-zero and units/semantic incompatibilities.
4. **Prune:** remove exact duplicates, unstable/missing features, high redundancy (using train folds only), invalid known-at dependencies, or excessive computational complexity.
5. **Evaluate:** compare on nested, time-ordered development folds against frozen baselines and parent versions.
6. **Archive:** retain *all* attempted mutations and reasons for rejection; promote only to a **research candidate** tier if predeclared exploratory criteria are met.

Constrain depth and breadth to avoid combinatorial explosion. Start with **at most 3 generations, at most 20 new candidate definitions total, and at most 2 genuinely new interaction families** unless `EDA_MISSION.md` records a justified revised budget **before** further trials. These defaults are resource guards, not statistical guarantees. Deterministic seed and generation-specific ID required. Prefer strong causal hypotheses to exhaustive search.

### 5.4 Evaluation output per candidate

- ID, generation, parent(s), mutation, source rationale, dependency/known-at status.
- Valid sample count and coverage by fold/horizon; train-only correlation cluster and redundancy status.
- IC/rank IC where suitable, directional agreement, rolling/regime stability, bootstrap/confidence notes with time dependence accounted for, and corrected-family multiplicity context.
- Incremental predictive delta over frozen baselines/parent feature set, with uncertainty and failure cases.
- Decision: `REJECTED`, `INCONCLUSIVE`, or `EXPLORATORY_CANDIDATE` (never `VALIDATED` by this phase).

## 6. Workstream B — Deep EDA fallback if features fail

**Trigger:** if a generation yields no credible incremental improvement under predeclared criteria, or is mostly redundant/unstable, the chief must run an EDA/knowledge review before allowing another generation.

Dedicated EDA agent must inspect:

1. **Target diagnostics:** distribution and tail behavior per horizon, signal/noise ratio proxies, effective sample size with overlapping labels, autocorrelation and regime sensitivity, any target misalignment or target-definition defect.
2. **Data diagnostics:** gaps, duplicates, stale prices, aggregation boundaries, timezone/session convention, anomalies, volatility changes, structural breaks, vendor/feed mismatches, row availability and possible leakage paths.
3. **Feature diagnostics:** redundancy clusters, rolling stability, mutual information / conditional dependence estimates (with cautions), conditional IC by *causally known* regime, winsorization/normalization sensitivity and collinearity.
4. **Baselines & task:** zero-return, train-mean, persistence where valid, volatility-scaled targets, alternative predeclared horizons/objectives; assess whether squared-error point prediction is appropriate for this dataset.
5. **Project knowledge:** read exact relevant docs, `output/pdf/Complete_EDA_Compendium.pdf`, historical EDA figures, existing source data and schema; extract testable propositions with traceable file/page/section references. Search only other accessible project knowledge first. Do not claim external references were read if unavailable.

EDA agent returns a **diagnosis table**: observed result → plausible mechanisms → discriminating experiment → expected evidence → limitations. The chief updates `EDA_MISSION.md` and picks at most one or two **pre-registered** next feature families. If findings remain negative, **stop the feature-search loop and report the negative result**; do not continue indefinitely.

## 7. Workstream C — Conditional / regime-aware research

- Use *causally assignable* regimes based solely on lagged, train-window information: e.g., trailing volatility quantile (threshold fit in train only), lagged trend state, lagged drawdown state.
- Avoid full-sample hindsight regime classification, future-smoothed states, globally fitted clustering or ex-post segmentation as model inputs.
- Evaluate separate h=1, 5, 20 models, then optional minimal regime-conditioned interactions; maintain sample counts and effective independence warnings.
- Compare non-regime vs regime-aware baselines under identical folds; quantify incremental value and instability, not only best-fold results.
- Keep model search intentionally modest: linear/regularized baselines first, one or two interpretable nonlinear comparators only if justified. Extra tuning must enter the multiplicity ledger.

## 8. Workstream D — Validation, provenance, and readiness

- Reuse and strengthen existing chronological split, purging/embargo and one-shot precommit logic; never weaken gates for convenience.
- Tests must cover lookahead mutations, future-dated dependencies, rolling-window boundary errors, train/test contamination, folds with overlapping labels, regimes with future-learned thresholds, deterministic candidate generation, duplicate pruning, correction-family accounting, and forbidden real-data status escalation.
- Preserve a forward-only plan for authenticated same-feed acquisition, historical release timing/vintages and licensing evidence. **Do not fabricate vendor evidence or mark the project blocked simply because it cannot be procured programmatically**: continue permissible exploratory and engineering work, record the external dependencies clearly, then stop at the required gate.
- Model/feature cards and summaries always say `UNVERIFIED_EXPLORATORY_REAL`, `NOT VALIDATED / NOT FOR TRADING` for applicable real-data experiments; holdout-related operations stay status-only unless independently authorized and precommitted.

## 9. Implementation and artifact conventions

Use existing architecture; avoid unnecessary renames or large refactors.

```text
src/quant/eda/
    ... existing provenance_contract.py, pit_features.py,
        forward.py, pipeline.py, cli.py, exploratory_run.py ...
    feature_evolution.py         # example; integrate with existing structure
    feature_diagnostics.py       # example
    regime_diagnostics.py        # example

src/quant/models/
    ... existing baselines and benchmarking ...

tests/
    ... feature evolution, PIT guards, walk-forward and regression tests ...

reports/figures/
    YYYY-MM-DD_HH-mm-ss_xauusd_phase11_exploratory/
        manifest.json
        run_summary.json
        experiments/            # machine-readable trials / lineage
        features/               # catalog, candidate decisions, diagnostics
        plots/                  # IC stability, redundancy, regime coverage,
                               # baseline deltas, evolution progress
        models/                 # research-only model cards

EDA_MISSION.md                  # ONLY shared agent memory/checkpoint markdown
```

- Figures must be saved under a unique date-time-stamped run directory. Avoid overwriting; collision-safe suffix if needed. Use the project's established timezone and record UTC equivalents in manifests.
- Every retained artifact has size and SHA-256 in a manifest; verify on readback. Include input data hash, git revision, seed, package environment, dataset/registry versions and provenance classification.
- Machine-readable JSON/CSV/Parquet outputs are allowed as **experiment artifacts**, not as alternative agent memory documents. Do not create `AGENT_STATUS.md`, separate agent diaries, or competing README/checkpoint files for coordination.
- Run commands must be reproducible. Prefer a single explicit CLI entry point or extend the existing one; document exact invocation in `EDA_MISSION.md`.

## 10. Stop rules and decision gates

Stop the current search batch and switch to diagnosis when any of these occur:

- No meaningful incremental baseline delta under the frozen exploratory criteria.
- Improvements are confined to one fold/regime, disappear under costs/sensitivity, or require unstable transforms.
- High feature redundancy, too-small effective regime samples, questionable data timestamp/availability, or leakage concerns.
- Trial budget exhausted, repeated diagnostics already inspected, or candidate multiplicity too large to support credible inference.

Never *force* feature selection. Define and report separate statuses:

- `ENGINEERING_COMPLETE`: code, tests and reproducible output checks pass.
- `EXPLORATORY_CANDIDATE`: suggestive, non-confirmatory development result only.
- `INCONCLUSIVE` / `NO_FEATURE_SELECTED`: acceptable scientific outcome.
- `VERIFIED_MODEL_TRAINING`: **NO-GO** unless authenticated PIT and legitimate untouched evaluation evidence meet existing gates.
- `TRADING_CLAIMS`: **NO-GO** until independent validation plus realistic executable cost/latency assumptions are established.

## 11. Acceptance criteria

1. Existing Phase 9/10 functionality and guarded holdout flow remain intact; repository tests pass.
2. A working, deterministic, bounded feature-evolution pipeline is implemented and executed (at least a seed generation plus an evaluated candidate batch when feasible).
3. Feature contracts and PIT lineage are enforced; no unauthorized macro/COT or unverified-source promotion.
4. Horizon-specific, development-only evaluations include baseline deltas, redundancy/IC stability, model/regime diagnostics and explicit multiple-testing ledger.
5. When results disappoint, chief actually delegates an EDA + project-knowledge review, records new causal hypotheses and either runs a justified limited follow-up batch or terminates with a documented null finding.
6. Time-stamped figures, verified manifests/checksums, machine-readable experiment results, and honest research-only cards are produced.
7. `EDA_MISSION.md` reflects actual task ownership, attempted hypotheses, negative findings, test commands/results, outstanding external evidence requirements, final status and restart instructions. Only chief writes it.
8. Final response gives exact executed commands, real vs synthetic classifications, all relevant metrics/baselines, trial counts, artifact paths, evidence gaps, and **unambiguous NO-GO trading/verified-training status**.

## 12. Final instruction to Codex

**Act, do not merely plan.** Inspect repository first; preserve Phase 3–10 evidence. Activate `$chief-of-staff`, parallelize by ownership, predeclare a bounded research search, implement and run evolutionary feature engineering, and use dedicated EDA/knowledge agents as the fallback when feature improvements do not survive development-only checks. Ground every new candidate in market reasoning or evidence from local knowledge. Keep a single shared markdown checkpoint, `EDA_MISSION.md`. Fail closed on unknown availability, do not touch a real untouched holdout, and stop honestly if the data does not support selection.
