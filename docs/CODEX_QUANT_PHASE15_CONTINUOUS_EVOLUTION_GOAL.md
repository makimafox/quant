# Codex Master Goal — Phase 15: Continuous Autonomous Quant Research & Evolution

> **Invocation:** `$chief-of-staff`  
> **Status:** `RESEARCH_ACTIVE` (research workflows only)  
> **Data classification:** `UNVERIFIED_EXPLORATORY_REAL`  
> **Claims:** `NOT VALIDATED / NOT FOR TRADING`  
> **Persistent shared coordination and memory:** `EDA_MISSION.md` **only**

## 0. Mission

Continue the existing quantitative-finance repository beyond Phase 14.1. Operate an **autonomous, multi-agent, long-horizon research program** that continuously improves the *quality of scientific hypotheses, features, targets, and reproducible evaluation*, rather than blindly maximizing a development-set metric.

The previous development series (Phases 9–14.1) produced **no selected features**; Phase 14.1 ended `STOP_NO_EVIDENCE` with 18 configurations, 216 paired comparisons, and 0/54 gates passed. **Do not relabel these negatives as successes or rerun the same search in disguise.** Prior research, including the inspected internal diagnostic segment, is adaptive development evidence.

Primary goal: discover a *new and defensible research question*, with emphasis on **volatility forecasting, risk states, trend persistence, and uncertainty-aware prediction**, while maintaining XAUUSD as a principal example and considering every usable source present in the repository. Do not assume that all features or sources are suitable for predictive use.

**Continuous evolution means:** repeat hypothesis-led research cycles as long as *new information and research budget* justify continuation. It does **not** mean infinite generations, infinitely trying new seeds, or searching until a statistically significant result appears.

## 1. Non-negotiable operating rules

1. Invoke **`$chief-of-staff`** as orchestrator. Use parallel specialist subagents for independent tasks, with explicit file ownership and integration checks. If the skill is absent, report that fact and use the closest available delegation mechanism; do not pretend it ran.
2. Use **`EDA_MISSION.md` as the one and only shared Markdown file** for subagent communication, checkpoints, long-term memory, decision log, backlog, and compact summaries. Only the chief writes to it. Subagents return structured findings to the chief; no separate `AGENTS_NOTES.md`, `PLAN.md`, per-agent diaries, or alternate memory Markdown. Existing `docs/` and PDF are **read-only knowledge inputs**, not new coordination files.
3. Preserve existing runnable code, tests, APIs, manifests, prior results, frozen protocols, and holdout seals. Do not destroy or rewrite historical decisions or raw data.
4. Perform implementation and research in `src/quant/eda/` and `src/quant/models/` as appropriate; add tests under existing test conventions. Save run-specific figures and structured artifacts in `reports/figures/YYYY-MM-DD_HH-mm-ss_<phase>_<mode>/`, with collision-safe suffixes, checksums, parameters, and complete manifests. Do not create markdown research reports as a second communication/memory channel; use JSON/CSV/PNG for machine output and the mission file for prose summaries.
5. Scraped historical market data **may be used for exploratory EDA, feature engineering, and model fitting** without external PIT authentication. Do not require vendor documentation to continue the *research mode*. Maintain explicit unverified timestamp semantics and source limitations. Never promote to `VERIFIED_PIT`, independent validation, or trading readiness by toggling a config, CLI flag, or status string.
6. Continue to prevent **code-level lookahead**: chronological splits, train-only fitting for any transforms, alignment anchored to a stated decision time, no future-derived features, correct label construction, gap/purging/embargo for overlapping horizons, conservative availability assumptions, and lag sensitivity studies. `ingested_at` is not historical `available_at`. Macro/COT revision histories and cross-session availability remain uncertain: either exclude those predictors or use separately flagged explicit research assumptions with stress tests; never call them PIT-safe.
7. Never open, score, tune on, or repeatedly probe a protected holdout. All comparisons on reused development data are **adaptive diagnostics only**. Reproducibility alone is not independent evidence.
8. No live orders, brokerage calls, capital deployment, or claims of trading profitability. No paid services or uncontrolled network acquisition without permission. Respect rate limits, licenses, and project constraints.
9. Favor small, reversible changes with actual tests. Do not silently overwrite prior configurations, artifacts, or data.

## 2. Start with repository reconnaissance

Before writing new features:

- Read `EDA_MISSION.md` **from beginning to latest checkpoint**; preserve Phase 9–14.1 history and failed hypotheses.
- Inspect `output/pdf/Complete_EDA_Compendium.pdf`, `docs/`, repository README/configs, current datasets under `src/quant/data/`, existing EDA/model runners, feature catalogs, target definitions, testing utilities, and recent manifests. If PDF is unavailable or not readable, explicitly record the limitation and continue using available repo evidence.
- Inventory **all actual data** (e.g., gold OHLC, silver, DXY, equity indices, VIX, rates, FRED macro, COT, intraday data if present): schema, frequency, coverage, missingness, source, timestamp semantics, known/assumed publication delay, alignment risks, licenses if known. Never invent sources.
- Make an evidence inventory: what has been tried, what failed, what assumptions are unresolved, and which feature/target families are genuinely novel. Calculate overlap with previously tested hypotheses.
- Audit current experiment/test infrastructure and establish a baseline of passing tests before modifications.

## 3. Agent roles and delegation

The chief should delegate work in parallel only where dependencies allow:

| Agent | Ownership | Output to chief |
|---|---|---|
| Knowledge & Hypothesis | Read PDF, `docs/`, past negative results, formulate causal/economic hypotheses | Hypothesis registry proposals, provenance, falsification conditions |
| Data & EDA | Inventory all actual sources, analyze missingness, distribution, stationarity, regime changes, label noise | Dataset capabilities and research constraints |
| Target & Risk | Design meaningful targets and strong target-specific baselines | Target definitions, horizons, baseline plans |
| Feature Evolution | Implement bounded transformations and family ablations | Feature code, lineage, redundancy diagnostics |
| Model & Evaluation | Fit benchmark models and nested chronological CV | Reproducible comparative metrics and uncertainty |
| Adversarial Audit | Detect leakage, duplicated tests, timing flaws, adaptive overfitting, holdout violations | Independent failure-oriented checklist and tests |

Assign **exclusive code paths** when agents work in parallel. The chief integrates and writes the single checkpoint. Avoid concurrent edits of the same code file and mission file.

## 4. Target redesign before feature expansion

Investigate whether targets other than raw next-period returns are a more sensible match for the data:

1. **Realized-volatility forecasting** at distinct horizons, using backward-looking volatility and appropriate scaling.
2. **Volatility/risk regime classification**, with labels calculated *after* forecast origin but features calculated only *before* it.
3. **Trend persistence or reversal** with clear, non-overlapping event and label definitions.
4. **Return magnitude / tail event risk**, only if enough positive events exist for meaningful validation.
5. **Directional returns** as a controlled reference, not the automatic optimization target.

Define decision time, feature cutoff, horizon, label formula, sample eligibility, purge/embargo interval, loss, and naive baseline **for each target**. For volatility use historical-volatility persistence, EWMA, and (where supported) simple GARCH; for direction use majority/no-change baselines and calibration; for returns use zero and train-only mean. Report failures if class balance or sample count is inadequate. No targets should be declared promising from their own in-sample fit.

## 5. Continuous evolutionary research loop

Execute repeated **research cycles** with traceable parent-child lineage. The chief authorizes the next cycle based on the previous cycle's evidence.

### Cycle A — Observe

- Read the latest experiments and the cumulative negative-results map.
- Run *development-only* EDA: label statistics, missingness, folds, regime occupancy, redundancy clusters, target volatility, conditional relationships, and data utility by source.
- Distinguish a genuine new data/target finding from rewording an already rejected feature.

### Cycle B — Hypothesize

- Propose a small batch of testable hypotheses sourced from project literature or observed **training-fold** properties.
- For each: mechanism, input source, decision-time assumption, outcome, expected sign or shape, failure condition, parent hypothesis, test cost, and novelty vs historical attempts.
- Freeze definitions and the complete evaluation protocol before looking at candidate scoring outcomes.

### Cycle C — Engineer

- Generate *interpretable* features with documented formulas and ancestry: e.g., range-based volatility, volatility-of-volatility, trend efficiency, drawdown states, realized-range signals, cross-market lagged changes, relative-strength measures, and meaningful interactions.
- Evolve by explicit operators only when they have a rationale: differencing, normalization using past windows, lag, smoothing, interactions, residualization, and regime-conditional transforms.
- Prune stale, duplicated, unstable, highly collinear, or noncausal definitions before expensive model trials. Fit transformations **inside each training fold**.
- Record column lineage, data sources, last-known-at assumptions, parameter ranges, and lookback/lag requirements.

### Cycle D — Model

- Use strong simple comparators first: persistence, training-fold mean, historical volatility, EWMA, Ridge/Elastic Net, and tree-based benchmarks if appropriate.
- Introduce explainable nonlinear models (e.g., GAM, kernel ridge, HMM as a *state modeling tool*) **only with a preregistered motivation** and adequate fold sizes. Model complexity should not expand automatically whenever a simple method fails.
- Use nested chronological train/validation folds, appropriate purge/embargo, training-only hyperparameter choice, shared folds across contenders, deterministic seeds, honest missing-value handling, and horizon-specific models.

### Cycle E — Evaluate & challenge

- Report paired differences against the **best target-appropriate simple baseline** and a parent model, not only absolute metrics. Use appropriate metrics: RMSE/MAE for continuous targets, QLIKE where valid for volatility, Brier/log-loss/calibration for probabilistic classifiers. Document any undefined metric or target transformation.
- Measure fold dispersion, confidence intervals from defensible time-series resampling, lag-sensitivity, source-family ablation, regime occupancy, and stability to reasonable design choices.
- Track **all hypotheses** and model selections across cycles. Control multiplicity within each preregistered family and explicitly warn that repeated adaptive cycles on the same development history are *not* globally corrected by a single within-run p-value.
- Run negative controls (shuffled labels / time displacement) where valid; such controls **cannot prove leakage absence**.
- If evidence weakens, preserve negative results. Do not cherry-pick individual folds or a favorable metric.

### Cycle F — Decide & evolve

The chief must choose exactly one:

- `EVOLVE_NEW_EVIDENCE`: new usable dataset, target, or independent theoretical rationale justifies a distinct next experiment.
- `EDA_FALLBACK`: pause model experimentation; delegate source/data/target diagnostics and literature review to propose a *genuinely different* hypothesis.
- `RESEARCH_PAUSED_NO_NEW_INFORMATION`: no new information can justify another empirical cycle on the same development dataset.
- `BLOCKED_RESOURCE_OR_DEPENDENCY`: data, compute, permission, or software dependency prevents meaningful next work.
- `RESEARCH_HYPOTHESIS_SUPPORTED_EXPLORATORY`: a hypothesis meets frozen **development** criteria; still not externally validated.

Never use `EVOLVE_NEW_EVIDENCE` merely because the previous candidate failed, or to reset p-values by inventing a new generation name. A cycle may improve the research system even if no feature is selected.

## 6. Long-horizon budget without an arbitrary generation cap

No fixed total number of generations: evolution may continue **across future sessions** as new evidence arrives. But each execution session must be **finite**, budgeted, and checkpointed:

- At session start, write a budget in `EDA_MISSION.md`: `max_cycles_this_session` (default **3**), `max_new_feature_definitions` (**12**), `max_target_families` (**2**), `max_model_configurations` (**12**), maximum runtime/compute, and an expected test matrix. These are upper limits, not quotas to exhaust.
- Keep a **cumulative experiment ledger** in `EDA_MISSION.md` with stable hypothesis IDs; include prior phases, candidates screened, model families, and data windows to prevent accidental reselection and repeated fishing.
- Each cycle gets one frozen protocol and a unique run ID. Do not alter the protocol after seeing results; changes become a new, explicitly counted experiment.
- Stop early after a failed evidence review or if remaining experiments merely recombine unsuccessful candidates without new rationale.
- A new session resumes from the single checkpoint, but may only open further empirical cycles on the same dataset when `EVOLVE_NEW_EVIDENCE` is substantiated. Otherwise work on tests, collection, documentation, or methodological design, or end with `RESEARCH_PAUSED_NO_NEW_INFORMATION`.
- Never claim an autonomous background process or indefinitely running work when no actual scheduler exists. Complete the current execution, checkpoint it, and report the truthful stopping state.

## 7. Repo interfaces and deliverables

Implement or extend only what the inspected repository architecture actually needs:

- `src/quant/eda/`: source-aware EDA, feature evolution, target construction, source/lag assumptions, CLI runner, reproducible plot generation.
- `src/quant/models/`: target-specific baselines, validation, selection-free diagnostics, model cards, and benchmark utilities.
- Tests: target/feature alignment, shifting and label windows, train-only transforms, purging/embargo, calendar/timezone edge cases, deterministic replay, budget accounting, disjoint folds, no accidental holdout read, no source promotion by flags.
- Artifact root: `reports/figures/<timestamp>_phase15_<mode>/` containing `protocol.json`, `run_summary.json`, `data_capability.json`, `feature_lineage.json`, `experiment_ledger.json`, `model_metrics.csv`, `plots/*.png`, `manifest.json` and any necessary structured diagnostics. Include SHA-256 and byte sizes; no unrelated files in the manifest.
- Maintain model/data classifications and honest disclosures on every report and card. Prefer lightweight libraries already installed, and avoid broad refactors unrelated to the research question.

Do not manufacture better metrics. A valid deliverable can show **zero selected features**, strong baselines, and a defensible reason to pause.

## 8. Single-file memory protocol (`EDA_MISSION.md`)

The chief maintains sections in **this existing file only**:

1. Current phase, policy, status, and verified vs unverified claims.
2. Data capability and exclusions (including unknown clocks and revised sources).
3. Cumulative hypothesis/target/feature/model registry and negative findings.
4. Current session budgets and remaining research capacity.
5. Agent ownership and dependency status.
6. Frozen protocols and links to structured run artifacts.
7. Decision log: hypothesis → experiment → evidence → action.
8. Test results, integrity checks, inspected plots, reproduction details.
9. Restart criteria and an exact next command or explicit stop reason.

Only the chief edits it. Append/compact carefully, keeping durable decisions and stable IDs. Do not change old evidence or interpretability labels retroactively.

## 9. Acceptance gates

Engineering passes when: runnable entrypoint exists; repeated seeded run gives matching core outputs; tests pass; manifests verify; plots are inspected; feature/target causal alignment passes synthetic adversarial tests; and the mission file records complete lineage and protocol.

Research progresses when: a genuinely different hypothesis or target is motivated by data/knowledge, its protocol was frozen pre-evaluation, and the evaluation was executed within budget with multiple-comparison awareness.

**Research selection is not mandatory.** If no candidate offers convincing, stable incremental benefit beyond strong baselines, return `RESEARCH_PAUSED_NO_NEW_INFORMATION` or `EDA_FALLBACK` instead of repeated fishing.

**Verified PIT: NO-GO. Verified model performance: NO-GO. Trading-readiness/profit claims: NO-GO.** These claims are not unlocked by exploratory progress or passing tests.

## 10. Execute now — chief-of-staff instruction

1. Activate `$chief-of-staff` and inspect repository state. Do not assume phase 14.1 artifacts imply independently validated performance.
2. Read `EDA_MISSION.md`, PDF, `docs/`, actual datasets, code, tests, and recent manifests. Identify new research information, plus what is already exhausted.
3. Delegate independent reconnaissance/knowledge/target/audit work concurrently; assign code ownership. Summarize all agents' outputs in the single mission file.
4. Choose a first, **small**, frozen Phase 15 experiment that changes the target question or data information—not another unmotivated XAUUSD return-momentum variant. Prefer volatility or risk forecasting if justified by the available data and baselines.
5. Implement, test, run, benchmark, review negative controls, verify hashes, and inspect figures. Repeat cycles **only if** the chief can write an evidence-based justification and budget remains.
6. If insufficient new information, perform EDA/knowledge fallback once, then stop when it cannot justify a new distinct hypothesis. Do not force the generation count.
7. Update `EDA_MISSION.md` with complete truthful results and restart conditions. Report: dataset(s), target(s), candidates, baselines, fold metrics, tests, artifacts, decisions, limitations, and exact next action.

**Final mandate:** Evolve the *scientific quality* of the quant research system continuously, not a score on a reused development set. Continue research without vendor-PIT blockers in exploratory mode; never conflate that permission with verified or trading-safe evidence.
