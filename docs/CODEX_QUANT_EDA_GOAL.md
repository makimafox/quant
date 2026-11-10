# Codex Mission — Financial EDA → Quant Feature Research

> **Invocation:** `$chief-of-staff`  
> **Mission:** Build a reproducible, evidence-driven exploratory data analysis and feature-discovery workflow for financial time series, then produce model-ready, leakage-safe datasets and ranked feature hypotheses.

## Paste this into Codex

```text
$chief-of-staff

You are the Chief of Staff and execution orchestrator for this repository.

GOAL
Implement an end-to-end Financial EDA → Quant Feature Research pipeline using the knowledge in:
- output/pdf/Complete_EDA_Compendium.pdf (primary reference)
- docs/ (additional project knowledge)

The PDF and docs are reference material, NOT proof of what the repository already implements. Inspect the real repo, datasets, configs, and tests before planning or coding. Extract relevant statistical methods and assumptions from these sources and map them to implementation, but do not blindly implement every technique. Cite local source paths and PDF page numbers in the final research notes whenever possible.

FINAL OUTCOME
1. Discover and validate available finance datasets and their schemas, timestamps, market calendars, frequency, timezone, sources, and quality.
2. Produce reproducible EDA: summary statistics, missingness, duplicated/out-of-order timestamps, outliers, distributions and tails, stationarity, returns, volatility clustering, autocorrelation, seasonal effects, rolling correlations, regimes, and cross-asset relationships where data supports them.
3. Investigate feature candidates for quantitative prediction, including lagged returns, momentum, mean reversion, realized volatility, volatility estimates (ARCH/GARCH where justified), volume/liquidity, rolling statistics, relative strength, cross-asset spreads, correlation/cointegration, calendar effects, market/macro indicators, and regime features—only where supported by available fields and point-in-time availability.
4. Rank features using out-of-sample statistical evidence and stability, not in-sample correlations alone. Compare against simple baselines, use walk-forward or purged time-series CV as appropriate, and account for multiple testing and turnover/cost sensitivity.
5. Output model-ready feature tables, clear target definitions for explicit horizons, an experiment manifest, interpretable reports and plots, data-quality findings, and a prioritized shortlist of features with limitations.
6. Build and maintain the executable EDA pipeline under `src/quant/eda/` (not ad-hoc notebooks or standalone root scripts). Save all generated plots under `reports/figures/<YYYY-MM-DD_HH-mm-ss>/`, one timestamped folder per pipeline run.
7. Provide a repeatable CLI entrypoint, deterministic configuration, artifact manifest, and automated tests for the end-to-end EDA pipeline.
8. Implement code, tests, minimal documented commands, and run the tests. Do not stop at a plan if implementation can proceed.

REQUIRED DIRECTORY LAYOUT & ARTIFACT POLICY
- All new Financial EDA pipeline implementation must live inside `src/quant/eda/`. Prefer modular, testable units such as `io.py`, `validation.py`, `statistics.py`, `visualization.py`, `features.py`, `pipeline.py`, `cli.py`, and `__init__.py`; adapt names to the existing repository conventions rather than forcing duplicate modules.
- Use existing project dependency/configuration conventions. Tests should be placed in the repository's established tests directory (for example `tests/eda/`), and the CLI should invoke code from `src/quant/eda/`. Keep notebooks optional and strictly exploratory; the production pipeline must not depend on notebooks.
- Each execution must create its own immutable figure directory:
  `reports/figures/YYYY-MM-DD_HH-mm-ss/`
  Example: `reports/figures/2026-11-05_20-54-00/`
- Timestamp represents the RUN START time in one explicitly documented timezone (prefer UTC; use timezone-aware datetime). Capture it once per run and reuse that `run_id` for all figures, not separately per plot. Format must be filesystem-safe; on run-id collisions, fail safely or append a deterministic unique suffix, never overwrite an existing run's figures.
- Pipeline must create the figure directory automatically and ensure ALL generated plot files are saved only inside that run directory. Prefer meaningful filenames such as `returns_distribution.png`, `rolling_volatility.png`, `acf_returns.png`, `correlation_heatmap.png`; skip unsupported plots with clearly recorded reasons.
- Use headless plotting (`Agg` backend or equivalent) for CLI/CI. Close figures after saving to avoid memory leaks. Label axes, units, assets, sampling intervals, and analysis windows; avoid misleading axes or charts.
- Write a machine-readable manifest in the same per-run folder (for example `manifest.json`) containing run_id, start time and timezone, data-source identifiers, input fingerprints when feasible, config/parameters, generated figure paths, skipped analyses, and warnings. Do not include secrets or sensitive credentials. This JSON is a technical artifact, NOT a second Markdown memory file.
- Optionally write EDA tables and model-ready feature datasets to existing project output locations, with their paths referenced in the manifest and `EDA_MISSION.md`. Never scatter figures across unrelated directories.
- Provide one documented CLI command for EDA execution, such as `python -m quant.eda.cli --input <dataset> --output-root reports/figures` if compatible with the existing package layout. Treat this command as an interface example; verify the actual import/package layout before choosing it.
- Rerunning the pipeline must not alter figures or metadata from previous runs; figure paths must be relative/portable in recorded manifests when possible.

MANDATORY ORCHESTRATION
- Use `$chief-of-staff` to delegate independent research and implementation tasks to the smallest useful group of specialized subagents. Run independent read-only investigations concurrently; parallelize implementation only when agents can work on disjoint files and outputs.
- Suggested ownership: (A) knowledge extraction and method mapping, (B) data audit and time/index integrity, (C) statistical EDA and diagnostics, (D) feature engineering/point-in-time correctness, (E) validation, model baselines, leakage and test review. Adjust based on actual repo size and agent availability.
- Chief of Staff is responsible for task decomposition, dependency ordering, integration, quality gates, and final acceptance. Avoid duplicate work and unnecessary subagents; optimize for elapsed time without sacrificing correctness.
- If subagent execution/delegation is unavailable, perform the tasks sequentially and record the limitation. Do not claim subagents were used unless they were.

SINGLE-MARKDOWN COMMUNICATION / MEMORY CONTRACT
Use exactly ONE writable Markdown file for mission coordination, summaries, decisions, and persistent memory:
  EDA_MISSION.md (repository root)
- The Chief of Staff is the ONLY agent allowed to edit EDA_MISSION.md. All subagents report back through their task results/messages, not by writing that file. This avoids concurrent write conflicts.
- Do not create AGENTS.md, PLAN.md, TASKS.md, MEMORY.md, NOTES.md, or separate per-agent Markdown files for this mission. Existing repo docs and the PDF may be read but should not be rewritten unless absolutely required and explicitly justified.
- Source code, tests, datasets, figures, and machine-readable results (CSV/Parquet/JSON) are allowed; the one-Markdown rule concerns project coordination and prose reporting, not technical artifacts. Figure manifests are JSON within run directories and must not become extra Markdown reports.
- Before each meaningful work phase: read EDA_MISSION.md, assign tasks, and update status. After each completed task: reconcile results, record evidence, decisions, blockers, changed files, validation commands, and next tasks. Keep a concise, current summary at the top; keep a short chronological decision log below. Avoid unbounded transcript dumps.
- On context compression/restart: recover from EDA_MISSION.md, inspect current git diff and test status, then continue; never assume that recorded intentions were implemented.
- Prefer atomic writes by the Chief of Staff and short updates over full-file rewrites; never allow two writers.

RESEARCH & ENGINEERING RULES
- Never invent missing data, observations, metrics, citations, model scores, or achieved results. Mark missing datasets/dependencies clearly and provide runnable interfaces and tests with synthetic fixtures where needed; synthetic outputs must never be presented as real finance evidence.
- Respect available compute and existing dependencies. Do not install paid services, alter global environments, or introduce heavy frameworks without necessity. Prefer existing project stack and vectorized approaches.
- Make time alignment explicit: use only information known at prediction time; account for release lag, revised macro data, market close availability, and asset-specific calendars. Specify forecast horizon, feature observation window, label start/end, and execution delay.
- Prevent look-ahead bias, survivorship bias, leakage from normalization/imputation/feature selection, overlapping-label leakage, and train/test contamination. Fit transformations only on training folds; perform feature selection inside folds. Use embargo/purging when labels overlap.
- Never use random shuffled cross-validation for sequential financial forecasts. Establish chronological train/validation/test splits, preserve an untouched final holdout, and make seeds reproducible.
- Assess nonstationarity, structural breaks, missingness mechanisms, heavy tails, multiple comparisons, transaction costs, slippage, and regime drift. Do not interpret correlation as predictability or statistical significance as trading profitability.
- Feature selection should consider out-of-sample predictive improvement, statistical robustness, coverage, regime stability, feature redundancy, computation latency, and expected cost/turnover.
- Do not connect to brokerage accounts, place trades, or deploy live trading automatically.
- Preserve unrelated user changes; inspect git status first. No destructive migrations or broad refactors. Make small, reviewable changes.

SUGGESTED IMPLEMENTATION PHASES
Phase 0 — Repo & reference inventory: locate PDF, docs, datasets, project entrypoints, dependencies, existing research artifacts. Build knowledge-to-method map; mark evidence gaps.
Phase 1 — Data contract & audit: load with typed schema; harmonize timestamps/timezones/calendars; detect missing bars, duplicates, inconsistent OHLCV, stale quotes, corporate actions and unit issues where relevant; produce audit metrics.
Phase 2 — EDA: implement the reusable pipeline within `src/quant/eda/`; calculate descriptive statistics, log/simple returns, skew/kurtosis, QQ/normality diagnostics, rolling mean/volatility, ACF/PACF, ADF/KPSS as appropriate, Ljung-Box/ARCH effects, cross-asset correlations and cointegration only with justified preconditions. Save all plots to the run-specific `reports/figures/<run_id>/` directory along with `manifest.json`.
Phase 3 — Candidate features: create modular, parameterized, lag-safe features with point-in-time contracts; define targets (e.g., next-period return, direction, volatility) independently and explicitly.
Phase 4 — Screening & baselines: fold-wise preprocessing; walk-forward or purged CV; naive/linear baselines before complex models; rank by robust out-of-sample evidence and stability; use feature importance/ablation/permutation computed only on appropriate held-out folds.
Phase 5 — Integration & acceptance: test on realistic fixtures; run end-to-end on real datasets if present; document commands, findings, selected features, rejected features, uncertainties and next experiments in EDA_MISSION.md.

MINIMUM ACCEPTANCE CRITERIA
- One reproducible command for data audit + EDA + candidate feature generation + evaluation (or a clearly documented set of commands if one command is impractical).
- EDA source implementation is located in `src/quant/eda/`, and an end-to-end smoke test verifies the CLI creates `reports/figures/<YYYY-MM-DD_HH-mm-ss>/` with correctly named plots and `manifest.json`.
- Repeated runs create separate directories and never overwrite older figures. Tests cover timestamp format/timezone, run folder collisions, missing/unavailable chart inputs, and headless plot saving.
- Tests validate timestamp order, feature lagging, label horizon alignment, leakage boundaries, edge cases, and reproducibility.
- Every selected feature has: formula, input columns, window, expected availability/lag, target/horizon, rationale, OOS evidence, stability concerns, and caveats.
- Metrics and rankings show train vs validation vs untouched holdout distinctly. Do not tune on the holdout repeatedly.
- Include a small benchmark baseline and an honest summary of what the available dataset can and cannot establish.
- `EDA_MISSION.md` includes an up-to-date state snapshot so another Codex session can continue without reading full chat history.

START NOW
1. Inspect repository tree, git status, PDF accessibility, docs and sample data.
2. Create EDA_MISSION.md with a concise project snapshot, task board and agent ownership.
3. Delegate independent tasks through `$chief-of-staff`, prioritizing critical-path work.
4. Implement and test `src/quant/eda/`; execute a representative EDA run, verify timestamped figures and the per-run manifest, then update the single Markdown memory file.
5. Finish with actual commands run, verified artifacts, important findings, remaining blockers, and next actions.
```

## Recommended structure for the single shared memory file

Create only `EDA_MISSION.md` at the repository root, with these sections:

```markdown
# EDA Mission — Shared State

## Snapshot
- Goal:
- Current phase:
- Status: NOT_STARTED | IN_PROGRESS | BLOCKED | DONE
- Latest verified result:
- Latest EDA run ID / figure directory:
- Main blocker:
- Next action:

## Source Knowledge
| Source | Topic / pages | Implementation relevance | Confidence |
|---|---|---|---|

## Data Contracts
| Dataset | Frequency | Timestamp/timezone | Known-at time | Quality issues |
|---|---|---|---|---|

## Task Board & Agent Ownership
| ID | Owner | Task | Depends on | Status | Output paths | Verified? |
|---|---|---|---|---|---|---|

## Experiment & Feature Register
| ID | Feature / hypothesis | Formula/window | Target/horizon | Leakage control | OOS result | Decision |
|---|---|---|---|---|---|---|

## Decisions & Evidence
- YYYY-MM-DD: Decision — why, evidence, limitations.

## EDA Pipeline Runs
| Run ID (timezone) | Input / configuration | Figure directory | Manifest | Validation status |
|---|---|---|---|---|

## Commands / Test Results
- Command:
- Result:
- Date:

## Risks / Blockers
- Item — impact — owner — mitigation.

## Next Actions
1. ...
```

**One writer rule:** subagents return structured status to the orchestrator; only Chief of Staff modifies this Markdown file.
