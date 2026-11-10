# CODEX MASTER GOAL — PHASE 10
## XAUUSD Feature Diagnostics, Target Analysis & Development-Only Model Benchmarking

> **Mission:** Implement and verify a reproducible, leakage-aware **exploratory** research pipeline that investigates why Phase 9 Ridge failed to beat the zero-return baseline; measures feature information, stability, and redundancy; benchmarks appropriate statistical/ML models without exploiting the previously inspected diagnostic segment; and produces evidence-linked model cards. Do not claim verified predictive performance, an executable trading edge, or trading readiness.

## 0. Starting facts (do not reinterpret as validation)

- Phase 9 real-data sandbox exported **2,516 rows** and **14 causal close-derived features** from a **23-feature** registry; dataset contract **v1.6.0**, registry **v1.4.0**.
- Prior internal **504-row diagnostic segment** was inspected. **Ridge RMSE 0.0150777**, zero-return baseline **0.0150679**; Ridge was slightly worse. This segment is **not** an untouched holdout and cannot be reused to claim independent evaluation.
- The real dataset is **`UNVERIFIED_EXPLORATORY_REAL`**: unauthenticated vendor/feed identity; ambiguous bar clock, completion and availability; missing feature-known-at and revision evidence. FRED/COT vintages and prospective same-feed holdout are absent.
- Phase 9 verification reported **180 EDA tests / 214 repository tests** passing, reproducible exports, and validated artifact hashes. Verify current repo state rather than assuming figures or test counts are unchanged.
- Keep **verified model training NO-GO** and **trading claims NO-GO** unless external evidence is obtained and explicitly reviewed. This phase must not auto-promote provenance or unlock any holdout.

## 1. Operating instructions — `$chief-of-staff`

Use the installed `$chief-of-staff` skill to plan and coordinate specialist subagents. First inspect the skill instructions available in the environment, the repository, and `EDA_MISSION.md`. If the skill is unavailable, continue with the same orchestration protocol using available Codex agents; report the fallback in the mission file. **Implement actual code, tests, documentation and outputs**, not just plans.

### Single shared Markdown and ownership

- **`EDA_MISSION.md` is the ONLY shared cross-agent Markdown file** for mission planning, handoffs, state, blockers, decisions, research summaries, and compacted memory. Reuse the existing file, never replace history indiscriminately.
- The chief is the **only writer** to `EDA_MISSION.md`; subagents return structured findings through agent messages, not by editing shared Markdown. No additional `*_MISSION.md`, `PLAN.md`, `HANDOFF.md`, `MEMORY.md`, or status-note Markdown files.
- Other machine-readable artifacts are allowed and expected: JSON/JSONL/CSV/Parquet, model cards in JSON, visualizations, tests, source files, and run manifests. Do **not** confuse the one-shared-Markdown rule with prohibiting code or reproducibility artifacts.
- Divide code ownership so agents do not edit the same files concurrently. Integrate small commits/patches, run tests and resolve conflicts centrally. Do not let an agent modify data-integrity gates to make a model run pass.
- After any meaningful milestone, record: UTC timestamp, workstream/owner, files changed, commands/tests, metrics and limitations, unresolved risks, next actions. When context is compressed, reread `EDA_MISSION.md` before proceeding.

### Parallel workstreams (suggested)

1. **Agent A — Data/Target Diagnostics:** audit labels, alignment, horizon-specific examples, outliers, target distributions, stationarity and serial dependence; own `src/quant/eda/target_diagnostics.py` and tests.
2. **Agent B — Feature Diagnostics:** missingness, information coefficient (IC), rank IC, redundancy, time/regime stability, and availability categorization; own `src/quant/eda/feature_diagnostics.py` and tests.
3. **Agent C — Evaluation Design:** split definitions, purging/embargo, no overlap, baselines, uncertainty/multiple testing; own `src/quant/models/evaluation.py` and tests.
4. **Agent D — Benchmark Models:** model wrappers, leakage-free preprocessing, deterministic search, ablations and model cards; own `src/quant/models/benchmark.py` and tests.
5. **Agent E — Reporting/Integration:** CLI, plot generation, manifest integrity, export contracts and end-to-end smoke tests; own `src/quant/eda/phase10_run.py`, plotting/report utilities, and tests.

The chief should sequence dependent tasks (label contracts and split specification before model scoring) and parallelize independent implementation. Adjust assignments to the actual codebase; avoid duplicated infrastructure.

## 2. Required knowledge and repo reconnaissance

Read, where present:

- `output/pdf/Complete_EDA_Compendium.pdf` and the relevant material under `docs/` as reference knowledge, not as proof of data provenance;
- `EDA_MISSION.md`, Phase 9 code, dataset contract/feature registry, existing CLI, tests and run manifests;
- `src/quant/data/cleaned/cleaned_market_prices.csv` **only using the existing approved exploratory-data path**;
- existing source/PIT audits, especially `reports/figures/2026-11-06_05-01-28/source_provenance_pit.json` if still present;
- existing embargo, holdout precommit, and sealed scoring safeguards.

Detect installed dependencies before adding libraries. Reuse the project's environment, conventions, scripts and plotting/reporting framework. No paid APIs, unapproved downloads, data substitutions, or licensing assumptions. If upstream sources are inaccessible, remain productive with available exploratory data and unit fixtures; report evidence blockers rather than inventing metadata.

## 3. Guardrails and execution modes

- Phase 10 runs with **`UNVERIFIED_EXPLORATORY_REAL`** for real cleaned XAUUSD and **`RESEARCH_SANDBOX`** for synthetic fixtures. Both must have conspicuous **`NOT VALIDATED / NOT FOR TRADING`** labels in every run summary and model card.
- No real/prospective untouched holdout collection, opening, unsealing or scoring in this phase. `--holdout-input` and analogous options must continue to be **status-only** where the project contract requires it.
- Never use or re-label the already inspected **504-row segment** as an untouched test set. Prefer **fresh development-only chronological resampling within the allowed development window**. If earlier experiments have inspected all available development observations, label all results adaptive/exploratory; do not describe any fold as independent confirmation.
- Use **strict time-aware joins**. For unverified clocks, allow research-only computation on explicitly lagged close-derived columns but reject unknown macro/COT release/vintage predictors from predictive scoring.
- No random-shuffle train/test split, no fitted scaler/imputer/selector before a fold split, no future-data regime labeling, no centered rolling windows, no target leakage, no data-dependent hyperparameter selection on outer validation folds.
- Preserve read-only original input data and signed/checksummed manifests. Never change an audit finding from `BLOCKED` to `PASSED` without authenticated external evidence.
- If the existing code or timestamps make safe temporal ordering impossible, **fail closed** for any scoring path whose alignment cannot be established, while still emitting a diagnostic report.

## 4. Phase 10A — Target & label audit

Implement a reusable target diagnostics module for the **current and explicitly configured horizons** (currently h=1/5/20). Report:

- exact target equations, units and convention (simple/log return), prediction/decision time, feature observation cutoff, entry assumptions and valid exit time;
- missingness after lagging, warmup/tail loss, number of observations by period and each fold; target mean/median/std/quantiles, skew/kurtosis, heavy tails, zeros, extreme values and drift;
- target autocorrelation and volatility dependence; label overlap for h>1; volatility-regime-conditioned target scale;
- checks for close-to-close vs next-return indexing, label horizons and chronology; explicit shift tests with hand-built small datasets.

Produce a machine-readable `target_diagnostics.json`, and plots for target distribution, autocorrelation, rolling target scale, and fold coverage. Flag descriptive findings separately from predictive claims.

**Gate 10A:** verify target/feature alignment with deterministic tests; error rather than silently coercing ambiguous time values.

## 5. Phase 10B — Feature diagnostics

Using **the existing 14-feature research dataset** initially, investigate:

- schema and availability class; missingness/infinite values and outliers per feature and time slice;
- Pearson IC and rank/Spearman IC per horizon, **computed causally within specified evaluation partitions**; uncertainty using methods robust to serial correlation/overlapping horizons, with assumptions documented;
- sign persistence, stability across chronological folds and volatility regimes, effective sample size, turnover/proxy autocorrelation of features;
- redundant feature groups via correlation matrices and optional condition numbers/VIF where mathematically appropriate; prevent feature selectors from peeking outside each training fold;
- univariate baselines, signed effect estimates, feature ablation/permutation importance **within folds only**, where valid. Avoid interpreting model importance as causal effects.

Output `feature_diagnostics.json` and a machine-readable feature report/table containing feature ID, formula, horizon, lag, observable-at assumption, available evidence, fold statistics, uncertainty, multiple-comparison-adjusted results, stability, and **`EXPLORATORY`** classification. Do not automatically select a feature on nominal p<0.05. If no feature clears the predeclared evidence gates, `selected_features=[]` is a correct outcome.

**Gate 10B:** preserve existing registry lineage, no macro/COT features without authenticated PIT evidence, and no information leakage in feature selection.

## 6. Phase 10C — Evaluation design (before model search)

Create/version a fixed development-only evaluation protocol in machine-readable form **before running experiments**:

- expanding or rolling-origin nested walk-forward splits, with **chronological outer evaluation folds** and time-respecting **inner tuning folds**;
- for h=1/5/20 define purge and embargo using the actual timestamp/label-overlap interval, not an arbitrary fixed row count; prove absence of overlap with explicit tests;
- define minimum train/validation sizes and failure modes for insufficient sample sizes; small folds must be marked unreliable or skipped with reasons;
- predeclare targets, primary metric (e.g., RMSE or MAE), secondary metrics (MAE, directional accuracy if relevant, calibrated forecasts if appropriate), and baselines;
- use zero-return, train-fold historical mean, persistence/naive, and an appropriately simple regularized linear baseline; do not benchmark against only one weak baseline;
- report fold-level metrics, aggregate differences **against each baseline**, uncertainty and relevant sample sizes. Adjust for multiple trials/models/horizons and selection-induced optimism. State limitations of any significance test under serial dependence.

Do not treat nested CV as a substitute for external PIT authentication or an untouched prospective holdout. Report final development scores as **exploratory**.

**Gate 10C:** unit tests prove training transformations are fit only on the allowed training window and outcome intervals of training and evaluation rows never overlap.

## 7. Phase 10D — Model benchmark & ablations

Train in the **real-data research sandbox** using reproducible, capacity-controlled configurations:

- zero-return and train-mean baselines;
- Ridge and Elastic Net (L1/L2) as main linear references;
- optionally Random Forest and HistGradientBoostingRegressor if dependencies and sample sizes are appropriate; otherwise record skip reason;
- use simple, bounded tuning grids and fixed seeds, track every trial; avoid open-ended searching for a good-looking result;
- all feature transforms, imputers, winsorization/standardization and selectors must be **inside each fold training pipeline**;
- benchmark against zero features/naive controls, all permitted features, grouped feature families, and carefully predeclared ablations;
- include regime-conditioned diagnostic metrics computed using regimes defined **without future evaluation labels**; evaluate overall first and do not cherry-pick favorable subsets;
- compute cost/turnover scenarios only when an explicit forecasting-to-position rule is defined, with transparent assumptions; these remain **illustrative, not profitability evidence**.

Investigate why Phase 9 Ridge slightly underperformed zero return: target predictability, horizon mismatch, noisy/redundant predictors, regularization/scaling, sample variance, drift/regimes and train/test distribution differences. Report competing explanations with diagnostic evidence; do not assert a causal explanation without proof.

Generate machine-readable model cards with dataset/run hashes, source classification, feature/split/label versions, fit settings, fold-level scores, baseline deltas, tuning counts, leakage checks, limitations, and warnings. **Never serialize arbitrary untrusted model pickle artifacts for execution.**

**Gate 10D:** reproducible runs, baseline comparisons, negative-control tests and model-card label audits pass.

## 8. Phase 10E — CLI, output structure & manifests

Implement a clearly named CLI, preferably:

```bash
PYTHONPATH=src ./.venv/bin/python -m quant.eda.phase10_run \
  --input src/quant/data/cleaned/cleaned_market_prices.csv \
  --output-root reports/figures \
  --seed 2718
```

Retain compatibility with existing commands and modules. Each execution gets a unique timestamped, collision-safe directory, e.g.:

```text
reports/figures/2026-11-06_18-00-00_xauusd_phase10_exploratory/
├── manifest.json
├── run_summary.json
├── evaluation_protocol.json
├── target_diagnostics.json
├── feature_diagnostics.json
├── feature_report.csv
├── folds.json
├── model_metrics.json
├── model_cards/
│   ├── ridge.json
│   └── ...
└── plots/
    ├── target_distribution.png
    ├── ic_by_horizon.png
    ├── feature_redundancy.png
    ├── fold_performance.png
    ├── baseline_deltas.png
    └── ...
```

Adapt layout to existing manifest conventions; **do not break the current checksum verification contract**. Include provenance status, run classification, input hashes, deterministic settings, code/config/registry versions, plot file listing, and SHA-256 + byte size for all run artifacts except the manifest itself. Any plot must have descriptive labels and correct date alignment. Review at least one actual output figure visually for clipped axes, incorrect date markers, or misleading baseline scales. Follow existing retention conventions and avoid overwriting prior runs.

## 9. Required tests and acceptance checks

Add focused tests in the established test layout for:

- target-horizon shifts, horizon-specific purge/embargo and overlap;
- fold-local feature transformations and model/selector tuning;
- deterministic model metrics, splits, artifacts and figures under identical data/config/seed (excluding intentionally unique run identifiers/timestamps);
- naive/UTC/Bangkok/New York timestamp edge cases where supported by the current contracts;
- negative controls (shuffled/misaligned labels **inside the development workflow** should not reproducibly produce an improved claim); this is a sanity check, not proof of no leakage;
- no unauthenticated macro/COT features, no holdout access and no provenance status promotion;
- valid model card status labels, checksum/size audit and old pipeline backward compatibility;
- incomplete data, empty folds, duplicated dates, missing values and schema errors.

Run appropriate focused tests, full repository suite and `git diff --check`. Fix failures when feasible; record exact commands and any remaining failures in `EDA_MISSION.md`. Compare two identical runs for matching canonical metrics/split data/plot content. Never edit tests just to hide a research integrity failure.

## 10. Scope boundaries and external blockers

**In scope:** exploratory real XAUUSD feature and target diagnostics, development-only model benchmarks, statistical evaluation improvements, plots, contracts, tests and honest reporting.

**Out of scope:** claiming source is authenticated, authorizing live execution, using future-revised FRED/COT as if known at the time, pretending to have untouched holdout, aggressive model architecture search, production deployment, paid acquisition without authorization, and automatic PIT/holdout gate bypass.

A separate external-evidence request remains open for: vendor-backed feed identity/instrument specification; documented session calendar and bar timestamps; historical completion/availability/revisions; licensing; and prospective same-feed untouched holdout rows. Record blockers explicitly but **do not stop engineering work** that can proceed honestly within the sandbox.

## 11. Acceptance criteria / definition of done

1. Target and feature audits implemented and backed by alignment/stability/uncertainty tests.
2. Versioned development-only nested chronological protocol with overlap-safe purge and embargo proven by tests.
3. Several appropriate models benchmarked against strong simple baselines, with **fold-level deltas and uncertainty**, or individual skip reasons.
4. Machine-readable feature report, experiment ledger, model cards, plots and checksum manifest exported under unique timestamped `reports/figures/` directories.
5. Two same-seed runs verify core deterministic values, and at least one diagnostic plot has been visually inspected.
6. Full tests and `git diff --check` run; results and blockers logged in **the single shared `EDA_MISSION.md`**.
7. Outputs visibly state `UNVERIFIED_EXPLORATORY_REAL`, `EXPLORATORY`, and `NOT VALIDATED / NOT FOR TRADING`; `selected_features=[]` is permitted.
8. Verified training and trading gates remain **NO-GO** without genuine external evidence and a prospective untouched evaluation.

## 12. Final reporting format (chief-of-staff)

At completion, reply in this order:

1. **Implemented** — concrete file paths and CLI.
2. **Evaluation protocol** — horizons, folds, purge/embargo, baseline definitions.
3. **Results** — exact measured model/baseline comparisons including negative outcomes, uncertainty and multiple-testing caveats.
4. **Artifacts** — timestamped run path, manifest/checksum results and visual inspection.
5. **Verification** — test counts, reproducibility result and `git diff --check`.
6. **Readiness** — clear evidence gaps and next external dependencies; do not promote labels.
7. **Checkpoint** — confirm `EDA_MISSION.md` updated by the chief as the sole shared memory.

**Required closing status unless new authenticated evidence independently changes the decision:**

> Phase 10 development-only diagnostics and model benchmarking complete or explicitly blocked; real XAUUSD outputs remain UNVERIFIED_EXPLORATORY_REAL; verified model training NO-GO; trading claims NO-GO.

**Start now:** inspect the repository and existing mission checkpoint; invoke `$chief-of-staff`; assign non-overlapping agent workstreams; record a predeclared protocol before model exploration; implement and test to the best achievable completion without asking for routine confirmation.
