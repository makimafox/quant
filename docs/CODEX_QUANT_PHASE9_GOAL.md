# Codex Master Goal — Phase 9: Real XAUUSD Research Sandbox + Verified Data Acquisition

> **Execution mode:** Autonomous implementation with `$chief-of-staff` orchestrating specialized subagents.  
> **Current policy:** Exploratory model training on cleaned real XAUUSD history is allowed **only** in an isolated research sandbox. Verified training, out-of-sample trading performance claims, production signals, and trading deployment remain **NO-GO** until independently evidenced gates pass.

## 0. Mission

Continue from the existing Phase 3–8 codebase **without rewriting or discarding working components**. The project has a functioning EDA pipeline under `src/quant/eda/`, PIT/provenance fail-closed contracts, forward precommit/unseal lifecycle, timestamped output bundles, baseline-model sandbox, and 127+ prior passing tests (confirm current counts locally rather than treating historical reports as current). The cleaned real XAUUSD dataset has 2,581 daily observations through `2026-11-04`; earlier screening covered 87 feature–horizon hypotheses, selected zero features, and reached a minimum joint Holm-adjusted p-value of 0.4003. The latest synthetic sandbox audit reported 53/53 artifact integrity checks, four model cards, and 14 exploratory feature trials. Treat these as **reported history, not new results**.

**Deliver two parallel outcomes:**

1. **Track A — Real-data exploratory sandbox:** Build and run an auditable, deterministic training/evaluation workflow using the **existing cleaned real XAUUSD history** for engineering research, feature behavior analysis, baseline comparison, and error discovery. All real-data results must be unambiguously labeled `UNVERIFIED_EXPLORATORY`, `NOT VALIDATED`, and `NOT FOR TRADING`. Never present internal chronological splits as untouched prospective holdout.
2. **Track B — Evidence and forward readiness:** Advance vendor/source authentication, timestamp/availability verification, and prospective same-feed holdout collection infrastructure. Absent external evidence, produce a precise evidence request and leave gates blocked. Do not fabricate provenance or simulate it as real.

**Success means both tracks are executable, testable, reproducible, and transparent about uncertainty. It does NOT mean discovering a significant feature or generating a profitable strategy.**

## 1. Read before coding

- Read `EDA_MISSION.md` **first**; it is the one and only Markdown file used for coordination, state, decisions, summaries, and cross-run memory.
- Inspect the actual repository structure, existing CLI, EDA modules (`src/quant/eda/`), model modules (`src/quant/models/` if present), tests, configuration, and current data adapters.
- Use `output/pdf/Complete_EDA_Compendium.pdf` and `docs/` as reference knowledge. Extract relevant methods and note source page/section references in the existing shared memory, where possible. Treat references as methodological guidance, not evidence that feed timestamps are valid.
- Read current run manifests, provenance/PIT audits, prior screening outputs, and model cards. Verify their references exist before relying on them.
- Preserve existing fail-closed provenance rules and one-time holdout controls. **Never bypass, weaken, or disable these controls to make exploratory training pass.** Add an explicitly separate sandbox mode/path instead.
- Avoid unnecessary installs, architecture churn, extra services, and paid dependencies. Prefer current project libraries and conventions. Inspect license and security implications before adding dependencies.

## 2. Orchestration: `$chief-of-staff`

Invoke `$chief-of-staff` and delegate independent tasks in parallel **only where the environment supports subagents**. If delegation is unavailable, execute the same workstreams sequentially and document the limitation. Minimize critical-path latency while preserving integrity.

| Agent / Workstream | Ownership | Primary output |
|---|---|---|
| A — Real Dataset & PIT Audit | Source adapters / existing EDA contracts | Dataset eligibility map, immutable input fingerprint, clocks/unknowns, blocked features |
| B — Exploratory Feature Engineering | `src/quant/eda/` feature modules | Causal features, lag/availability semantics, tests and feature lineage |
| C — Research Model Pipeline | `src/quant/models/` | Real-data sandbox train/evaluate runner, deterministic baselines, artifacts |
| D — Validation & Statistical Review | Evaluation modules and tests | Walk-forward/purge/embargo audit, leakage checks, uncertainty/negative findings |
| E — Source Evidence & Forward Collection | Provenance/forward modules and documentation of requests | Evidence-gap matrix, adapter verification hooks, prospective collection status |
| Chief of Staff — Integration | Shared file + integration boundaries | Task ownership, merge plan, integration, final acceptance and go/no-go decision |

**Single-file communication rule:** `EDA_MISSION.md` is the **only shared Markdown** for agent messages, task board, decisions, execution summaries, remembered context, blockers, and handoffs. Do not create `STATUS.md`, `MEMORY.md`, `AGENT_NOTES.md`, agent-specific Markdown status files, or competing plans. Existing user docs/knowledge sources are read-only references unless a concrete product requirement needs a change. Code, tests, figures, data, JSON manifests, and structured model cards are allowed as execution artifacts; they are not alternate communication memory. Only the orchestrator writes `EDA_MISSION.md`. Subagents send concise handoffs to the orchestrator; avoid concurrent writes to it. Each subagent owns disjoint files; coordinate any overlapping edits explicitly.

`EDA_MISSION.md` must contain concise sections for **Mission / Current Status / Agent Ownership / Evidence & Assumptions / Decisions / Runs & Artifact IDs / Validation Results / Blockers / Next Actions / Final Gate**. Append new findings with timestamps, but periodically compress stale detail into a durable summary without erasing audit-relevant references. After context compaction or a restart, reload this file first.

## 3. Track A: Real XAUUSD exploratory research sandbox

### A1. Dataset contract

- Use **only** the existing cleaned XAUUSD real-data pipeline; discover actual storage paths rather than guessing them.
- Preserve instrument/feed identity status as `UNVERIFIED` unless supported by authenticated evidence. Record data source string, dataset hash, date range, sampling frequency, timezone, session/calendar assumptions, row count, cleaning transforms, missingness, duplication, and any excluded records.
- Separate three statuses: `SYNTHETIC_TEST`, `UNVERIFIED_EXPLORATORY_REAL`, and `VERIFIED_PIT` (reserved for passing authenticated evidence). Enforce these in code, CLI, manifests, and model cards. Never allow label or status upgrades based on a CLI flag alone.
- Produce targets only from **future realized outcomes** after feature decision time. Record explicit feature `known_at`, target start/end, horizon, label overlap, entry/exit price convention, and transaction-cost assumptions. If `known_at` is not authenticated, mark it **assumed** and keep this mode sandbox-only.
- Trainable real features must have a documented causal construction based on at-or-before-decision observations under explicit assumptions. Exclude macro/COT and any cross-asset fields whose historical publication, revisions, bar close, or alignment cannot be responsibly reconstructed; allow audited descriptive reporting separately.
- Do not silently forward-fill future values, backfill labels/features, fit scalers on the full series, or use revised/vintage-unverified data as contemporaneously observable.

### A2. Candidate feature families

Implement or reuse **hypothesis-driven** candidates only, with feature ID, formula, lag, window, dependencies, decision time, assumed availability, expected failure modes, and parameter grid in a machine-readable catalog:

- Lagged returns, multi-horizon momentum, trend strength and moving-average deviations.
- Mean-reversion measures, rolling z-scores, drawdown and recovery context.
- Realized volatility (rolling standard deviation, range-based variants where OHLC quality permits), volatility-of-volatility, and clustering measures.
- Tail/risk features (downside deviation, rolling quantiles, skewness, kurtosis, drawdown measures) with sufficient-window checks.
- Regime indicators computed **only from historical training windows**, without hindsight regime labels.
- Cross-asset features **only if** timestamp/session compatibility can be documented; otherwise keep descriptive/blocked.

Do not invent hundreds of features blindly. Prefer small, interpretable, preregistered families; log the full tried family/parameter/horizon search space. Zero selected features is a valid outcome.

### A3. Baseline and model training

- Implement a `research_sandbox` execution path independent of validated/PIT gates; never call it `validated`.
- Baselines: zero/no-change or unconditional expected-return predictor, persistence/lag baseline where appropriate, and a simple direction/majority baseline where classification is evaluated. Ensure targets, frequencies, and scoring scales are consistent.
- Candidate models: regularized linear regression (`Ridge`, `ElasticNet`) and one simple nonlinear model **only if already available**, e.g. histogram gradient boosting or random forest. Avoid an expensive hyperparameter sweep without evidence.
- Use **chronological nested or rolling-origin evaluation** with all fit-time operations (imputation, scaling, selection, tuning) performed strictly **within each training fold**. Apply purging for overlapping h-step targets and a justified embargo; do not leak future fold statistics. Ensure the last observation of each training target precedes the evaluation decision time.
- Avoid random train/test splits. Never reuse previously viewed segments as untouched holdout. An internal test set can be described only as `exploratory/internal diagnostic`.
- Choose metrics appropriate to targets: MAE/RMSE versus baselines and error by regime for regression; balanced accuracy and proper scoring (Brier/log loss when probabilities are supported) for classification; directional agreement only as secondary. Report sample sizes, confidence/uncertainty intervals where feasible, and fold-to-fold instability.
- Treat hyperparameter and feature-family searches as multiple comparisons; report full trial count and appropriately adjusted inference or describe results as descriptive. Do not select a winner on one lucky fold.
- Optional signal/cost **illustrations** must include spread, fees, slippage, execution delay, position sizing, turnover, and exposure assumptions; label these `ILLUSTRATIVE / NOT EXECUTABLE / NOT PROFITABILITY EVIDENCE`. Do not imply prices are executable.

### A4. Determinism and outputs

- One command (adapt to project CLI conventions) must run a complete real-data **exploratory** experiment with a fixed seed, declared config, and clear exit status. Provide dry-run / smoke-test options if useful.
- Continue output isolation under `reports/figures/YYYY-MM-DD_HH-mm-ss/` (use filesystem-safe unique suffix if same-second collision). Keep **all charts for a run** under that folder; use consistent names. Never overwrite an existing run. Include feature diagnostics, prediction-vs-realized, error distributions, fold metrics, stability, and leakage/availability audit plots where appropriate.
- Store machine-readable metadata next to run artifacts: input hashes, code revision, config, seed, split boundaries, sample counts, feature catalog, fold metrics, model cards, source/PIT status, applied corrections, output checksums and byte sizes, warnings, and scientific claim restrictions. Maintain existing manifest conventions.
- If data permissions or size prohibit distributing raw data, store an opaque local dataset fingerprint and path reference, not a copy of restricted data.
- Model cards must display prominently: `UNVERIFIED_EXPLORATORY_REAL / NOT VALIDATED / NOT FOR TRADING`; limitations and outstanding evidence are mandatory.

## 4. Track B: Verified source & forward evidence acquisition

Do **not** scrape or fabricate vendor certifications. Work with available local configs, source APIs, vendor documentation, and provenance artifacts. If access is absent, implement clean interfaces, deterministic fixtures, and a precise human-action checklist; keep verification blocked.

### B1. Evidence checklist (fail closed)

Collect/check evidence for:

1. Vendor and product/feed ID; instrument symbol definition, market hours, timezone and DST behavior.
2. Raw timestamps and whether they represent **bar open**, **bar close**, or **publication** time.
3. Historical bar-completion rules, corrections, outages, and availability / ingestion clocks with timezone information.
4. Exact XAUUSD session alignment, holidays, weekend gaps and historical coverage.
5. Historical macro and COT **release times, revisions/vintages, earliest known-at timestamps** before activating those feature families.
6. Licensing / data retention / redistribution constraints and auditable receipt of vendor-backed evidence.

Missing, ambiguous, or contradictory evidence must stay `BLOCKED` or `UNVERIFIED`, never inferred from apparently clean price bars or passing tests.

### B2. Forward holdout preservation

- Keep the existing **precommit-before-parsing**, reference-bound, one-time unseal/score, embargo, failure consumption and retry rejection lifecycle intact.
- Start or prepare prospective same-feed collection **after precommit** with immutable append-only evidence, local receipt time, expected bar time, verified completion time if available, content hash, source identity, and collection status.
- `--holdout-input` remains **status-only** unless the existing authorized one-time path is explicitly used. Never inspect holdout labels for exploratory development.
- Freeze model, feature set, preprocessing, target horizons, costs, splits/embargo, evaluation metrics and selection decision **before** opening a qualifying holdout.
- If no genuinely new authenticated holdout observations are available, implement a readiness/status report and stop there. Never treat an inspected development tail, TradingView request with unknown feed clocks, or synthetic fixtures as real forward validation.

## 5. Testing & verification

Add targeted tests and run the full existing suite. At minimum test:

- Real sandbox route cannot change an `UNVERIFIED` feed to `VERIFIED_PIT` or claim validated performance.
- Causal lag and rolling-window construction at boundary cases; no target/feature overlap after purging.
- Imputation, scaling, feature selection and tuning are fitted only on training folds.
- Macro/COT and unauthenticated cross-asset/misaligned fields cannot enter screened real features.
- Timezones (New York, Bangkok, UTC), DST boundaries, bar-open versus bar-close semantics, missing data, incomplete bars, and timestamp-naive input.
- Dataset fingerprints, unique timestamped folders, manifests, checksums and artifact-size verification.
- Model-card watermark/claim restrictions on every run, including failure/partial outputs.
- Precommit immutability, forward embargo, one-time scoring, failed-attempt consumption, retry rejection, status-only input, and holdout non-disclosure.
- Rerun determinism with synthetic fixtures and a controlled **real-data sandbox** smoke test (where real data exists). Capture clear skip reasons if data are inaccessible.
- `git diff --check` and full test-suite result, with explicit failures, not invented pass counts.

## 6. Implementation boundaries & engineering quality

- Put EDA + feature/PIT/acquisition logic under `src/quant/eda/` and model code under `src/quant/models/` (or adapt to existing equivalent modules, documenting rationale). Keep imports modular and maintain compatibility with current public CLI.
- Use typed, testable, composable functions and deterministic configs. Do not silently change an existing source adapter's timezone or historical data meanings.
- Avoid heavyweight services, unnecessary packaging changes or paid APIs. Feature extraction and training must work offline on local cleaned history; the vendor-evidence path may appropriately remain blocked offline.
- Parallelize independent audits/implementation tasks, not conflicting writes or holdout access. Final integration and release checks are the chief's responsibility.
- No trading/broker connection, order execution, production inference, real-time signal publication, or automatic investment advice.

## 7. Required final deliverables

1. A working command to run **real cleaned XAUUSD exploratory** feature engineering + baseline-model diagnostics, with exact usage and stable defaults.
2. Machine-readable feature catalog, split/label/availability metadata, per-fold metrics, baseline comparisons, model cards and immutable checksummed artifacts.
3. Timestamp-isolated plots at `reports/figures/YYYY-MM-DD_HH-mm-ss/`.
4. Verified-source evidence matrix and prospective holdout status; if externally blocked, list precise missing vendor documents/fields and the human actions necessary.
5. Tests and reproducibility checks with observed results and any failures.
6. Update **only `EDA_MISSION.md`** as the shared narrative memory, with file references, audit decisions, unresolved risks, and the next executable steps.
7. A concise final console/chat report structured as: implementation summary, commands, real-data sandbox outcome, evidence status, tests, blockers, and next steps.

## 8. Acceptance criteria / decision table

| Gate | Required evidence | Status rule |
|---|---|---|
| Engineering sandbox | Runs end-to-end on real cleaned data, deterministic metrics/artifacts, tests pass | May mark `SANDBOX COMPLETE` |
| Data provenance | Vendor-backed feed identity, bar semantics, authenticated completion / availability | Stay `UNVERIFIED` until proven |
| PIT-safe feature matrix | Full `known_at` lineage including macro/COT if used | Stay `BLOCKED` unless proven |
| Forward holdout | Prospective same-feed unseen rows, precommit and embargo satisfied | Stay `NOT AVAILABLE` until actually acquired |
| Verified model evaluation | Proven provenance + PIT + frozen protocol + legitimate forward holdout | `NO-GO` until all pass |
| Trading performance claim | Additional verified executable prices, costs, implementation and independent validation | `NO-GO`; not this phase's goal |

**Required final declaration (unless new real external evidence genuinely changes the state):**

> **Real XAUUSD exploratory feature engineering and baseline model sandbox complete (if tests support it); verified model training NO-GO; trading claims NO-GO.**

## 9. Immediate first actions

1. Read `EDA_MISSION.md` and inspect actual repository code, knowledge sources, CLI and latest manifests.
2. Invoke `$chief-of-staff`; establish independent subagent file ownership and two-track plan.
3. Identify the smallest changes needed to enable **real-data exploratory training** without loosening protected verified/forward gates.
4. Execute implementation, tests and real sandbox run; inspect at least one produced figure and verify output checksums.
5. Record exact observed evidence, unresolved verification needs and the next steps in `EDA_MISSION.md`. Do not stop at a design-only proposal if implementation is feasible.

**Start now. Favor demonstrable, auditable implementation over feature count, model complexity, or optimistic claims.**
