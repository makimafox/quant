# Codex Master Goal — Phase 15.3
## Fair-Information-Cutoff Volatility Benchmark & Controlled Model Evolution

**Execution:** Long-horizon Codex task, orchestrated with `$chief-of-staff`  
**Purpose:** Academic quantitative-finance research and classroom presentation; no live trading  
**Primary market:** Daily XAUUSD  
**Research classification:** `UNVERIFIED_EXPLORATORY_REAL`  
**Shared agent memory:** `EDA_MISSION.md` — the **only** shared Markdown file used for task communication, decisions, experiment ledger, and checkpointing

---

## 0. Non-negotiable intent

**Implement and execute a FAIR-CUTOFF comparison before expanding the model family.** The Phase 15.2 audit independently reproduced QLIKE scores but found an unfair information-set difference: the saved Ridge feature panel ends at **t−1**, whereas EWMA incorporates the observed return through **t**. Consequently the previous Ridge-vs-EWMA ranking does **not** isolate model quality under equal information.

Repair the timing protocol, rerun a matched empirical comparison, then—only if the integrity gates pass—run a bounded, prespecified volatility model study. Never simply relabel the old result as fair.

The user explicitly permits exploratory modeling on existing real, scraped/warehouse data without authenticated historical vendor/PIT metadata; this is **not** permission to ignore temporal leakage, claim historical availability was verified, or acquire/redistribute content contrary to applicable terms. Avoid recurring external PIT-source investigation as a blocking prerequisite for the classroom **exploratory** run. Do not scrape new data or introduce GVZ dependencies.

### Source-grounded facts to preserve

From `output/pdf/XAUUSD_Volatility_Baselines_Classroom_Handout.pdf` (8-page, 7 Nov 2026 version) and the Phase 15.2 audit:

- Baseline warehouse study: **2,076** real daily XAUUSD OHLC rows, provider-labeled `tradingview` / `OANDA:XAUUSD`; interval **2016-11-06 through 2024-11-19**, exclusive cutoff **2024-11-20**. Labels do not authenticate provider identity or historical availability.
- Target for each forecast origin **t** and horizon **h ∈ {1, 5, 20}**: cumulative **unannualized realized variance** `y[t,h] = sum_{j=1}^h (log(C[t+j]/C[t+j-1]))**2`.
- Three expanding chronological outer folds per horizon; purge training labels overlapping evaluation periods. Older inner-fold scaffolding was not necessarily used by every baseline; inspect rather than assume.
- Phase 15.2 fixed-panel Ridge: 12 engineered OHLC features, training-fold-only median imputation/scaling, log-variance fit, exponentiation to positive variance; `alpha ∈ {0.1, 1, 10}` selected by inner-fold QLIKE.
- Matched saved forecasts: **5,322** horizon-origin rows; Phase 15.2 QLIKE Ridge `[-4.557, -6.579, -5.077]`, EWMA(0.94) `[-8.554, -6.911, -5.394]` at h=1/5/20. These are **historical, mismatched-cutoff** results, not Phase 15.3 outcomes.
- Audited Ridge-minus-EWMA mean QLIKE deltas: `[3.997, 0.331, 0.317]`; at h=1 the median is `-0.202`, and a shock-period observation materially affects the mean. Bootstrap intervals describe adaptive development evidence, not independent confirmation.
- No synthetic X/y in empirical metrics; synthetic fixtures are permitted only for software/invariant tests.
- Phase 15.2 repository tests: **331 passed, 1 intentionally skipped** (historic checkpoint; rerun current tests).

**Do not fabricate or assume current repository implementation details beyond these reported facts.** First inspect code, datasets, reports, and docs. If artifacts disagree, preserve evidence, document discrepancy, and use the actual repository state.

---

## 1. Definition of success

Produce a reproducible, empirically run comparison of **fixed EWMA(0.94)**, **training mean**, **rolling-20**, **GARCH(1,1)**, **fixed-panel Ridge**, and a **daily HAR-style Ridge proxy**, with:

1. One identical, explicitly documented **after-close forecast origin** and **information cutoff t** for every model, including input transformations and fit/forecast recursion.
2. Identical target `y[t,h]`, forecast-origin keys, data snapshot, outer folds and predeclared evaluation subset for every model that is included in a *paired* metric. If a model cannot forecast a row, report availability and analyze common intersection; **never silently fill missing forecasts**.
3. Per-horizon variance-unit consistency: strictly positive cumulative variance predictions for h=1/5/20; no cross-horizon comparisons of raw QLIKE values.
4. Correct chronological fitting, label purging, train-only preprocessing, and reproducible model/hyperparameter selection.
5. Independently checked QLIKE and paired uncertainty estimates, with shock sensitivity and model-failure diagnostics.
6. Transparent negative findings; no requirement that any model wins, that a feature is selected, or that research continues despite poor evidence.
7. A classroom-ready reproducible report, figures, tests and verifiable manifest, plus a concise checkpoint in `EDA_MISSION.md`.

**Result labels:** `UNVERIFIED_EXPLORATORY_REAL`, `NOT INDEPENDENTLY VALIDATED`, `NOT FOR TRADING`.

---

## 2. Chief-of-staff orchestration and file discipline

Invoke `$chief-of-staff`. Delegate narrowly scoped subtasks to parallel agents when dependencies and file ownership make it safe:

| Agent | Ownership / Deliverable | Must not do |
|---|---|---|
| Protocol & Data Agent | Inspect real dataset, define `forecast_origin`, time/target contracts and matched folds; build invariant tests | Modify model metrics to force parity |
| Forecast Agent | EWMA, rolling, mean, GARCH and multistep variance-forecast conventions | Access future realized returns for an origin |
| Feature & HAR Agent | Correct Ridge feature cutoff and daily HAR-style proxy with causal trailing 1/5/20 features | Treat daily proxy as intraday RV; search unrestricted features |
| Independent Audit Agent | Reference QLIKE, paired keys, loss concentration, interval construction | Reuse production scorer as sole independent implementation |
| Integration & Presentation Agent | CLI, run artifacts, figures, full tests, handout/report updates | Edit `EDA_MISSION.md` directly |

**Single shared memory protocol**

- Chief is sole writer to `EDA_MISSION.md`; agents communicate findings via their final response to chief (not by editing shared MD).
- Do not create `AGENT_NOTES.md`, `PROGRESS.md`, `MEMORY.md`, or another communication/checkpoint Markdown file. Existing domain handovers and classroom materials may be updated as deliverables, not used as agent message buses.
- Chief records: status, exact files owned, frozen protocol fingerprint, decisions with rationale, dataset/split fingerprints, experiment ledger, known blockers, tested claims, next action and recovery instructions.
- Before a long context compaction, handoff, or resumed session, read the latest checkpoint; preserve historical Phase 9–15.2 entries, including negatives.
- Avoid simultaneous edits to common files. Split commits or changes by file ownership; integrate serially and re-run checks.
- Avoid unnecessary dependencies, package installations, network access and large unbounded searches. Inspect installed capabilities first.

---

## 3. Phase A — Repository and evidence audit (NO fitting yet)

Inspect at minimum:

- `EDA_MISSION.md`
- `output/pdf/XAUUSD_Volatility_Baselines_Classroom_Handout.pdf`
- `output/pdf/Complete_EDA_Compendium.pdf` if present
- `docs/` and `EDA/Final_Report/Forecasting_Handover.md`
- `src/quant/eda/phase15_1_real_baseline.py`
- `src/quant/eda/phase15_2_real_ridge.py`
- Existing tests for time cutoffs, targets, Ridge, EWMA, GARCH, QLIKE and reporting
- Existing saved Phase 15.1–15.2 fold/forecast tables, manifests, dataset snapshots and source metadata

Record exact model inputs and return-index conventions. Confirm whether the warehouse snapshot is accessible, and verify digest and rows before running. Do not replace it with a different snapshot without a versioned protocol amendment and a new run identity.

**Gate A:** If data or original code is unavailable, complete code/protocol work and synthetic tests but report `BLOCKED_LOCAL_DATA_OR_REPRODUCTION` for the empirical comparison; do not invent results.

---

## 4. Phase B — Frozen, same-information-cutoff forecasting protocol

### 4.1 Origin and source observations

- Define **t** as the latest completed daily bar observable at the assumed *after-close* forecast origin. The market's actual historical completion/availability time is **unverified**; state that explicitly. Do not rename this assumption `VERIFIED_PIT`.
- Every forecast model may use returns, OHLC and transforms from indices **≤ t**, never `t+1` or later. Create a shared pure `as_of_origin(t)` API or equivalent, with an audit trail of `max_source_index` for each feature/model prediction.
- Correct Ridge's old t−1 asymmetry without accidentally adding a second lag or consuming future values. Inspect exactly how existing lagged features are defined; transform consistently so all models see **the same cutoff**, not necessarily identical feature columns.
- If a specific historical date/bar is not complete under the chosen assumption, exclude it deterministically; document the rule. Do not infer original publication clocks from download time.
- Explicitly audit weekends, missing market dates, duplicate date labels, timezone conversions and varying daily session close. The row-index horizon means **h future observations**, not necessarily h calendar days.

### 4.2 Target and metric

- Freeze `r[t] = ln(C[t]/C[t-1])` and `y[t,h] = Σ_{j=1..h} r[t+j]^2`.
- `y[t,h]` is **cumulative, non-annualized variance**. Keep units identical for all models: no mixing square-root volatility with variance, annualized with daily, or daily one-step variance with h-step cumulative variance.
- Exclude origins whose future target would cross the frozen exclusive study cutoff. Never query/reconstruct target labels during forecasting.
- Use **one prespecified QLIKE convention**, e.g. `L(y,f) = log(f) + y/f` for `f > 0`, and document it. Negative QLIKE is normal. Any positivity floor must be defined in the frozen protocol and derived only from permissible training data or a prespecified constant; report floor-hit frequencies and sensitivity. Do not clip labels merely to improve model scores.
- Record RMSE/MAE on matched variance scale as secondary metrics. Restrict numeric comparisons to **within a horizon**.

### 4.3 Multistep forecasts

- EWMA: clarify initialization, λ=0.94, time recursion, and what future conditional variance is assumed without observing future returns. Compute **sum of predicted future daily variances** for each horizon; do **not** use realized future returns to advance the recursion.
- Rolling-20 and persistence: explicitly state horizon scaling/forecast definition and implement causally.
- GARCH(1,1): fit only permitted training history, choose distribution (Gaussian or Student-t) only from training data if retaining prior BIC rule, then use its legitimate h-step conditional variance forecast summed across horizons. Forecast state at t may incorporate observations through t without refitting on evaluation labels. Handle solver failures deterministically and disclose failures—no optimistic substitutions.
- HAR-style Ridge: use **daily trailing squared-return or OHLC-based variance proxies**, with windows 1, 5, 20 (or exactly specified predeclared transformations), and fit a target-specific positive variance predictor. This is **HAR-style on daily proxies**, not intraday-measured realized variance. Define whether forecast uses direct per-horizon regression or a genuine recursive one-step model; do not mix schemes implicitly.
- Fixed-panel Ridge reference: preserve the prespecified 12-feature panel where feasible, with the newly standardized t cutoff. Document any feature that cannot be shifted consistently instead of silently dropping or adding predictors.

**Gate B:** Automated fixture tests must show the maximum source timestamp/index used by **every prediction model** is ≤ t and every label's source indices are strictly > t; demonstrate that modifying data after t leaves the forecast at t unchanged. If violated, stop empirical scoring and fix first.

---

## 5. Phase C — Matched chronological experiment

- Freeze the exact real warehouse snapshot/digest and experiment definitions **before** viewing Phase 15.3 scores.
- Use expanding outer folds (target 3 where supported) with chronological evaluation and an **inner** chronological training-only protocol for all models that require tuning. If an older baseline had a fixed parameter, keep it fixed as predeclared; avoid unfair exhaustive tuning of only one candidate.
- At each fold, fit only on observations whose **full label intervals are resolved by the training cutoff**; purge h-overlapping training labels before evaluation; describe whether a gap/embargo is needed and apply it correctly rather than blindly discarding data.
- Train-fold-only: median imputation, scaling, log transforms/target floors, GARCH distribution selection, Ridge alpha selection and any other learned statistic. No cross-fold fitted preprocessing.
- For Ridge: keep `alpha ∈ {0.1,1,10}` unless justified and frozen before scoring; do not tune on outer evaluation. For HAR-style Ridge: keep a small frozen alpha grid. Fixed EWMA λ=0.94 must remain untuned in primary benchmark; optional tuned-EWMA is a separate secondary experiment and requires nested validation.
- Train-time availability: a model parameter fit from outcomes ending after the origin, or training fold boundary, is invalid even if its input features were lagged.
- Create exact keys `(dataset_id, horizon, fold_id, origin_index/date, target_end_index/date)`; ensure uniqueness, consistent target values, and identical matched forecast-origin keys for all reported paired results. Report unpaired coverage separately.
- Keep the previously studied development data identified as **adaptive development**, never an untouched holdout. Do not inspect a protected holdout.

**Gate C:** Fail the run if duplicate keys, target mismatches, noncausal feature indices, nonfinite metrics, or hidden missing predictions appear. Do not select a winning model from an unmatched subset.

---

## 6. Phase D — Independent numerical and statistical audit

### 6.1 Arithmetic and numerical tests

- Independently implement QLIKE in tests/audit module (not simply importing production loss code). Check hand-calculated toy cases, zero targets, tiny/large forecasts, monotonicity in forecast quality for fixed target where relevant, and floor behavior.
- Verify QLIKE convention and scaling against per-row score archives. Verify horizon aggregation using a tiny deterministic return path with explicit expected values.
- Compare paired losses `d[t,h] = L_model[t,h] − L_EWMA[t,h]` so **positive deltas favor EWMA**; retain per-fold and pooled means, medians and tail diagnostics.
- Audit the previously observed h=1 shock sensitivity: largest individual contributions, top-1/top-5 loss shares, median vs mean, and remove-one-shock sensitivity as **descriptive stress tests**, not alternate score-selection rules.

### 6.2 Uncertainty and repeated-testing discipline

- Use prespecified moving-block bootstrap or another defensible dependence-aware method for paired losses, stratified by outer fold as needed. Block length must account for serial dependence and overlapping h-step labels; report chosen lengths and sensitivity (e.g. h=1: 5/9; h=5: 10; h=20: 20/40, adjusted as defensible).
- Report 95% intervals on **paired loss differences**, with simultaneous/familywise adjustment across the primary model–horizon comparisons. Do not treat a confidence interval as a guarantee of independent validation.
- Produce fold-level diagnostics and sign consistency; mark inconclusive findings clearly. Account for development reuse and the multiple model/target decisions from earlier phases.
- Shuffled-target and future-perturbation controls are **sanity checks**, not proof that leakage is absent.

**Gate D:** If QLIKE reference calculations, unit checks or joined keys disagree, label `FIX_EVALUATION_PIPELINE` and do not promote any performance ranking.

---

## 7. Phase E — Bounded, evidence-led model evolution

Only after A–D pass:

**Primary fixed comparison (one frozen panel):** training mean, rolling-20, fixed EWMA(0.94), GARCH(1,1), fixed-panel Ridge, HAR-style Ridge, at h=1/5/20. Keep complexity comparable and tune only using inner folds.

**Optional secondary hypotheses** (maximum TWO total, predeclare and count toward research budget):

1. A training-fold-tuned EWMA decay benchmark to assess whether fixed 0.94 was a disadvantage; label separately from primary.
2. One interpretable HAR variance transformation or asymmetric GARCH variant only when `docs/`, the Compendium, or existing EDA provides a specific rationale and required package is already available. No GVZ, no intraday co-jump, no new external-source acquisition.

Do not launch unbounded feature mutation or select configurations from the protected holdout. Document feature lineage and all rejected/failed hypotheses. If no credible gains emerge, return `STOP_NO_EVIDENCE` or `RESEARCH_NEGATIVE_RESULT`; a negative result counts as successful academic research.

---

## 8. Implementation locations and artifacts

Inspect existing architecture and reuse its public modules instead of writing duplicate standalone experiments where possible.

- Core logic: `src/quant/eda/`, and `src/quant/models/` if the project already organizes estimators there.
- CLI/entry point: reuse existing conventions; add a discoverable Phase 15.3 run command such as `python -m quant.eda.phase15_3_run` **only if consistent with repo**.
- Tests: existing `tests/` conventions, with focused timing/target/QLIKE/forecast/fold/reproducibility tests.
- Run output: `reports/figures/YYYY-MM-DD_HH-mm-ss_xauusd_phase15_3_fair_cutoff/` (collision-safe suffix).
- Mandatory artifacts: frozen `protocol.json`, data/split fingerprints, `run_summary.json`, exact matched prediction table, fold and model metrics, paired-loss report and intervals, feature/model cards, `manifest.json` with SHA-256 hashes and sizes, and plots.
- Plots: model QLIKE by horizon (clearly warning against cross-horizon interpretation); paired loss by fold; loss-tail concentration; forecast vs realized variance for a fixed illustrative chronological segment; fold coverage.
- Update the existing classroom handout `output/pdf/XAUUSD_Volatility_Baselines_Classroom_Handout.pdf` **only after empirical run is verified**; visually check every changed PDF page and preserve distinction between historical Phase 15.2 and new Phase 15.3 results. Update `EDA/Final_Report/Forecasting_Handover.md` with exact run instructions and limitations if present.

No additional agent-memory markdown files. Domain report artifacts and existing handovers are allowed; only `EDA_MISSION.md` is the coordination/memory MD.

---

## 9. Verification and acceptance checklist

Implement the tests, then run:

1. Target arithmetic and feature future-perturbation invariant checks.
2. Per-model same-cutoff index assertions and positive h-step cumulative variance tests.
3. Fold purging and train-only-fitting checks (especially overlapping h=5/20 labels).
4. Matched-key and target equality checks for each evaluated forecast.
5. Independent QLIKE reference tests, shock/floor sensitivity, bootstrap determinism.
6. Repeat-run comparison with identical seed and frozen source snapshot: matching core metrics, folds, prediction arrays and plots (excluding allowed run-specific metadata).
7. Full repository test suite, using existing preferred invocation; if applicable: `PYTHONPATH=src ./.venv/bin/python -m unittest discover -s tests -v`.
8. `py_compile` for changed Python sources, `git diff --check`, whitespace scan, manifest hashes and sizes, and visual figure/PDF inspection.

Do not call completion if any data-integrity gate fails; correct problems or report the exact blocker with evidence. If only a noncritical figure fails, retain testable code changes, disclose and fix within this run if possible.

---

## 10. Final answer and stop conditions

End with a brief report containing:

- Data source snapshot and rows; common cutoff definition; horizons and target units.
- Model coverage and matched forecast row counts per horizon.
- Actual Phase 15.3 QLIKE/secondary metrics and paired interval results (**never reuse Phase 15.2 numbers as if new**).
- Whether any apparent gain survives fold consistency and dependence-aware uncertainty; note outlier sensitivity.
- Completed tests/known failures, two-run reproducibility, manifest verification, run artifact paths, and handout changes.
- Research status **`UNVERIFIED_EXPLORATORY_REAL` / `NOT INDEPENDENTLY VALIDATED` / `NOT FOR TRADING`**.
- Latest summary written by chief in `EDA_MISSION.md`.

Final decision MUST be exactly one:

- `CONTINUE_BOUNDED_MODEL_EVOLUTION` — integrity gates pass and a *distinct preregistered* research question remains.
- `RESEARCH_NEGATIVE_RESULT` — fair comparison completed; no robust gain.
- `FIX_EVALUATION_PIPELINE` — faulty cutoff, target, loss or fold audit.
- `BLOCKED_LOCAL_DATA_OR_REPRODUCTION` — required local source or records not available.

**Do not substitute `BLOCKED_EXTERNAL_EVIDENCE` for an exploratory academic run solely because historical provider PIT clocks are unknown.** Keep verified PIT and trading claims NO-GO, and never imply that academic intent itself grants data licensing rights.

**Start now:** read `EDA_MISSION.md`, examine existing code and evidence, freeze the Phase 15.3 fair-cutoff protocol, delegate bounded independent work, implement, run focused then full tests, execute the reproducible empirical comparison if local data is present, and update only the single shared checkpoint. Do not stop after writing a plan.
