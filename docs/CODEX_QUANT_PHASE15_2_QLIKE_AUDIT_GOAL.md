# Codex Goal — Phase 15.2: QLIKE Validation & Volatility Benchmark Audit

## Mission

Use `$chief-of-staff` to orchestrate a long-horizon, multi-agent audit of the completed Phase 15.2 XAUUSD volatility forecasting experiment.

Verify mathematical correctness, statistical reliability, and reproducibility of Ridge versus EWMA. Determine whether evidence justifies further volatility-model research. This is an **academic exploratory project**, not a live-trading system.

## Existing Evidence (to verify, not assume correct)

- Real, provider-labeled XAUUSD history; historical point-in-time availability is unverified.
- 12 fixed OHLC-derived features, with no feature-level search in the reported run.
- Ridge regression versus EWMA over horizons `h=1,5,20`.
- 5,322 matched horizon-origin observations across the reported comparisons.

| Horizon | Ridge QLIKE | EWMA QLIKE |
| --- | ---: | ---: |
| 1 | -4.557 | -8.554 |
| 5 | -6.579 | -6.911 |
| 20 | -5.077 | -5.394 |

**Lower QLIKE is better**, when computed with the *same* outcome, units, convention, and evaluation origins. These scores favor EWMA descriptively but do not yet establish a statistically reliable advantage.

Existing implementation and context to inspect:

- `src/quant/eda/phase15_2_real_ridge.py`
- `EDA/Final_Report/Forecasting_Handover.md`
- `output/pdf/XAUUSD_Volatility_Baselines_Classroom_Handout.pdf`
- `output/pdf/Complete_EDA_Compendium.pdf`
- `docs/`
- `EDA_MISSION.md`
- `reports/figures/2026-11-07_01-08-42_xauusd_phase15_2_ridge_variance/`

Inspect actual paths and code before changes. If a path is absent, record that fact; do not fabricate evidence or results.

## Non-negotiable Research Policy

1. Status: `ACADEMIC_RESEARCH_ACTIVE` with results labeled `UNVERIFIED_EXPLORATORY_REAL` and `NOT VALIDATED / NOT FOR TRADING`.
2. Missing verified historical PIT evidence does **not** block this exploratory mathematical/model audit. Do not silently change existing verified-mode gates.
3. Respect applicable usage restrictions and preserve attribution; never evade access controls or restrictions.
4. Do not access protected holdout labels or present adaptive development diagnostics as independent validation.
5. No live execution or trading automation.
6. Prevent code-level leakage: chronological splits, train-only transformations/tuning, strict forecast-origin alignment, and label purging/embargo as warranted.
7. Negative results and failed checks are valid deliverables. Do not optimize until a favorable result appears.

## Orchestration and Single Shared Memory

Invoke `$chief-of-staff` as the coordinator. Divide work among specialized subagents with **disjoint file ownership** and parallelize independent tasks. The Chief is responsible for protocol freeze, integration, conflict resolution, and final verification.

Use **`EDA_MISSION.md` as the only shared agent communication, state, decision, experiment-ledger, and long-horizon memory Markdown file**. Only the Chief may write it. Agents report findings to the Chief, not by editing shared memory. Preserve prior Phase 9–15.2 history, append date-stamped checkpoints, and resume from the latest checkpoint after context compaction.

### Agent A — Mathematical Audit

- Locate the exact QLIKE code and convention. A common form is `log(predicted_variance) + realized_variance/predicted_variance`; other forms differing by an outcome-only constant must be identified explicitly.
- Confirm target is **variance**, not standard deviation or volatility, and both target and predictions use identical units/horizon aggregation.
- Check positivity, variance floors, clipping, NaNs/infinities, zero targets, and sensitivity to floors.
- Independently recalculate row-level losses with a separate reference implementation and compare within explicit tolerances.
- Investigate unusually large h=1 QLIKE differences for alignment or numerical mistakes without assuming an error exists.

### Agent B — Statistical Validation

- Recompute paired QLIKE deltas only on identically aligned forecast origins and realized targets.
- Report mean paired difference (Ridge minus EWMA), effect size, valid sample count, and uncertainty.
- Use block-bootstrap or another defensible dependence-aware procedure; document block size choices and sensitivity.
- Account for overlapping forward labels for h=5/h=20 and clustering across folds where needed.
- If comparing multiple horizons or variants, report the comparison family and multiplicity cautions.
- Do not claim independent confirmation from resampling the same adaptive development history.

### Agent C — Prediction and Model Audit

- Reconstruct Ridge/EWMA forecast arrays, split boundaries, data filtering, and overlap rules.
- Verify every feature uses information at or before the designated forecast origin under the explicit academic timing assumption.
- Verify train-only scaling, hyperparameter selection, baseline fitting, and no accidental reuse of future labels.
- Confirm identical target values and evaluation rows across models, per horizon.
- Identify model misspecification (e.g., negative raw Ridge variance forecasts) and document handling without post-hoc tuning on the evaluation set.

### Agent D — Knowledge Review and Next-Hypothesis Design

- Read `output/pdf/Complete_EDA_Compendium.pdf`, `docs/`, forecasting handover, and relevant prior mission checkpoints.
- Extract only hypotheses justified by existing data and findings.
- Consider EWMA decay estimation, HAR-style proxies from daily returns or ranges, and GARCH family as possible next-stage candidates.
- Never label a daily proxy as true high-frequency realized variance.
- Return a **frozen, bounded proposed Phase 15.3 protocol**, not an unbounded search.

### Agent E — Integration, Testing, and Reporting

- Add focused tests for QLIKE math, units, floor cases, prediction alignment, fold boundaries, horizon aggregation, and reproducibility.
- Run the entire repository test suite and `git diff --check`; report exact commands, counts, and failures.
- Produce accessible plots of per-horizon paired loss, cumulative loss differences, interval estimates, and fold coverage where meaningful.
- Save a run summary, metric tables, code/config fingerprints, hashes and sizes in a manifest.
- Inspect generated plots and verify all manifest entries.

## Execution Plan

1. **Inspect:** map project structure, identify previous protocol, data contracts, methods, labels, and any existing test failures.
2. **Freeze protocol:** write a compact audit specification to the existing `EDA_MISSION.md` before inspecting new comparisons: matching keys, loss convention, tolerances, uncertainty method, and thresholds.
3. **Delegate:** launch independent audits; avoid simultaneous edits to the same file.
4. **Implement & test:** apply minimal, reviewable corrections if defects exist; preserve historical artifacts and document corrections instead of silently overwriting them.
5. **Reproduce:** run the audit twice with the same inputs/seed and compare metrics, row alignment, folds, and artifact hashes. Timestamp/path metadata can differ; record deterministic content checks precisely.
6. **Review:** consolidate findings, compare to the frozen protocol, and explicitly state remaining uncertainty.
7. **Checkpoint:** append final status, decisions, artifact paths, blockers, and next actions to `EDA_MISSION.md`.

## Repository and Artifact Rules

- Application code: `src/quant/eda/` and `src/quant/models/` (follow the existing module structure).
- Tests: existing `tests/` hierarchy; avoid unnecessary framework changes.
- Figures, diagnostics, and reports: `reports/figures/YYYY-MM-DD_HH-mm-ss_xauusd_phase15_2_audit/` with collision-safe suffix if needed.
- Include `manifest.json` with checksums and sizes, `run_summary.json`, reference-vs-production QLIKE verification, paired-difference metrics, and relevant figures.
- Do not create separate shared-agent memory files or rewrite earlier Phase 15.2 runs.

## Acceptance Criteria

- [ ] QLIKE formula and variance units independently verified.
- [ ] Matched row and target alignment rechecked for each horizon.
- [ ] Ridge and EWMA forecast validity and preprocessing audited.
- [ ] Dependence-aware paired-loss intervals and limitations documented.
- [ ] Tests cover numerical corner cases and temporal leakage regressions.
- [ ] Full repository tests run and results reported honestly.
- [ ] Deterministic rerun checks and all manifest hashes verified.
- [ ] Figures inspected and classroom-safe research summary created.
- [ ] `EDA_MISSION.md` updated by the Chief alone with findings and final decision.

## Final Decision

Return **exactly one** of:

- `CONTINUE_VOLATILITY_MODEL_EVOLUTION` — math and alignment are sound, and a bounded new research question is justified (not a claim of profit or validation).
- `FIX_EVALUATION_PIPELINE` — a material correctness issue requires repair before comparisons can be interpreted.
- `STOP_NO_NEW_EVIDENCE` — no new justified research hypothesis remains under the available inputs.

If continuation is justified, draft but **do not automatically execute** a frozen Phase 15.3 protocol covering EWMA, HAR-style daily volatility proxies, and GARCH-family candidates. The Phase 15.2 task is an audit, not unrestricted new model search.

**Start by inspecting the repository, invoke `$chief-of-staff`, and perform the implementation and verification. Do not stop at a proposal.**
