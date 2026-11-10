# CODEX QUANT — PHASE 30 MASTER GOAL
## Certified-artifact Model Failure Attribution, Robustness & Research Interpretation

**Agent:** `$chief-of-staff` (orchestrator); delegate narrow, independent read-only subagents where possible.  
**Scope:** ^GSPC variance, Phase 28.2 fixed offline study, with historical XAUUSD evidence used only as contextual comparison.  
**Primary decision:** Explain *where and how* Ridge incurred greater saved QLIKE loss than EWMA(0.94) under the frozen development protocol; do **not** try to make Ridge win.  
**Source of empirical observations:** **Preserved Phase 28.2 paired forecast CSV and certified accompanying artifacts only.** No new market data queries.

## 0. Non-negotiable history and evidence levels

- Phase 28.1 froze four features: `squared_return`, `realized_variance_5`, `realized_variance_20`, `volatility_of_variance_20`; cumulative forward realized variance target on native observations at h=1/5/20.
- Phase 28.2: 2,513 source rows through 2026-11-05; 3,727 matched OOF rows (h=1: 1,246; h=5: 1,244; h=20: 1,237). Ridge vs EWMA(.94) mean paired QLIKE differences: +4.591, +0.611, +0.301 (Ridge minus EWMA). Preregistered improvement gate failed on all horizons. Decision `BOUNDED_OFFLINE_NEGATIVE_RESULT` is immutable.
- Phase 29 failed row-score reconciliation; historical failing row and exact magnitude were not saved. Its 11 quarantined outputs are not validated empirical evidence and must never be read as metrics or inputs.
- Phase 29.1's current replay matched saved scores but its independent audit trail was uncertified. Phase 29.2 certified 7,454 row QLIKE scores and 3,727 paired differences using two independent replays (zero error), and reproduced frozen bootstrap bounds. Historical Phase 29 failure cause remains unknown.
- Phase 21 ledger SHA matched the saved anchor in Phase 29.2 repeated file reads, but logical SQLite chain was **not** inspected; earlier discrepant hash report remains unexplained. Phase 24 ledger remains absent. **Do not merge ledger status into model-evidence certification.**
- Source-level completeness, provider identity/clock, historical point-in-time semantics and untouched holdout are not independently established. All diagnostics are **post-hoc exploratory explanations of saved development-sample forecasts**, not independent confirmation or causal mechanism identification.

## 1. Hard safety and scope constraints

1. No PostgreSQL queries, provider fetches, Airflow or scheduler work; no opening/writing SQLite ledger files. Only reference previously preserved SHA anchors without touching ledger if not necessary.
2. No new fit/refit, nested optimization, tuning, candidate models, feature families, target construction, or historical forecast edits. No new forecast commitments, QLIKE-derived selection or promotion.
3. Use existing paired forecast rows; do not read Phase 29 quarantined placeholders, except their quarantine *index* to verify exclusion. Do not alter historical Phase 28.2/29/29.1/29.2 files or their manifests.
4. Never change the Phase 28.2 frozen QLIKE formula, floor `1e-12`, horizon semantics, original CI calculations, row identities or 1e-12 reconciliation threshold to obtain a pass.
5. Preserve positive/negative original findings. No cherry-picking time windows, outlier deletion, or new multiple-testing-adjusted significance claims from post-hoc exploration.
6. Existing dirty worktree is not license to reset, clean or commit. Save **new** artifacts in a new timestamped Phase 30 run directory. Keep `EDA_MISSION.md` as the **only shared Markdown agent memory**, sole-writer Chief. Agents use scratch outputs and report evidence to Chief; do not create competing shared memories.
7. Any numerical discrepancy or uncertified input triggers fail-closed gating; write a failure record, with no fabricated graphs or filler metric CSVs after STOP.

## 2. Required evidence locations and inventory

Read existing reports and the exact manifests:

- `EDA/Final_Report/Phase28_2_GSPC_Variance_Execution.md`
- `EDA/Final_Report/Phase29_Cross_Asset_Baseline_Failure_Attribution.md`
- `EDA/Final_Report/Phase29_1_QLIKE_Provenance_Audit.md`
- `EDA/Final_Report/Phase29_2_Independent_Evidence_Certification.md`
- Phase 28.2 run: `reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/`
- Phase 29 run: `reports/figures/2026-11-09_11-54-44_phase29_baseline_failure_attribution/` (quarantine **index only**)
- Phase 29.1 run: `reports/figures/2026-11-09_12-42-54_phase29_1_qlike_provenance_audit/`
- Phase 29.2 run: `reports/figures/2026-11-09_14-00-00_phase29_2_independent_certification/`

Discover and list files **actually present**, confirm recorded manifest SHA-256 and byte sizes; don't invent absent names. At minimum verify Phase 28.2 `paired_forecasts.csv`, `fold_metrics.csv`, `model_results.json`, `frozen_protocol.json`, and Phase 29.2 certification artifacts. Record exact paths/hash/producer/status and the formula used. Read `EDA_MISSION.md` for prior decisions.

## 3. Autonomous execution and delegation

Chief may delegate:

- **Evidence and provenance agent:** inventory, hash checks, exclusion of quarantined outputs, code-vs-artifact contract; no statistics.
- **Loss decomposition agent:** verify row scores using independent arithmetic, compute fold/horizon effects and top-loss concentration from certified CSV only.
- **Numerical/forecast agent:** inspect forecast/actual scale, extremes, clipping/floor, signed over/under prediction; no fitting.
- **Cross-asset context agent:** summarize historical XAUUSD findings with traceable original artifacts, clearly mark non-comparability; no cross-source pooled statistics.
- **Skeptical reviewer:** independently reproduce summary values from authorized rows, check boundary conditions, selective presentation and interpretation. Must not simply attest manifest hashes.

Parallelize only independent read-only work; Chief integrates and resolves discrepancies, writes shared checkpoint and final decision. Limit to **one primary diagnostic run + at most two targeted verification passes for concrete discrepancies**, not an unconstrained autonomous search.

## 4. Gate A — Certified baseline and dataset reconciliation (mandatory before any diagnosis)

1. Check all required manifest files and Phase 29.2 independent certification. Reject any artifact not anchored and verified.
2. Verify 3,727 unique keys `(horizon, outer_fold, origin_date, target_end_date)`, horizon counts 1,246/1,244/1,237; rows sorted and no missing, duplicate, nonfinite or invalid values.
3. Recompute `QLIKE(y,f) = log(max(f, 1e-12)) + y/max(f, 1e-12)` independently from `actual_rv`, `ridge_forecast`, `ewma_forecast` as binary64; compare **all** row-score and paired-difference fields with saved values at frozen tolerance 1e-12; report maxima, exact first failing row key, raw values and calculation path if any mismatch.
4. Reproduce original pooled per-horizon Ridge-minus-EWMA means and original uncertainty bounds using the original contract or certified Phase 29.2 record. Do **not** assert exact bootstrap reproduction unless independently run and matched; avoid expensive bootstrap duplication if Phase 29.2 review sufficiently certifies it, but disclose which evidence is reused.
5. If no certified paired rows or any unresolvable mismatch: STOP with `BLOCKED_EVIDENCE_INTEGRITY` and issue only gate-failure artifacts, not diagnostics.

## 5. Gate B — Descriptive failure attribution (no fitting)

Perform all analyses on the fixed, matched row population. Preserve original rows intact. Report exact denominators, horizon, fold and origin date for every statistic. Use tables/graphs only when derived from verified rows.

### B1. QLIKE loss distribution and concentration

- Compute per-horizon distribution of signed paired loss `delta = ridge_qlike - ewma_qlike`: mean, median, relevant quantiles, SD, fraction of rows with delta > 0, = 0, < 0. Do not confuse win fraction with mean QLIKE.
- Rank positive contributions to the **total signed pooled mean** by absolute contributor; show top 1, 5, 10 rows and top 1%/5% contributions, with origin date/fold/horizon and same-row target/forecasts. A signed total may be offset by negative deltas; state how shares are calculated and if the denominator is near zero.
- Report positive and negative subtotal contributions separately; document whether a small number of rows dominate. May compute diagnostic winsorization/leave-top-k-out *as counterfactual sensitivity only*, never replace preregistered results or change model selection.
- Detect overlapping horizons and clustered dates (h5/20 targets overlap); avoid describing those rows as independent events.

### B2. Magnitude, calibration and numerical mechanism

- Evaluate ratios `ridge_forecast / max(actual_rv, small_epsilon)` and `ewma_forecast / max(actual_rv, small_epsilon)` with transparent denominator policy; also absolute log forecast-to-realized differences where valid. Report fractions over- and under-predicting and scale of errors, with per-horizon breakdown. Do not interpret prediction/target ratios as calibrated probabilities.
- Inspect near-zero target regimes, extreme targets, exceptionally high/low forecasts and their contribution to QLIKE. Count floor activations and extremes; distinguish in-sample computed values from original scoring floor.
- Use identities of `log(f)` and `y/f` QLIKE components to decompose row differences: `log(f_R/f_E) + y(1/f_R - 1/f_E)` on the same row; verify decomposition numerically. Explain whether large loss gaps stem from forecast scale relative to realized variance, conditional on observed rows.
- No inference that a feature or coefficient *caused* failure unless coefficient outputs and causal evidence actually support that conclusion. No retraining to inspect coefficients.

### B3. Fold, time and horizon stability

- Report all 3 outer folds × 3 horizons: row count, mean/median paired delta, loss sign share and concentration, clearly identifying changed sample composition by horizon.
- Plot calendar-time diagnostics using saved origin dates and rolling descriptive summaries; window choice is **predefined for visualization** (e.g. 20 and 60 origin observations), not optimized for significance. Identify clusters by dates without converting them to causal market narratives.
- Compare h1, h5, h20 using matched available subsets if feasible. State that QLIKE values/targets are on different horizon scales; avoid pooling raw absolute QLIKE across horizons or claiming horizon differences without common sample and appropriate units.
- One-shot sensitivity: show results with top 1 and top 5 positive paired-delta rows masked, plus the full-sample baseline unchanged. Label explicitly POST-HOC.

### B4. Cross-asset context (secondary, conditional)

- Only if previously verified historical XAUUSD artifacts are present, compare **patterns of failure** (tail dominance, underprediction, forecast magnitude, baseline stability) with Phase 15.3 findings; preserve original asset/fold/horizon/protocol labels.
- Do **not** combine XAUUSD and ^GSPC QLIKE scores; do **not** assert common market mechanisms or independent replication.
- If evidence is not sufficient, output `NOT_COMPARABLE` rather than a speculative chart.

## 6. Gate C — Statistical and interpretive controls

- Keep original Phase 28.2 improvement gate and CI decision unchanged. Distinguish previously certified preregistered testing from every new post-hoc descriptive calculation.
- Address asymmetric QLIKE sensitivity to low forecasts when realized variance is large; distinguish tail-driven mean versus broad underperformance via medians, sign shares and concentration, **without** claiming generalized predictive superiority.
- Account for temporal dependence and target overlap in interpretation; do not treat rows as IID.
- Enumerate dataset reuse/adaptive research risk: previous XAUUSD phases, Phase 22/23 EDA, Phase 27 readiness choices, Phase 28.2 fitted protocol, Phase 29 aborted diagnostics. No new confirmatory hypothesis or familywise CI is allowed without a separately preregistered future study.
- Assess numerical and data-provenance limits: yfinance identity and interval unverified, historical PIT absent, untouched holdout unproven, no bar availability clocks. Do not call any empirical result live/prospective.
- Distinguish `OBSERVED`, `DERIVED`, `POST_HOC_HYPOTHESIS`, `UNKNOWN`, `NOT_COMPARABLE` in evidence ledger.

## 7. Gate D — Independent skeptical verification

Reviewer must independently read certified paired rows and reproduce selected critical diagnostics **without importing the producer's diagnostic function**:

- counts and key uniqueness;
- all-horizon mean deltas;
- top 5 signed contribution rows and concentration metric;
- the QLIKE decomposition on at least the largest discrepancy row and a deterministic sample;
- 3×3 fold table;
- absence of original-score changes.

Reviewer records exact paths, key/value differences and signed verdict. Hash-only reviews do not count. If review fails, mark `DIAGNOSTICS_UNCERTIFIED`, preserve the failure evidence and do not promote narrative conclusions.

## 8. Gate E — Deliverables and manifest

Create directory `reports/figures/YYYY-MM-DD_HH-mm-ss_phase30_model_failure_attribution/` with minimally:

- `source_evidence_index.json` — paths, SHA-256, data access scope, Phase 29 quarantined exclusions
- `gate_a_reconciliation.json` — scores, counts, first mismatch if any; fail-closed status
- `paired_loss_distribution_by_horizon.csv`
- `tail_contributions_by_horizon.csv`
- `fold_horizon_attribution.csv`
- `forecast_scale_diagnostics.csv`
- `posthoc_sensitivity.csv` — optional only if evidence supports valid calculations
- `qlike_component_decomposition.csv`
- figure(s) only if statistically accurate and meaningful; never placeholder empirical figures
- `independent_review.json` — executable review path/hash and actual recomputed values
- `research_decision.json`
- `run_manifest.json` — **all produced files** + bytes and SHA-256, protocol/evidence references, code/environment provenance, run chronology; avoid self-hash recursion via an explicit external manifest hash or consistent mechanism

Deliver `EDA/Final_Report/Phase30_Model_Failure_Attribution.md` with research question, verified sources, methodology, detailed results and dates, interpretation versus limitations, no new model selection, reproducibility instructions and next-phase decision. Chief updates only `EDA_MISSION.md` as shared memory.

Verify affected focused tests and full suite if feasible, `compileall`, CLI help (if applicable), `git diff --check`, manifest SHA/size recheck and no touched legacy ledger/protocol files. Always state tests not run; never claim completion on unexecuted checks.

## 9. Terminal research decisions

Choose exactly one:

- `DIAGNOSTIC_ATTRIBUTION_COMPLETE_NO_NEW_MODEL_EVIDENCE` — inputs certified and reviewer independently verifies descriptive decomposition; mechanisms described as *associated patterns only*; no new model promotion.
- `DIAGNOSTIC_ATTRIBUTION_COMPLETE_NEW_HYPOTHESIS_ONLY` — same audit quality, and a *specific testable hypothesis* motivated by the diagnostics is catalogued for a **future independent/preregistered** study, not tested or declared valid here.
- `DIAGNOSTICS_UNCERTIFIED` — diagnostics calculated but independent review or required contracts fail.
- `BLOCKED_EVIDENCE_INTEGRITY` — Gate A fails or required certified inputs missing; stop all diagnostics.

Do not default to a positive or 'new evidence' decision. Negative/inconclusive results are valid. At most one bounded future hypothesis card, containing exact hypothesis, rationale, forecast information set, data needs, prospective falsification criteria, dependence/multiplicity caveats and why it is not a repeat of prior families. Never run it in Phase 30.

## 10. Final response to user (Thai preferred)

Provide a clear, self-contained final summary and exact links to *repository paths* (not fabricated download links):

1. Current decision and gates passed/failed.
2. Whether Ridge's worse pooled QLIKE was broad-based or concentrated in a few rows; with numerical evidence by h.
3. Which loss component dominates and where, with concrete row keys and dates.
4. Fold stability, horizon limitations and sensitivity to extreme rows.
5. What was independently recomputed and by whom (artifacts), with exact error bounds.
6. What is **not established**: causal mechanism, independent predictive generalization, source PIT, untouched holdout, Phase 29 historical failure cause, Phase 21 logical ledger integrity.
7. Whether to stop research, collect independent new observations or draft a separate future protocol.
8. Count tests, report hash checks and preserve original Phase 28.2 decision `BOUNDED_OFFLINE_NEGATIVE_RESULT`.

**Success criterion:** Complete a reproducible and independently checked *descriptive attribution* of already-certified forecast losses, not the discovery of a winning trading model.
