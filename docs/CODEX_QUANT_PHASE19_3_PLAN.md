# Codex Quant Phase 19.3 — Real-Data Feature Evolution & Model Benchmarking

## Goal

Execute the frozen Phase 19.2 feature evolution protocol on eligible real XAUUSD warehouse observations, evaluate whether its OHLC Gap/Range Asymmetry candidates improve volatility forecasting, and produce reproducible evidence for the next research decision.

Phase 19.3 is **execution, evaluation, and research decisions**. Do not rebuild the training infrastructure already prepared in Phases 19–19.2. Those phases did not train or tune on real market data: source-use permission for ML training and testing has not been confirmed. Do not imply otherwise.

An acceptable outcome is either:

1. A properly authorized real-data evolution experiment with auditable evaluation; or
2. An explicitly documented blocked result with no fabricated empirical metrics, alongside useful engineering verification that does not access restricted data.

## Current State and Target

- Empirically evaluated generations at start: **0 / 3**.
- Maximum budget: **3 generations × 3 candidates per generation**.
- Frozen Phase 19.2 hypothesis family: **OHLC Gap/Range Asymmetry**.
- Real-data feature evolution has not yet been executed.
- Software checks with synthetic fixtures are engineering evidence only, not market forecasting evidence.

## Orchestration and Agent Delegation

Use **`$chief-of-staff`** to coordinate the work, enforce dependency gates, maintain the experiment ledger, and make the final research decision. Delegate independent work to specialized agents:

| Agent | Responsibility |
|---|---|
| Protocol Agent | Recover and verify the frozen G1–G3 protocol and candidate definitions from Phase 19.2 artifacts. |
| Data Agent | Audit warehouse access, provenance, eligibility, sample, and data quality without overstating source authentication. |
| Feature Agent | Implement or verify only the frozen OHLC asymmetry candidates and their lineage. |
| Training Agent | Run Ridge, ElasticNet, and fixed EWMA(0.94) under the same forecast information cutoff. |
| Validation Agent | Audit leakage, purging, QLIKE, uncertainty, stability, redundancy, and multiple testing. |
| Audit Agent | Own focused and full test runs, artifact completeness, reproducibility, and independent reproduction. |

Agents must inspect the existing repository, Phase 19.2 implementation, protocol, Phase 15.3 benchmark, and data contract before proposing code or paths. The Chief of Staff integrates results and is the **sole writer** of `EDA_MISSION.md`.

## Execution Stages

| Stage | Workstream | Deliverable | Gate |
|---|---|---|---|
| 0 | Repository audit | Verify current code, frozen protocol, Phase 15.3 benchmark, data contract, and existing tests/artifacts. | Existing artifacts and protocol are internally consistent; discrepancies are recorded and resolved before execution. |
| 1 | Data eligibility and source-rights gate | Confirm that intended warehouse use is authorized for ML training and testing; document source/provenance limitations. | Written permission or an approved dataset. If absent or ambiguous, stop empirical execution as `BLOCKED_SOURCE_RIGHTS`. |
| 2 | Feature evolution | Run frozen G1, then G2/G3 only when justified by preceding results. Preserve all candidate outcomes. | At most 3 candidates per generation and 3 generations total; no invented replacement candidate definitions. |
| 3 | Model training | Fit Ridge and ElasticNet and evaluate fixed EWMA(0.94) using the established pipeline. | Identical information cutoff, targets, folds, and forecast origins across methods. |
| 4 | Walk-forward evaluation | Run purged chronological expanding folds and calculate QLIKE on matched forecasts. | Matching origins and targets; no evaluation-label contamination. |
| 5 | Statistical validation | Evaluate paired loss differences, block-bootstrap intervals, stability, redundancy, and multiple-testing effects. | Frozen promotion criteria are satisfied; no false promotion from isolated folds or unadjusted search. |
| 6 | Research decision | Select, reject, or stop, with evidence and reason. | Decision follows the predeclared contract below. |
| 7 | Reproducibility and audit | Run required focused and full tests, repeat the run, independently reproduce key results, and finalize manifests/figures. | All required checks pass, or every failure and its effect on conclusions is recorded. |

## Stage 0–1: Preflight and Data Gate

Inspect the existing Phase 19.2 implementation and frozen protocol. Do not assume proposed paths, flags, APIs, or candidate definitions exist until verified.

Distinguish these two issues:

- Missing historical point-in-time metadata is a research limitation to document; it is not by itself an engineering blocker for exploratory work.
- Permission to use the intended dataset for ML training and testing is a separate source-rights condition. If it is not confirmed, do not train or tune on that data and do not report empirical performance.

Before an authorized run, check monotonic timestamps, duplicates, OHLC consistency, missing observations, stable source snapshots, and an explicit forecast-origin convention. Do not silently repair questionable source rows. Record exclusions or transformations with reasons and lineage.

If the rights gate fails, continue only with data-independent code review, dry runs on synthetic fixtures, and adversarial tests. Label these as engineering checks. Record `BLOCKED_SOURCE_RIGHTS`, the missing evidence, and the work completed; do not create real-data metrics.

## Stage 2: Frozen Feature Evolution

Start from the **Phase 19.2 frozen OHLC Gap/Range Asymmetry hypotheses**. Recover exact candidate definitions from the frozen protocol before implementation. Candidate transformations may examine gaps, asymmetric candle ranges, and interactions only as specified there. Do not substitute illustrative formulas or add a new feature family without documenting a formal protocol change and its rationale.

Evolution proceeds sequentially:

1. **G1:** evaluate the frozen candidates.
2. **Evaluate and reflect:** compare with EWMA and assess stability, redundancy, leakage, and remaining search budget.
3. **G2/G3:** continue only when preceding results provide independent justification; document each mutation and rationale.
4. **Promote, reject, or stop:** retain every tested hypothesis and its outcome, including failures.

A candidate that fails a gate must not be retained solely because it scores well in one fold. Record every candidate, model choice, horizon, trial, generation, exclusion, and decision in the experiment ledger. Do not exceed three candidates per generation or three generations total.

## Model Evaluation Protocol

Use the Phase 15.3 forecast task unless the frozen Phase 19.2 protocol explicitly specifies otherwise.

| Property | Requirement |
|---|---|
| Target | Cumulative forward realized variance: `RV[t,h] = sum(i=1..h) r[t+i]^2`, using close-to-close log returns |
| Horizons | `h = 1, 5, 20` |
| Forecast origin | Shared completed-observation cutoff |
| Baseline | Fixed EWMA(0.94), plus any references required by the frozen protocol |
| Candidate models | Ridge and ElasticNet |
| Primary metric | QLIKE; lower is better within a matched horizon, target convention, and evaluation sample |
| Hyperparameter tuning | Training-only inner chronological folds |
| Outer evaluation | Purged expanding walk-forward folds |
| Uncertainty | Paired moving-block bootstrap |
| Holdout | Do not access labels from any previously protected holdout |

Ridge, ElasticNet, and EWMA must use identical information cutoffs, targets, folds, and forecast origins. Do not repeat the Phase 15.2 mismatch where Ridge used data through `t−1` while EWMA used data through `t`. Phase 15.3 is the fair-cutoff reference.

Fit scaling, imputation, and hyperparameters on training data only. Ensure all methods forecast positive variance in consistent units. Purge overlapping training labels from every evaluation boundary. Preserve predictions so comparisons can be independently recomputed.

## Required Failure-Prevention Checks

- **Future-data injection:** adding data unavailable at a forecast origin must not change that forecast.
- **Input order:** shuffled input is either deterministically normalized before processing or rejected clearly.
- **Preprocessing and tuning:** scaling, imputation, and model selection do not inspect evaluation targets.
- **Variance validity:** every forecast is positive and uses consistent units.
- **Purging:** overlapping training labels are excluded at evaluation boundaries.
- **Search accounting:** all generations, candidates, models, horizons, and trials appear in the experiment ledger.
- **Reproducibility:** fixed-seed repeated runs reproduce predictions, metrics, and figures, except for explicitly documented run-specific metadata.
- **Cutoff parity:** all compared models use the same completed-observation cutoff and forecast origins.

Software tests passing do not establish empirical forecasting evidence.

## Research Decision Contract

- **`PROMOTE_FEATURE`** — Conditional. Only when the candidate clears the frozen improvement, stability, leakage, redundancy, and multiple-testing gates.
- **`REJECT_FEATURE`** — Record a negative result when the candidate is redundant, unstable, or fails the required comparison.
- **`STOP_NO_EVIDENCE`** — Stop when remaining evolution steps lack independent justification or the research budget is exhausted.
- **`BLOCKED_SOURCE_RIGHTS`** — Use when intended real-data use remains unauthorized or unverified. Continue permissible engineering verification, but report no invented or implied model scores.

Do not claim independent validation, universal model superiority, or trading profitability from this experiment.

## Outputs and Acceptance Criteria

Keep implementation within the established conventions under `src/quant/eda/` and `src/quant/models/`, after verifying the actual repository structure. Save each run under:

`reports/figures/YYYY-MM-DD_HH-mm-ss_xauusd_phase19_3_evolution/`

Preserve, as applicable:

- Frozen protocol and exact candidate definitions
- Data snapshot identity, source/provenance limitations, and eligibility decision
- Feature lineage and transformation details
- Generation and experiment ledger, including rejected candidates and reasons
- Forecast predictions and matched evaluation rows
- Model cards and training/tuning configuration
- QLIKE comparisons and paired statistical intervals
- Stability, redundancy, leakage, and multiple-testing results
- Figures and human-readable research decision
- SHA-256 artifact manifest and reproduction instructions/results

Acceptance requires focused tests and full-repository tests, `git diff --check`, reproducibility checks, and a human-readable decision. If the source-rights gate blocks empirical execution, acceptance instead requires a complete engineering audit, relevant dry-run/adversarial checks, an explicit blocker record, and clear confirmation that no real-data training or empirical metrics were produced.

## Shared Research Memory

`EDA_MISSION.md` is the **single shared Markdown memory and communication checkpoint**. The Chief of Staff alone updates it. Preserve all prior Phase 15.3–19.2 decisions and negative findings, and append Phase 19.3 ownership, progress, evidence locations, candidates, results or blocker, and next action. Do not create competing Markdown memory files for agent coordination.

## Final Stop Condition

Stop when either:

1. The frozen protocol has been evaluated within budget and a decision is supported by the required evidence; or
2. Source rights remain unconfirmed, or further generations lack independent justification, and the blocker/stop decision has been recorded.

Do not continue by creating infrastructure or configurations merely to keep the phase active. The research objective is to determine whether the frozen features add predictive value under a fair comparison, while preserving a truthful record when that question cannot yet be tested.
