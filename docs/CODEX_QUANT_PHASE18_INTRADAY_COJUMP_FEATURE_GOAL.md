# Phase 18 Goal — Intraday Co-Jump Feature Discovery for XAUUSD Volatility

**Status:** Approved for execution 2026-11-07  
**Starting point:** Phase 16 synthesis complete; Phase 17 decision `NO_GO_NEW_EMPIRICAL_SEARCH` for currently inventoried evidence.  
**Research objective:** Find whether a genuinely new, real-data-derived feature can improve XAUUSD volatility forecasts.  
**Evidence label:** `UNVERIFIED_EXPLORATORY_REAL` unless source, timing, and observation history support a stronger label.

## 1. Objective and hypothesis

Investigate one bounded feature family that is distinct from the repeatedly tested daily OHLC and cross-market candidates: **intraday gold/volatility co-jump activity**. The research question is:

> Do predeclared co-jump features computed from synchronized, completed intraday XAUUSD and volatility observations add forecast information for forward XAUUSD realized variance beyond the fixed EWMA(0.94) benchmark?

This is a targeted feature hypothesis, not an open-ended feature search. The result may be positive, negative, or infeasible. A feature counts as helpful only if it improves the predeclared out-of-fold QLIKE comparison under matched forecast origins and information cutoffs, with uncertainty and multiplicity reported.

## 2. Data and source gate

**Empirical data must come only from the project's existing datawarehouse.** Do not fetch, download, scrape, import, or join data from external providers, public APIs/websites, or local source files outside the warehouse. External references may be read for methodological background, but they must not contribute empirical observations, features, or targets. Use the existing project warehouse connection and its documented table/column contracts; do not create a replacement warehouse or bypass the project access layer.

Before extracting or scoring any warehouse observations, inspect Phase 17's source inventory and the warehouse metadata/lineage to confirm the proposed XAU and volatility series exist in the warehouse and have documented source labels, coverage, and applicable use permissions. The existing TradingView-labeled XAU records are not automatically eligible for model training or testing; existing mission notes record source-use restrictions and unauthenticated feed/bar clocks. GVZ-dependent work and licensed intraday inputs were previously deferred. Do not assume that a vendor label, classroom purpose, or warehouse storage establishes permission.

Required warehouse/source evidence:

- immutable source/version identity and reproducible retrieval metadata;
- permitted academic machine-learning use for the warehouse records, without purchasing data or accepting new contractual terms on the user's behalf;
- timestamp timezone, interval, session calendar, bar completion/availability semantics, and revision policy;
- a documented synchronization rule for XAU and the volatility series;
- enough contiguous usable observations for the chosen feature windows and all forward target horizons;
- source access and prior-analysis history, including any overlap with Phases 1–17.

Do not expose credentials or copy raw warehouse rows into report artifacts. If the required series is absent from the warehouse, any gate fails, or permission for model research is unresolved, do not fetch data elsewhere or score the restricted/unqualified series. Record `NO_GO_DATA_SOURCE` with the exact missing evidence and stop empirical work. This source gate does not convert missing PIT evidence into a blanket blocker for exploratory classroom research; it prevents unsupported claims about availability and prevents use that conflicts with source restrictions.

## 3. Predeclared feature family

After passing the source gate, consult the local literature notes cited in `EDA_MISSION.md` and freeze exact formulae and thresholds in a protocol before examining feature/target relationships. Define no more than three candidates, all from the same intraday co-jump mechanism, such as:

1. daily count or indicator of synchronized XAU/volatility-series jumps;
2. signed co-jump magnitude (sign of the XAU jump times volatility-series jump magnitude);
3. one fixed-window lagged co-jump activity summary, if it is not a duplicate of candidates 1–2.

Use a literature-grounded, scale-aware jump rule fixed before scoring. Aggregate only observations available by the forecast origin. Do not tune thresholds, windows, signs, or aggregation rules against evaluation results. Do not add alternative instruments or broaden into a multi-market feature sweep. If exact feature semantics substantially duplicate a previously tested feature, explain the distinction or remove the candidate before the score freeze.

## 4. Evaluation design

- Primary target: cumulative forward realized variance `RV[t,h] = sum(r[t+j]^2, j=1..h)` for h=1, 5, and 20 native daily observations, unless a justified and predeclared source-grain issue requires a narrower horizon.
- Primary metric: QLIKE, lower is better, computed on identical forecast origins and target rows.
- Primary benchmark: fixed EWMA(0.94) using information through the same forecast cutoff as the feature model. Include the saved Phase 15.3 EWMA as design reference, but do not compare scores across different samples as if paired.
- Use chronological expanding folds, train-only preprocessing/hyperparameter selection, and a purge at least as long as the forecast horizon; document any additional embargo justified by the target/source design.
- Keep a small, fixed comparison family: at most three registered candidates across the declared horizons. Apply the registered familywise multiplicity method and dependence-aware paired uncertainty to candidate-minus-EWMA QLIKE losses. Positive deltas mean the candidate is worse than EWMA.
- If a genuinely untouched later segment can be established before the run and governed separately, reserve it before any analysis. Otherwise classify all scored results as exploratory development evidence and disclose prior access/adaptation; do not call any segment an independent holdout.
- Do not make directional-return, profitability, or trading claims. No strategy backtest is in scope.

## 5. Stop and decision rules

- If source eligibility or timestamp synchronization fails, stop with `NO_GO_DATA_SOURCE`; do not substitute a daily proxy and claim to have tested intraday co-jumps.
- If no feature survives formula-duplication and data-coverage checks, stop with `NO_DISTINCT_CANDIDATE` before scoring.
- If the target rows, feature rows, and baseline origins cannot be matched under a common information cutoff, stop scoring and fix the design before continuing.
- If all candidates fail to improve the baseline or uncertainty remains inconclusive, preserve the negative result and stop this feature family. Do not generate another family from the same outcomes.
- Any proposed follow-up family requires a new written hypothesis and separately reviewed goal.

## 6. Deliverables

1. `docs/CODEX_QUANT_PHASE18_INTRADAY_COJUMP_FEATURE_GOAL.md` — this goal and its frozen boundaries.
2. `EDA/Final_Report/Phase18_CoJump_Feature_Research.md` — source eligibility and timing assessment, preregistered formulas, evaluation design, results if a run is eligible, uncertainty, limitations, and final decision.
3. If and only if the source gate passes: implement the minimal feature/evaluation path under existing `src/quant/eda/` conventions; add task-scoped regression coverage for formulas, timestamp alignment, and future-perturbation isolation; run the prescribed focused checks.
4. A timestamped directory under `reports/figures/<run_id>_phase18_intraday_cojump/` containing the frozen protocol, source metadata/hashes, feature catalog, matched predictions/losses, metrics, uncertainty, figures, run summary, and checksummed manifest. Do not include licensed raw data unless its terms explicitly permit redistribution.
5. If the source gate fails, produce a metadata-only feasibility record in that timestamped directory and do not create fake/placeholder empirical scores.
6. After verification, a concise Phase 18 checkpoint in `EDA_MISSION.md`; only the chief agent edits this shared memory.

## 7. Execution sequence and acceptance criteria

### A. Read and reconcile

Read repository instructions, `EDA_MISSION.md`, Phase 17's report/inventory, the Phase 16 synthesis, relevant prior candidate catalogs, and the cited local literature notes. Check for semantically duplicate tests before proposing exact candidates. **Pass:** the goal identifies what earlier research already tested and why this hypothesis is distinct.

### B. Source eligibility and feasibility freeze

Verify source identity, permissions, timestamps, synchronization, coverage metadata, and prior access without using restricted data. Save the source gate decision before feature/target scoring. **Pass:** every requirement is evidenced, or the run stops with a specific no-go reason.

### C. Freeze protocol

Freeze formulae, thresholds, features, target/horizons, folds, purge, cutoff, benchmark, metric, multiplicity family, uncertainty method, and stop rules in a read-only protocol record with a checksum before scoring. **Pass:** no result-dependent design choice remains.

### D. Bounded implementation and evaluation

Only after B–C pass, implement at most three candidates and run the registered chronological comparison on real observations. Match every feature-model forecast to EWMA on origin and target keys. **Pass:** no synthetic empirical X/Y, no cutoff mismatch, no test-target use in tuning, and no unregistered candidate.

### E. Independent artifact audit and closeout

Recompute alignment and reported summary quantities from saved run artifacts using an independent audit path; verify all manifest hashes, inspect figures, run focused regression coverage for new behavior, and run `git diff --check`. Update `EDA_MISSION.md` only after checks pass. **Pass:** report conclusion matches artifacts and retains the correct evidence label.

## 8. Reporting language

Distinguish a feature that improves a metric on this registered development sample from a feature with independent predictive validity. Use `UNVERIFIED_EXPLORATORY_REAL` unless source/timing/history support more. State that a favorable result is a candidate for later validation, not proof of generalization. State clearly if the study was infeasible, negative, or statistically inconclusive.
