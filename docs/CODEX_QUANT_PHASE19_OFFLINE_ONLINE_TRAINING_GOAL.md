# Phase 19 Goal — Reproducible Offline Training and Online Model Plan

**Status:** Approved for execution 2026-11-07
**Starting point:** Phase 18 `NO_GO_DATA_SOURCE` for intraday co-jumps; Phase 15.3 remains the latest matched variance benchmark.
**Core objective:** Build a reproducible training pipeline that reuses previously researched real-data-derived features, tunes a bounded set of model hyperparameters chronologically, and decides whether any existing feature set improves the volatility forecast.
**Empirical data boundary:** Use observations from the project's existing datawarehouse only. Do not fetch/import outside data or use local empirical CSVs.
**Evidence label:** `UNVERIFIED_EXPLORATORY_REAL` unless source, timing, and access evidence support more.

## 1. Outcome

Deliver one end-to-end **offline model training and evaluation pipeline** for the project's XAUUSD volatility target, plus a separate **online scoring/learning design** that describes a safe future operating path without deploying it. The pipeline should reuse existing model, dataset-contract, feature-registry, and chronological-evaluation code rather than creating a parallel framework.

The empirical question is:

> Can nested chronological hyperparameter tuning and training-fold-only feature selection from previously EDA'd warehouse-derived features improve cumulative forward realized-variance forecasts over the fixed EWMA(0.94) baseline under matched information cutoffs?

This is bounded exploratory research on the existing development history. It is not a confirmatory validation study, trading strategy, production release, or permission to keep searching until a positive result appears.

## 2. Required repository reconnaissance and reuse

Before editing, inspect repository instructions and current Git status. Read `EDA_MISSION.md`, Phases 15.1–15.3, Phase 18, and the existing feature catalogs and run manifests. Trace current seams and reuse, where appropriate:

- `src/quant/data/warehouse.py` for the existing warehouse connection/access layer;
- `src/quant/eda/features/registry.py` and existing EDA feature builders/catalogs;
- `src/quant/eda/phase15_3_fair_cutoff.py` for the canonical matched-cutoff target, features, EWMA, and QLIKE conventions;
- `src/quant/models/baseline.py`, `src/quant/models/evaluation.py`, dataset contracts, and chronological fold utilities for existing training/evaluation abstractions.

Keep model-training responsibilities in `src/quant/models/` and EDA/experiment orchestration in `src/quant/eda/` according to existing boundaries. Do not move or rewrite existing code wholesale. Preserve unrelated workspace changes; do not clean, reset, or overwrite them.

## 3. Warehouse and source-use gate

All empirical X, Y, and feature inputs must be derived from the existing project datawarehouse through its established access layer. Local market-data files, external APIs/sites, vendor downloads, or new data imports are out of scope. Documentation and saved experiment manifests may be read as research references, but saved feature/label CSVs must not become substitute empirical inputs.

Before fitting on warehouse observations, check the project's saved source-use notes and warehouse lineage. Warehouse storage alone does not establish permission to train/test. In particular, honor the recorded unresolved ML-use authorization for the TradingView-labeled XAUUSD source. Do not infer permission from classroom use or the user's warehouse-only instruction. If source-use permission remains unresolved or is expressly restricted, **do not run empirical fitting or hyperparameter tuning on those rows**. Still implement the reusable pipeline and exercise software behavior with synthetic fixtures labeled `SYNTHETIC_TEST`; clearly report that empirical training was gated. Do not block exploratory training merely because historical PIT is not fully authenticated, but retain all timing limitations and never claim Verified PIT.

Use only the warehouse's existing daily observations for this phase. Do not claim this implements or evaluates intraday co-jumps; Phase 18 established that intraday event timestamps are absent from the current warehouse schema.

## 4. Feature and target plan

### Existing features only

Build the candidate matrix from prior feature definitions and EDA artifacts already represented in the repository, including where present:

- the fixed 12-feature Phase 15.3 panel: absolute/squared close return; Parkinson, Garman–Klass, and Rogers–Satchell variance estimates; log range/body/gap; trailing realized variance 5/20; variance-of-variance 20; fixed EWMA(0.94);
- the existing three daily HAR-style proxies (daily variance, rolling 5-observation mean, rolling 20-observation mean);
- no additional features in this goal; keep the candidate panel fixed to these 15 previously defined variables so the search budget remains bounded.

Do not invent or add new feature formulas in Phase 19. Freeze the exact 15 feature IDs before scoring. Preserve the known correlated columns in the registered candidate panel but report their redundancy; Ridge uses the fixed panel, while ElasticNet's embedded feature selection occurs only inside inner training folds. Do not rank features on the full dataset before folds. Missingness, transformations, scaling, imputation, feature selection, and hyperparameter selection must be fitted within training folds only.

### Forecast target

Use cumulative forward realized variance `RV[t,h] = sum(r[t+j]^2, j=1..h)` for `h=1,5,20` native daily observations, aligned to the Phase 15.3 convention. Forecast origins use information through the same completed daily observation `t`; target starts at `t+1`. Keep the after-close assumption explicit and source-clock limitations visible. No return-direction or trading target is in scope.

## 5. Offline training and tuning design

- Primary benchmark: fixed EWMA(0.94); also preserve the saved Phase 15.3 EWMA scores as historical context, not as unpaired evidence if sample rows differ.
- Learned models: reuse the existing Ridge and ElasticNet implementations if their data/target contracts fit. Do not add tree, neural, or other model families in this phase.
- Tune only one fixed 15-feature panel and a predeclared 20-configuration grid per horizon: Ridge `alpha ∈ {0.01, 0.1, 1, 10, 100}` (5 configurations); ElasticNet `alpha ∈ {0.01, 0.1, 1, 10, 100}` crossed with `l1_ratio ∈ {0.2, 0.5, 0.8}` (15 configurations). Apply standardization inside each training fold. If existing conventions require a different grid, justify and freeze it before scoring; never expand the grid after viewing outer-fold results.
- Use nested expanding chronological folds. The outer folds estimate generalization within the already inspected development history; inner folds select hyperparameters and any feature subset. Purge at least `h` observations for overlapping forward labels; document whether an embargo is necessary.
- Primary metric: QLIKE on positive variance forecasts, lower is better. Match each candidate to EWMA on exact `(horizon, fold, origin, target_end)` keys and target values. Report RMSE/MAE only as secondary variance-scale descriptions.
- Report candidate-minus-EWMA QLIKE deltas (positive means the learned candidate is worse), fold-level scores, familywise uncertainty across the predeclared model/feature/horizon family, feature-selection frequency across outer folds, and sensitivity to extreme loss rows. Do not choose a feature based on an unadjusted single-fold win.
- Only label a feature/model a **development-sample improvement** if its predeclared paired mean QLIKE delta is below zero, its familywise interval lies below zero, and fold results show no single-fold-only effect. Otherwise report `NO_FEATURE_SELECTED` or `INCONCLUSIVE`.
- The entire sample has a substantial adaptive history. Even a successful result remains `UNVERIFIED_EXPLORATORY_REAL`; do not call it independent validation, a holdout result, or universal superiority.

## 6. Online model plan (design only; no deployment)

Document two distinct online concepts:

1. **Online inference:** a frozen, versioned model computes a forecast after a completed daily warehouse update. Record model version, feature-registry version, input watermark, forecast origin, and prediction output. Reject stale, duplicate, missing, or out-of-contract inputs.
2. **Online learning/retraining:** defer implementation. Any future update can occur only after the full target horizon is observed and available, with immutable snapshots and predeclared retraining cadence. Never update weights from labels that overlap or are not yet available.

For Phase 19, provide an architecture/dataflow plan, interfaces, model/version lifecycle, monitoring ideas (feature missingness/drift and mature-label QLIKE), rollback and disable conditions, and required availability clocks. Do not create a live service, schedule a job, connect to a broker, emit real-time user signals, or place trades. Because the current warehouse has date-grain rows and unauthenticated source clocks, state clearly that the online design is not executable until those contracts are documented. Online mode must use the same warehouse-only data boundary.

## 7. Deliverables

1. `docs/CODEX_QUANT_PHASE19_OFFLINE_ONLINE_TRAINING_GOAL.md` — this execution goal.
2. Reusable offline train/tune/evaluate pipeline integrated into existing `src/quant/models/` and `src/quant/eda/` seams, with a documented CLI or module command consistent with project conventions.
3. A run under `reports/figures/<YYYY-MM-DD_HH-mm-ss>_phase19_training/` recording the frozen protocol, warehouse snapshot/lineage fingerprint (no credentials), candidate feature IDs, selected parameters per fold, matched predictions/losses, metrics, uncertainty, feature stability, figures, run summary, and SHA-256 manifest.
4. `EDA/Final_Report/Phase19_Offline_Training_and_Online_Plan.md` — offline research results or explicit source-use gate result, plus the online architecture plan and operational prerequisites.
5. A concise verification record for the added pipeline path, the frozen protocol, warehouse-only lineage, artifact manifest, and report/figure integrity. Any test changes or test runs require a separate user request; synthetic fixtures remain software-only if later authorized.
6. After verification, one concise Phase 19 completion/decision entry in `EDA_MISSION.md`, written only by the chief agent.

## 8. Execution sequence and acceptance

### A. Reconcile and freeze

Check current workspace state; read the source-use and prior-result records; inventory eligible existing feature IDs, model APIs, target/fold conventions, and warehouse schema. Save an immutable experiment protocol before score access. **Pass:** no new feature formula, data source, or unbounded search is introduced.

### B. Implement the narrow training path

Reuse existing loader, models, nested chronological splits, metric functions, and artifact conventions where possible. Add only the smallest missing integration. **Pass:** preprocessing, selection, and tuning remain inside inner training folds; all empirical data come only from the warehouse.

### C. Run or explicitly gate empirical tuning

If the source-use gate passes under documented project evidence, run the frozen offline comparison and produce a reproducible Phase 19 run. If permission remains unresolved/restricted, do not tune on empirical rows; complete the software path with synthetic fixtures only and record `EMPIRICAL_TUNING_BLOCKED_SOURCE_USE`. **Pass:** no local/external empirical data, no unregistered trials, and no target leakage.

### D. Prepare online plan and close

Document inference/retraining separation and why current warehouse clocks do or do not support online operation. Verify run/output hashes, figure readability, report links, and `git diff --check`; do not add or run tests under this goal. Update `EDA_MISSION.md` only after evidence is final. **Pass:** offline result (or explicit gate) and online limitations are clearly separated.

## 9. Non-goals and stop rules

- No intraday data or Phase 18 co-jump implementation; those records are absent from the warehouse.
- No external source acquisition, data purchase, new terms acceptance, or local file fallback.
- No new feature engineering, unrestricted evolutionary search, random CV, repeated holdout tuning, or model-family expansion.
- No live deployment, online broker integration, automatic trading, or profitability claims.
- If source permission is unresolved, stop empirical fitting/tuning but finish the pipeline plan and software-only verification.
- If tuned models do not meet the predeclared improvement criterion, preserve the negative/inconclusive result and stop. Do not start another search loop from the same outcomes.
