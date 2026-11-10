# Codex Master Goal — Phase 12: Information Expansion, Target Reformulation & Long-Horizon Feature Evolution

> **Execution:** Invoke `$chief-of-staff` as the orchestrator. Implement, run, test, inspect outputs, and checkpoint results. This is a long-horizon engineering and research task, **not** a request to write a proposal only.
>
> **Classification:** `UNVERIFIED_EXPLORATORY_REAL` for any runs using current cleaned XAUUSD history. `NOT VALIDATED / NOT FOR TRADING`. Verified model-training and trading-performance claims remain `NO-GO` until the documented external-evidence gates are satisfied.

## 0. Mission

Build a reproducible **information-expansion and evolutionary feature-research system** for XAUUSD that investigates whether adding genuinely different observable inputs or reformulating the prediction target improves *development-only* forecasting evidence compared with Phase 9–11 baselines. Prioritize defensible evidence over finding a positive result.

**The critical change from Phase 11:** Do not keep mutating close-derived momentum windows merely to search for significance. First inspect what information exists in the repository, what is known at prediction time, and what can be tested without leakage. Only then create new feature families and target definitions supported by explicit hypotheses.

Success is a working, tested, documented pipeline and an honest decision (`PROMISING_EXPLORATORY`, `INCONCLUSIVE`, `REJECTED`, or `BLOCKED`) for each hypothesis family. **Zero selected features is an acceptable outcome.** Never optimize the research until a favorable p-value appears.

## 1. Established starting point — do not rewrite history

- Pipeline and research code already exist in `src/quant/eda/` and `src/quant/models/`; extend them rather than build duplicate frameworks.
- Phase 9 exported 2,516 real cleaned XAUUSD rows and 14 causal close-derived features; dataset contract v1.6.0 and feature registry v1.4.0 were reported at that time. Check actual current versions in source before changing anything.
- Phase 10 found no selected features; high pairwise redundancy (~0.945–0.957) and exploratory results only.
- Phase 11 implemented bounded feature evolution using Ridge with training-fold alpha selection and chronological evaluation. G1 created 6 candidate definitions; 5 were pruned for redundancy and `norm_momentum_10_rms40` was inconclusive across h=1/5/20. Phase 11 correctly stopped further mutation after G1.
- Phase 11 reported 220 EDA tests, 254 repository tests, verified figure/artifact hashes, and no protected holdout access. Recheck rather than assume these counts remain current.
- Current real market data lacks authenticated vendor/feed identity, source timestamps and completed-bar/feature-availability evidence. FRED/COT historical release/vintage evidence and a prospective untouched same-feed holdout are missing. **Do not upgrade dataset status by changing a flag or CLI mode.**
- Read the existing `EDA_MISSION.md` checkpoint before doing any work. Preserve all earlier phase conclusions.

## 2. Knowledge and repo discovery — mandatory first step

Inspect (where present) before proposing experiments:

1. `EDA_MISSION.md` — active decisions, stop rules, previous failed experiments, current architecture.
2. `output/pdf/Complete_EDA_Compendium.pdf` — methodological guidance; extract only what is locally accessible, cite page/section in internal reports when possible.
3. `docs/` — the full relevant local knowledge corpus, not just one README.
4. `src/quant/data/` and other repository-provided datasets: schema, timestamps, frequency, instrument identity, duplicates, coverage, availability and licenses.
5. `src/quant/eda/`, `src/quant/models/`, existing test suite, feature registry, split/protocol definitions, past Phase 9–11 artifacts and run manifests.

Search for **OHLC, intraday, volume/tick volume, spreads, gold-related cross-assets, macro, rates, DXY, yields, COT and alternative targets**. **Discovery is not authorization for predictive use.** Distinguish `OBSERVED`, `DERIVED`, `UNVERIFIED`, `UNAVAILABLE`, `LICENSE_RESTRICTED` and `PIT_BLOCKED`. Never invent a file, vendor, field, timezone, release clock or source license. If data or documentation is absent, report it and continue with eligible branches.

Create a concise machine-readable **data capability matrix** in run artifacts with: source path, instrument, fields, frequency, coverage, timezone semantics, bar-completion semantics, known-at evidence, history/revision evidence, license status, allowable usage, and blocking reasons. Keep the human summary in `EDA_MISSION.md`.

## 3. `$chief-of-staff` orchestration — long-horizon contract

Act as a persistent coordinator with strict ownership and evidence-based merges. If the Codex environment supports subagents, delegate **independent file-scoped tasks concurrently**. If not, run the same workstreams sequentially; never pretend agents were actually spawned. Minimize conflicts and expensive reruns.

| Agent | Ownership | Expected result |
|---|---|---|
| Knowledge & Data Scout | repository/doc/PDF audit; data capability report | verified inventory; candidate research hypotheses with citations to local sources |
| Target Researcher | target contracts, temporal alignment, label diagnostics | causal target definitions and target-specific baselines |
| Feature Researcher | feature factories, lineage and redundancy | hypothesis-driven candidate families, code and tests |
| Evaluation / Skeptic | time-series CV, leakage checks, multiple testing, negative controls | adversarial validation review and stop/reject findings |
| Integration & Reliability | CLI, run storage, manifests, repeatability, integration tests | end-to-end reproducible phase runner |

Chief responsibilities:

- Read prior checkpoint, establish plan and deliverables, lock a **protocol before scoring**.
- Assign non-overlapping edit scopes and bounded task budgets. Each agent returns a structured message: **work done, changed files, tests, evidence, blockers, recommendation**.
- **Single writer:** only Chief edits `EDA_MISSION.md`; agents communicate via their completion message / task result, not secondary shared Markdown documents. Agents may create source files, tests, structured run artifacts and figures, but **do not create additional coordination/memory `.md` files**.
- Avoid concurrent edits to shared registry/runner files; Chief integrates and resolves conflicts.
- After every material experiment and at compaction boundaries, update the existing `EDA_MISSION.md` with objective, task statuses, experiments attempted (including failures), artifact paths, checksums, decisions, blockers and exact next actions. Preserve chronology; keep it succinct and useful for resumption.
- On resume, read `EDA_MISSION.md`, inspect the repository state and artifact manifests, and continue unfinished steps. Do not rerun completed experiments unless inputs or code materially changed.
- Report progress in logical milestones; do not claim external evidence exists if it has not been obtained.

## 4. Research tracks and implementation requirements

### Track A — Data/information expansion

Audit actual local data. Validate source/frequency/alignment, OHLC coherence (`low <= open,close <= high` when applicable), unit and currency conventions, corporate/session/calendar peculiarities, missing data, stale observations, revisions, and duplicate bar IDs. **Never infer a vendor timestamp is a trustworthy availability clock from a filename or local timezone conversion alone.**

Allow two separate paths:

- **Strict-PIT path:** requires authenticated point-in-time evidence before verified model-training use. Fail closed if evidence missing.
- **Exploratory-real path:** permits research on currently cleaned XAUUSD with visible `UNVERIFIED_EXPLORATORY_REAL` status, while documenting assumptions and requiring causal offsets. Never present it as evidence of an executable signal.

Macro/COT or cross-asset predictors lacking point-in-time source timing must remain excluded from **verified predictive** evaluation. They may receive metadata-only/descriptive EDA and clearly labeled sensitivity studies only if no future-known fields are used. Do not silently forward-fill final revised values into historical prediction rows.

### Track B — Target reformulation

Implement target contracts with explicit decision time, target start/end, horizon, label availability, overlap/embargo and economic interpretation. Candidate target families (only when compatible with real available input):

- Future log return at `h in {1, 5, 20}` as existing comparator.
- Volatility-scaled forward return, where the volatility denominator uses history available at prediction time only.
- Binary direction with class balance and calibrated probabilistic baselines; classification scores must not be confused with return RMSE.
- Optional ternary/threshold outcome **only** if threshold is predeclared or fit in training folds alone; do not choose thresholds using all outcomes.
- Optional forward realized volatility as a **different prediction problem**, with matching historical-volatility baselines.

Document units, NaN behavior, label overlaps and exact alignment. Use proper baselines for each task: zero and train-mean for returns, majority/training-prior and constant-probability for classification, historical-volatility estimates for volatility prediction. Compare only within the same target/horizon/metric.

### Track C — Hypothesis-driven feature evolution

Start with a modest **predeclared candidate budget**. Do not use unbounded genetic/program synthesis or hyperparameter sweeps.

Prioritize **new information families**, when supported by available data:

- OHLC range-based volatility (e.g. Parkinson, Garman–Klass), intrabar range/body/gap and trend efficiency, if genuine OHLC data exists.
- Lagged realized-volatility, volatility-of-volatility, tail/drawdown/risk-state and asymmetric-return features.
- Causal multi-horizon time-series transformations and time-varying signal normalization **with training-only fitted parameters**.
- Cross-asset spread/relative-strength/exposure features only if calendars, sessions and availability can be aligned and assumptions documented.
- Regime-conditioned interactions using **past-only** regime estimators; avoid global full-sample regime labels and post-hoc slicing.
- Optional model-agnostic transforms or kernel features where motivated by documented diagnostic evidence, not novelty for its own sake.

Each candidate must have: stable ID, feature family, formula, causal dependency graph, source evidence, `known_at`/lag policy, window and warmup, units, predicted mechanism, parent lineage, target/horizon applicability, leakage risks, compute cost and hypothesis ID. Check duplicates/high collinearity before expensive scoring. Preserve parent and rejection lineage. Feature transformations fit inside training folds where fitting is needed.

**Evolution policy:**

1. Pre-register hypothesis family and experimental budget before outcome inspection.
2. Generate bounded candidates **only** from eligible evidence and unmet research hypotheses.
3. Prune impossible/PIT-blocked/duplicate/redundant features using training-fold data only.
4. Evaluate candidates chronologically against strong, target-matched baselines and parent models.
5. Apply family-wise multiple-testing or false-discovery controls, while acknowledging adaptive search and previously inspected development data.
6. Choose `MUTATE`, `KEEP_FOR_REPLICATION`, `REJECT`, `INCONCLUSIVE` or `BLOCKED` with explicit evidence; never promote from one favorable fold.
7. If no improvement, invoke the **EDA fallback** (below) before permitting more mutations.

Suggested **maximum budget for this phase:** 3 generations; 18 new definitions total; 6 evaluated candidates per generation; at most 2 target families initially (choose by knowledge audit); 1 EDA fallback per failed generation. These are hard ceilings, not minimum quotas. Chief may stop early when information is exhausted or apparent gains fail robustness checks. A later project can authorize a new preregistered research campaign, but not retroactively treat this one as independent validation.

### Track D — EDA fallback: autonomous knowledge-driven diagnosis

If every candidate is rejected, inconclusive, redundant, or baseline-inferior, **do not automatically launch G2**. Delegate a new EDA/Knowledge diagnostic task:

- Recheck source alignment, data frequency/coverage and market-session semantics.
- Analyze target distribution, signal-to-noise, overlap, tail/skewness, autocorrelation, structural breaks, nonstationarity and sample adequacy.
- Analyze cross-feature redundancy, clustering, conditional/rolling IC, missingness, turnover, interaction stability and regime coverage using training periods only.
- Revisit local `docs/`, `output/pdf/Complete_EDA_Compendium.pdf`, code comments, available data assets and prior negative findings to find *new mechanisms*, not renamed features.
- Produce a short evidence memo as structured run artifact (JSON or CSV) and write the decision/next-action summary to `EDA_MISSION.md`.

Only restart evolution if the fallback identifies a **materially new input, target question or testable mechanism** within the remaining preregistered budget. Otherwise conclude `STOP_NO_EVIDENCE` honestly. Do not fabricate signals or expand search indefinitely.

### Track E — Model comparison and statistical validity

- Use chronological walk-forward folds and purge overlapping target horizons. Where relevant apply embargo; prove splits isolate all target intervals.
- Fit preprocessing, feature selection, normalization, imputation, target scaling, model selection and hyperparameters on **training data only** inside nested development folds.
- Compare regularized Ridge/Elastic Net and one simple nonlinear baseline only if justified (e.g. HistGradientBoosting or a restrained GAM). Control capacity and avoid opaque hyperparameter fishing.
- Evaluate aggregate and per-fold RMSE/MAE for regression; Brier/log-loss and calibration for classification; use appropriate target-specific scores. Report training mean/zero/persistence/parent references as relevant.
- Check performance deltas, fold variance, regime robustness, feature importance stability, block-bootstrap confidence ranges if defensible, negative controls (shuffled/shifted labels), and multiplicity under repeated adaptivity. **A shuffled-label check not failing is not proof of absence of leakage.**
- Treat all previously inspected development segments as development data, **not** untouched holdout. The protected forward holdout remains sealed and never accessed during discovery or model tuning.
- Record all trials, including failed runs and duplicate candidates, in a structured experiment ledger. Do not delete inconvenient outcomes or report the best run without the trial count.
- Never infer trading profitability from statistical forecast metrics or illustrative transaction-cost scenarios.

## 5. File placement, CLI, runs and output integrity

Use existing repository conventions when they already satisfy the contract. Prefer these locations:

```text
src/quant/eda/
  phase12_run.py                 # phase CLI/orchestration (or extend existing runner)
  data_capability.py            # inventory, source/PIT eligibility
  target_research.py            # target specs, labels, diagnostics
  feature_evolution.py          # extend existing engine, not duplicate
  feature_families.py           # eligible OHLC/volatility/interactions, if warranted
  research_diagnostics.py       # EDA fallback
src/quant/models/
  ...                           # reuse/evolve existing benchmarking logic
reports/figures/
  YYYY-MM-DD_HH-mm-ss_xauusd_phase12_exploratory/
    plots/
    data_capability.json
    frozen_protocol.json
    experiment_ledger.jsonl
    feature_catalog.json
    target_diagnostics.json
    model_metrics.json
    research_decisions.json
    run_summary.json
    manifest.json
EDA_MISSION.md                     # ONLY shared coordination/memory Markdown file
```

- Each invocation creates a **new timestamped, collision-safe directory**. No overwrites; if same-second collision occurs, add a deterministic unique suffix.
- Run ID must include local timestamp with explicit timezone in metadata (prefer UTC internally). Preserve raw timestamps; no silent naive-to-UTC reinterpretation.
- Store figures, diagnostic plots and machine-readable artifacts, with deterministic serialization. Include SHA-256 and byte size for all finalized artifacts in a manifest, input fingerprints, Git commit (when available), seed, package versions, config/protocol hash, classification and provenance status.
- Include visual inspections for at least target alignment/coverage, baseline performance deltas and evolution trace. Plotting must be deterministic for identical inputs/seed/software.
- CLI should fail with useful error messages for missing dataset/docs, invalid horizon/target, wrong timestamps, corrupted manifest, unsafe PIT, empty folds, insufficient samples or no eligible feature families. A blocked branch is a legitimate result; the overall run should not silently fall back to fake data.
- Do not allow passing a CLI flag to self-certify `VERIFIED_PIT` or unlock protected holdout scoring.

## 6. Explicit fail-closed gates

The implementation may deliver **exploratory** features, targets, diagnostic datasets and model comparisons. **Verified readiness is blocked** unless all applicable conditions are established by evidence:

1. Authenticated instrument and feed identity; licensing permits intended usage.
2. Verified bar timestamp meaning, completed-bar times, and actual feature availability.
3. Verifiable historical release/revision/vintage clocks for each macro/COT or dependent predictor.
4. Causal source joins and feature `known_at <= decision_time` for every input.
5. A prospective **untouched same-feed holdout** collected after the protocol is frozen; no duplicate/reused development rows.
6. A locked evaluation protocol, successful one-time holdout use, and independent failure/attempt accounting per existing Phase 3 contracts.

Do **not** claim a feed is authenticated because it has a provider label, or a historical backtest is genuinely out-of-sample because it uses a chronological split. Do not access or unseal protected holdouts during Phase 12.

## 7. Verification, tests and acceptance criteria

Add/extend automated tests for:

- Source inventory and correct `PIT_BLOCKED`/`UNVERIFIED` handling; missing metadata cannot be waived.
- OHLC validity, timestamp timezone/session boundaries and cross-source alignment.
- Target shift/availability, h=1/5/20 overlap, no same-bar future leakage, training-fold-only threshold/scaler fitting.
- Feature lineage, known-at/lag contract, rolling-window warmup, redundancy pruning and deterministic mutations.
- Chronological walk-forward folds with purging/embargo, no protected holdout reads, classification/regression metric correctness.
- Bounded generation/search, fallback trigger and **early STOP** behavior; all trials recorded.
- Empty/short/no-signal/no-source cases, reproducibility, run directory uniqueness and manifest hash integrity.
- Exploratory classification cannot be upgraded to `VERIFIED_PIT` through CLI args/config edits.

Run the existing complete test suite using the repo's documented environment (if still accurate: `PYTHONPATH=src ./.venv/bin/python -m unittest discover -s tests -v`), the focused new tests, `git diff --check`, and independent hash/size verification of the final run. Do not claim success for commands not actually run.

**Deliverables:**

- [ ] Genuine project data/knowledge inventory and feasibility matrix.
- [ ] At least one correctly tested target reformulation **if data permits**, otherwise a documented block.
- [ ] Pre-registered bounded feature-generation + rejection/evolution loop.
- [ ] Knowledge-driven EDA fallback that can stop further search.
- [ ] Horizon/target-specific baselines and chronological evaluation, with honest multiplicity caveats.
- [ ] Versioned feature and target contracts, model cards and reproducible run artifacts.
- [ ] Tests, manifest checks and visually inspected diagnostic plots.
- [ ] `EDA_MISSION.md` updated with complete experiment accounting and a precise next-phase decision.

**Do not require a statistically significant discovery to mark engineering complete.** A negative result with strong controls and a justified stop is success.

## 8. End-of-run response format (Chief only)

Report succinctly:

1. **Implemented:** changed files and interfaces, what actually ran.
2. **Information audit:** found sources vs blocked sources and reasons.
3. **Experiment scope:** target families/horizons, definitions generated/pruned/scored, number of hypotheses and folds, adaptations made.
4. **Results:** exact target-matched baseline comparisons, uncertainty and negative findings; avoid cherry-picking.
5. **Validation:** test commands/results, deterministic repeatability, manifest hashes, figures visually inspected.
6. **Readiness:** `UNVERIFIED_EXPLORATORY_REAL`; Verified training `NO-GO`; trading `NO-GO`, unless externally authenticated criteria **actually** change.
7. **Checkpoint:** exact `EDA_MISSION.md` update and next action: `STOP_NO_EVIDENCE`, `CONTINUE_WITH_NEW_AUTHENTICATED_INPUT`, `REPLICATE_ON_FUTURE_PROTECTED_DATA`, or `BLOCKED_EXTERNAL_EVIDENCE`.

## 9. Start instruction

**Start now.** Invoke `$chief-of-staff`, inspect the real repository, checkpoint and local knowledge sources, distribute non-overlapping work, freeze the initial experimental protocol, implement the bounded Phase 12 system, and run real exploratory research where eligible. If results fail, use the EDA fallback and local knowledge before considering another generation. Preserve all negative findings. Stop when the budget, evidence, or data has been exhausted. Do not ask for confirmation for ordinary implementation choices; request external source/vintage/holdout evidence only when it truly cannot be obtained within the project.
