# CODEX QUANT — PHASE 28 MASTER GOAL
## Bounded ^GSPC Variance Model Development on a Frozen PostgreSQL Snapshot

**Agent:** `$chief-of-staff` (chief orchestrator, sole editor of `EDA_MISSION.md`)  
**Research decision inherited:** `FEATURE_PROTOCOL_READY_FOR_BOUNDED_OFFLINE_STUDY`  
**Prospective decision inherited:** `BLOCKED_UNVERIFIED_CLOCKS`  
**Mode:** one preregistered, bounded, reproducible **offline exploratory** model study. No deployment, no prospective forecast commit, no broad feature/model search.

---

## 0. Mission / non-negotiable constraints

Complete the single `^GSPC` forward cumulative realized-variance study proposed by Phase 27 **only if its actual draft protocol is complete, internally consistent and auditable**. The first operation is to locate and read the Phase 27 draft protocol, report, readiness matrix, lineage graph, feature definitions, relevant original code and `EDA_MISSION.md`. Treat the draft as a proposal, **not automatically approved**, and do not substitute the assumptions in this prompt for missing protocol content. Before looking at experimental labels, freeze a complete Phase 28 protocol with content hash and immutable run manifest.

If an essential choice is missing (six-row panel identifiers and precise transformations; eligible dates; variance versus volatility units; forecast information cutoff; native observation-horizon indexing; comparison models; evaluation windows; model tuning budget; multiplicity), **stop with `BLOCKED_PROTOCOL_INCOMPLETE`** and enumerate precisely what must be frozen. Do not invent an experiment from a vague draft. You may use training-window-only diagnostics to diagnose implementation issues but do not adapt feature/model selection on development evaluation losses.

The warehouse is the **only empirical market-data source**, accessed **read-only**. Synthetic data are for unit/integration tests only, not reported scientific performance. Preserve pre-existing Phase 21 ledger bytes/hash/chain head and keep Phase 24 absent if absent on entry. Do not trigger Airflow, fetch a provider, modify PostgreSQL, create a real forecast ledger record, read a designated protected holdout, build a trading system, or claim independent validation / authenticated PIT / real-time readiness. Keep Phase 26 scheduler and ingestion verification paused.

**Shared memory:** `EDA_MISSION.md` only, with the chief as sole writer; subagents send findings to the chief, not independent shared Markdown files. Reports and immutable artifacts may be written to dedicated output paths. Protect earlier Phase 9–27 experiments and negative results; don't rewrite prior reports, result files or frozen cutoffs.

## 1. Before doing any model work: preflight evidence review

1. Read `EDA/Final_Report/Phase27_Feature_Readiness.md`, its Phase 27 protocol draft, feature readiness matrix, 60 definition contracts, 94 historical mappings, 106-node/194-edge lineage graph, and relevant original machine-readable outputs. Verify exact paths from the repository rather than guessing.
2. Read Phase 15.3 fair-cutoff results, Phase 19.6 negative-feature attribution, Phase 20 research reset, Phase 22–23 multi-asset EDA, Phase 24 identities and the Phase 26 decision. Preserve their limits, especially adaptive-history contamination and unresolved session/provider clocks.
3. Establish repository/worktree baseline (`git status --short`, hashes, dirty files, relevant environment/dependencies, tests). **Do not reset, clean, revert or overwrite unrelated user changes.** Record any existing worktree conflicts. Document baseline data query definitions and output column units.
4. Confirm that the six eligible Phase 27 readiness rows are truly a **fixed ^GSPC panel** and not six candidate combinations or duplicated definitions. Record exact names, equations, lags, minimum history, data lineage and allowed availability times. If ambiguous, block rather than guess.
5. Confirm the target is cumulative **realized variance** (sum of forward squared log returns) at h=1, 5 and 20 **native ^GSPC observations**, NOT square-root realized volatility. Define variance floor and loss numerics before evaluation.
6. Validate that the source `^GSPC` dates, provider identity and interval are *observed but unverified*. Freeze conservative causality assumptions and label outputs `OFFLINE_EXPLORATORY_ASSUMED_ORDER`, not PIT-verified.
7. Inspect the actual Phase 27 draft for suggested baselines and model. **Only use the explicitly frozen candidate(s)**. If Ridge is in the draft, use Ridge; do not silently add ElasticNet/HMM/kernel/neural nets. If no supervised candidate was specified, freeze baseline-only or block with a clear rationale.
8. Confirm an explicit non-protected, fixed development sample and outer evaluation folds. Use no purported untouched holdout since the warehouse has no authenticated untouched sample. Never claim that historical data beyond an earlier XAU cutoff constitute an independent sample.

## 2. Formal preregistration gate (must run before targets/evaluation)

Write `phase28_protocol_frozen.json` and its SHA-256 into the run directory. Include:

- experiment id, motivation and a *falsifiable* hypothesis (e.g., fixed-panel model beats a prespecified EWMA baseline on average QLIKE; failure is acceptable)
- data source/table, query version, source snapshot fingerprint, earliest/latest allowable observations, immutable `train_start`, folds, folds' train/validation/evaluation date bounds, `sample_unit`, expected row counts
- target notation `RV_{t,h}=sum_{j=1}^h(log C_{t+j}-log C_{t+j-1})^2`, h=1/5/20; indexes in **native asset observation order**, never calendar-day h; target epsilon, QLIKE convention, treatment of no-trade dates
- exact six-row frozen feature panel, formulas, features known by forecast origin, any VIX inputs strictly prior to the ^GSPC cutoff; alignment rule when calendar labels disagree; explicit abstain for unverifiable cross-asset contemporaneous availability
- precise origin timestamp semantics (date labels only unless verified), training label maturity and purging/embargo rules; a horizon h label must not cross into evaluation in model fit / preprocessing; nested folds if tuning is prescribed
- models and baseline parameters fixed **before** evaluation; EWMA(.94) as a prespecified reference only if in actual draft; rolling window if specified; training-mean methodology; Ridge alpha grid only if explicitly prescribed, otherwise a fixed alpha or block
- strictly positive variance forecast guard; winsorization, standardization and imputation only within training folds; how unavailable features are handled
- primary metric and comparison: mean QLIKE `log(pred_var)+realized_var/pred_var` (negative values possible; lower better). Predefine baseline comparison and per-horizon results; do **not compare raw pooled QLIKE across horizons as if identical targets**
- robust uncertainty: matched origin-wise loss differences, serial dependence/horizon overlap via prespecified block bootstrap or equivalent, number of draws, block size, seed and familywise/multiplicity correction for the frozen comparison family
- stopping criteria, eligible candidate count, no adaptive reruns; zero new feature generation, no post-hoc parameter tuning, sensitivity analyses strictly labeled as such
- immutable protocol, data/lineage and code hashes; prohibition of scoring protected labels; reproducibility steps and explicit decision thresholds.

**Gate A:** protocol completeness and frozen hash checked by an independent audit agent before running any supervised fit. If fail, output audit report and stop. Do not make up an approval.

## 3. Exact one-pass experiment

After Gate A passes:

1. In a read-only transaction obtain a **single frozen source snapshot** from PostgreSQL; capture stable snapshot/canonical query digest, counts, min/max dates, row-series digest per asset, duplicate/null/invalid OHLC audit and version identity. It is acceptable to materialize an immutable local derived dataset with only allowed columns and hashes for reproducibility; never mutate warehouse. If database snapshot cannot be reliably frozen, report limitation and avoid overclaiming reproducibility.
2. Generate only preregistered causal features and h=1/5/20 forward squared-log-return targets. **Keep evaluation labels in an evaluation-only path** and never allow feature construction, scaler fitting, model tuning or candidate selection to see future labels. The model information set must stop at each forecast origin.
3. Check sample eligibility/fold membership **before fitting**: min history, missing data, non-overlap leakage (purge at least h where required), train-label maturity, VIX lag semantics, duplicate origins, native-session horizons, no parent train data from eval windows.
4. Run negative/leakage controls with deterministic fixtures: future-feature injection must be rejected; target shuffled within evaluation must not silently pass a predictive-evidence gate; nonpositive variance must fail/clip under frozen rule; reversed date order, delayed VIX, gaps, undefined correlation and unseen asset identity must be handled safely.
5. Compute the frozen baselines and the **single approved supervised candidate** if any using fold-local fitting and identical eligible origin/target rows to all peers. Preserve model predictions unmodified except frozen positive-floor rule. Ridge must have train-fold-only standardization/alpha tuning if prescribed; never tune on evaluation folds.
6. Produce origin-level forecasts and realized targets **only in offline report artifacts**, explicitly tagged `RETROSPECTIVE_OFFLINE_NOT_FORECAST_LEDGER`. Do not insert into Phase 21/24 ledgers. Compare on paired/common rows; report coverage and exclusions rather than silently dropping samples.
7. Evaluate h=1/5/20 separately: counts, QLIKE, relative paired mean differences and uncertainty intervals, stability by chronological fold and stress-period diagnostics; report heavy-tail sensitivity as *secondary diagnostics* pre-labeled or transparent post-hoc, not evidence for feature promotion.
8. Perform a small, bounded diagnostic follow-up **only to reproduce/fix a genuine implementation defect**. If a defect changes the frozen definition or selection criterion, stop, document invalidated results and require a new registered experiment, not a stealth rerun.

## 4. Workstreams / subagent handoffs

Chief delegates bounded, non-overlapping tasks:

- **Protocol reviewer:** locate actual Phase 27 draft; challenge completeness and identify deviations, deduplicate previous negative claims.
- **Data & alignment auditor:** inspect `^GSPC`, optional strictly-prior VIX feature availability and fold target maturity; audit PostgreSQL read-only snapshot and date-label/session limitations.
- **Model implementation agent:** implement only frozen targets/features/baselines/candidate in existing `src/quant/eda/` or `src/quant/models/` structure with minimal surface area.
- **Statistics agent:** implement matched-horizon QLIKE, paired intervals, dependence/multiplicity discipline and clear negative-result reporting.
- **Adversarial QA agent:** design fail-closed leakage, index-alignment, numerical stability, contamination and idempotency tests; guard ledger invariants.
- **Integration/report agent:** assemble CLI, deterministic manifests, visual figures, reproducibility instructions and final report.

The chief integrates and alone updates `EDA_MISSION.md` at each gate with short status, evidence links, precise decision, next action and unresolved assumptions. Subagents cannot silently change protocol or share parallel memory files. No uncontrolled exploration loops.

## 5. Required artifacts

Make a new timestamped run directory:

`reports/figures/YYYY-MM-DD_HH-mm-ss_phase28_gspc_variance_offline/`

Include at minimum:

- `phase28_protocol_frozen.json`, SHA-256, source snapshot description and query digest
- `feature_contracts.json`, `target_contracts.json`, `fold_manifest.json`, `dataset_audit.json`, and a gate-A audit record
- deterministic per-origin prediction/evaluation CSV/Parquet (only offline; if protected-label exclusions apply, omit protected records); common-row alignment digest
- `metrics_by_horizon.csv`, `paired_qlike_intervals.json`, `fold_diagnostics.csv`, `leakage_test_results.json`, `ledger_integrity.json`
- readable figures (QLIKE by horizon/model, per-fold differences, coverage/exclusion and stress diagnostics) without unsupported statistical claims
- `manifest.json` with hash/byte-size for all artifacts and reproducible command/version metadata
- `EDA/Final_Report/Phase28_GSPC_Variance_Offline_Study.md` with objective, protocol, exact sample, baseline comparison, uncertainty, limitations, evidence-indexed references, decision and next steps.

If a protocol gate blocks execution, still produce a self-contained **blocked** report / protocol issue list / test outcome. Do not fabricate missing artifacts or results.

## 6. Verification gate

Run targeted tests and, if feasible, the entire repository suite, plus `compileall`, CLI help/contract checks, `git diff --check`, full manifest sha/size verification, and figures sanity inspection. Report exact counts, skips and failures, never a fabricated total. Compare Phase 21 ledger file SHA and hash-chain anchor against pre-run recorded values; verify Phase 24 ledger remains in its entry state. Verify no protected target-label access, no provider fetch, no DAG trigger, no database write, no real forecast commitment.

A green test suite is necessary for engineering completion but **does not establish predictive power**.

## 7. Decision machine (must choose exactly one)

- `BLOCKED_PROTOCOL_INCOMPLETE`: draft missing essential frozen assumptions; no evaluation executed.
- `BLOCKED_DATA_OR_ALIGNMENT`: cannot construct causally admissible, consistent source/folds; no claim of predictive failure.
- `INVALID_EXPERIMENT_LEAKAGE_OR_INTEGRITY`: detected temporal leak or invalid artifact/ledger integrity; fail closed.
- `OFFLINE_NEGATIVE_RESULT`: complete valid trial, no reliable improvement versus frozen baseline; record uncertainty and avoid promotion.
- `OFFLINE_INCONCLUSIVE`: complete valid trial, evidence uncertain or insufficient to decide; do not promote.
- `OFFLINE_EXPLORATORY_IMPROVEMENT_NOT_VALIDATED`: fixed-panel candidate improves under preregistered exploratory gate; **still not independent/PIT/prospective validation** and not deployment authorization.

Do not select a status because it feels like progress. Final answer must state explicitly whether it ran the actual model study or only prepared it, how many models/feature sets/horizons were evaluated, the sample/fold counts, evidence and uncertainties, ledger preservation, tests, and remaining barriers to independent validation.

## 8. Explicit out of scope

No HMM, kernel regression, neural networks, adaptive feature engineering, strategy construction, trading/backtesting P&L, online inference, model registry, hyperparameter leaderboard, cherry-picking best asset/horizon, repurposing the XAUUSD holdout, provider authentication claims, scheduler repair, Airflow DAG execution, retroactive prospective forecasts, or moving/rewriting Phase 21/24 ledger data.

**Bottom line:** One small, deeply audited `^GSPC` variance experiment can be scientifically useful even when it returns a null result. The key milestone is a trustworthy, preregistered, reproducible offline comparison—not finding a winner.
