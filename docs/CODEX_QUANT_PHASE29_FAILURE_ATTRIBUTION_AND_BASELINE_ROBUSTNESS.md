# CODEX / QUANT — PHASE 29 MASTER GOAL
## Cross-Asset Baseline Robustness, Ridge Failure Attribution, and Research Stop/Go Audit

**Execution mode:** Long-horizon, evidence-first orchestration via `$chief-of-staff` and bounded subagents.  
**Phase status at entry:** Phase 28.2 complete; decision `BOUNDED_OFFLINE_NEGATIVE_RESULT`.  
**Scope:** Diagnostic audit of already generated forecasts, losses, frozen protocols, and preserved research evidence. **Not** a new feature/model search.  
**Empirical source policy:** Only existing frozen Phase 28.2 artifacts and prior validated research artifacts are the primary input. PostgreSQL may be accessed **read-only, metadata-only where absolutely necessary to validate artifact identity**; do not query prices, future labels, or reconstruct new targets merely for diagnostics without recording an explicit necessity and confirming the existing artifact already contains the required quantities. Never fetch external market data.  
**Shared agent memory:** `EDA_MISSION.md` — sole shared Markdown checkpoint, written **only by the chief-of-staff**. Subagents return structured evidence to the chief; do not create alternate shared memory files.

---

## 0. Mission and non-negotiable boundaries

Investigate *why* the frozen four-input Ridge variance forecast underperformed EWMA(0.94) in the preregistered ^GSPC Phase 28.2 study at h=1/5/20. Evaluate robustness and interpretability of that negative finding using the **same fixed out-of-fold forecasts and matching rows**. Place this evidence alongside Phase 15.3 XAUUSD volatility-baseline results, **without implying a pooled cross-asset contest**. Distinguish statistical evidence, numerical failures, volatility-level effects, shocks, and infrastructure issues. Determine whether a genuinely new, pre-specifiable research question exists or whether the next action is to stop and await independent data.

Do not reverse or soften Phase 28.2's recorded negative decision. A diagnostic observation is not license for retrospective model changes. Preserve all original files and results, including negative findings.

### Hard prohibitions

1. **No model training, refitting, hyperparameter tuning, alternative Ridge alpha search, features, model family comparison, neural/HMM/kernel fits, resampling to generate new predictions, or retrospective forecast substitutions.**
2. **No changing frozen features, fold boundaries, horizons, targets, prediction floor, timestamps, evaluators, scoring rows, or Phase 28.1/28.2 decisions.**
3. **No leakage:** do not introduce future information into any interpreted decision or claim a prospective, PIT-verified, or independent-holdout evaluation.
4. **No lookahead via diagnostics:** all new subgroup, tail, and stratification analyses are explicitly *post hoc* explanatory, not confirmatory tests or eligibility criteria for selecting a model.
5. **No modification or opening of Phase 21 SQLite unless absolutely necessary; prefer file hash comparison against the saved anchor.** Never mutate Phase 21, create Phase 24 ledger, commit forecasts, or score pending forecasts.
6. **No Airflow/scheduler debugging or ingestion remediation.** Phase 26 remains `FIX_INGESTION_BUG_PENDING_VERIFICATION` and prospective status `BLOCKED_UNVERIFIED_CLOCKS`.
7. **No destructive cleanup and no git commit.** Worktree is known to be broadly dirty (~437 entries at Phase 28.2); preserve pre-existing work.
8. **No external market data or synthetic data used to support empirical market claims.** Synthetic fixtures permitted only for software tests.

If existing artifacts do not provide a required diagnostic field, classify it `NOT_ESTIMABLE_FROM_PRESERVED_ARTIFACTS` and state the minimal requirement. Never silently reconstruct an entirely new empirical study.

---

## 1. Mandatory intake: read before writing code

Read exact real repository paths and avoid assuming filenames beyond those below:

- `EDA_MISSION.md` — current chief checkpoint; all Phase 9–28.2 historical decisions.
- `EDA/Final_Report/Phase27_Feature_Readiness.md`
- `EDA/Final_Report/Phase28_GSPC_Variance_Offline_Study.md`
- `EDA/Final_Report/Phase28_1_Protocol_Reconciliation.md`
- `EDA/Final_Report/Phase28_2_GSPC_Variance_Execution.md`
- `reports/figures/2026-11-09_09-55-25_phase28_1_protocol_reconciliation/` — canonical Gate A source/fold/panel contract.
- `reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/` — run manifest, OOF forecasts, matched losses, fold audit, review, and other artifacts (discover exact file paths via manifest).
- `EDA/Final_Report/Phase20_Research_Reset.md`
- Phase 15.3 XAUUSD canonical/repro run and reports, including matched forecasts, fold summaries, paired intervals, and shock sensitivity where present.
- Phase 19.6 attribution conclusions and Phase 22–23 descriptive evidence as needed for negative-result deduplication.

**Verify that each referenced artifact actually exists.** Record exact path, SHA-256, size, protocol version, prior decision, and materialized contents/column schema before analysis. Reconcile any discrepancies as evidence, not by silently choosing a preferred version.

### Known frozen facts to preserve

- Phase 28.2 ^GSPC, 2,513 daily observations through 2026-11-05; PostgreSQL read-only repeatable-read source.
- Date-key digest begins `db306fe4` and ends `eb43bf1`; ordered-close digest begins `a8a294ea` and ends `8ffc534`. **Load the full digests from canonical artifacts; never treat abbreviated strings as checksum inputs.**
- Fixed panel = `squared_return`, `realized_variance_5`, `realized_variance_20`, `volatility_of_variance_20`. The six Phase 27 readiness rows were **not** six feature IDs.
- Forward cumulative realized variance, h in {1, 5, 20}, based on subsequent native observations. No sqrt target substitution.
- Exactly 63 Ridge fits occurred in Phase 28.2; **no additional fits in this phase.**
- Common out-of-fold matched counts h=1/5/20: **1,246 / 1,244 / 1,237** (sum 3,727, but horizon-overlapping forecasts are not independent rows).
- Paired Ridge-minus-EWMA(0.94) QLIKE mean losses: **+4.591 / +0.611 / +0.301**. Adjusted **upper** bounds: **+5.554 / +0.857 / +0.533**. Upper bounds >0 do not alone prove significant Ridge inferiority; inspect **lower** bounds and the original gate definition before statistical assertions.
- Phase 28.2 decision is fixed `BOUNDED_OFFLINE_NEGATIVE_RESULT`, with one executed protocol.
- Phase 21 ledger saved file SHA full anchor from canonical report: `657f679a5f9380b6643669a954674d9cc6937deb0a1e22585953b124cd509d72`; saved chain head `289edc7321db52a1bea2c53cfc97596ab27bc807f21d07ee82e70218547cfa63`; three forecasts pending. Phase 24 ledger absent.
- Phase 15.3 XAUUSD EWMA(0.94) had lowest pooled QLIKE among its compared baselines at h=1/5/20, but some paired confidence intervals cross zero. Cross-asset QLIKE magnitudes and horizons should not be treated as directly pooled unless a distinct, preregistered method justifies it (not within Phase 29).

---

## 2. Chief-of-staff orchestration

Chief owns planning, scope, artifact inventory, decision log, final integration, and exclusive writes to `EDA_MISSION.md`. Assign bounded, independent subagents when supported:

- **Evidence & Preservation Agent:** manifest checks, fingerprint reconciliation, worktree baseline, prior ledger anchors.
- **Loss Attribution Agent:** reproduce paired QLIKE arithmetic and partition attributable gaps *only from frozen forecasts*.
- **Tail & Horizon Agent:** outlier/shock diagnostics and fold/horizon heterogeneity; explicitly post hoc.
- **Numerical Diagnostics Agent:** variance positivity, floors, clipping, dynamic range, unstable prediction distribution, and calculation integrity without changing forecasts.
- **Independent Skeptic / Audit Agent:** independently recompute aggregation, assess unsupported inference, multiplicity/data reuse, check falsifiability and stop gates.

Limit agent overlap: one primary owner per derived file; independent reviewer generates **separate verification artifacts**. Subagents must not edit the shared memory. If no agent tool is available, execute these roles sequentially with explicit checklists; do not claim actual parallel execution.

Before work, write to the chief's mission checkpoint: problem statement, original locked decisions, detailed scope exclusions, worktree snapshot and artifact inventory plan. Record new checkpoints only at gates.

---

## 3. Gate A — Artifact sufficiency, identity, and provenance

1. Locate Phase 28.2 canonical manifest and verify all entries (reported 26 verified entries), protocol digest, file hashes/sizes, row counts, exact fold identities, forecast and target schemas, and independent review. Abort diagnostic claims if integrity fails.
2. Confirm Phase 28.1 source and ordered-close fingerprints match Phase 28.2, and fold contracts are unchanged. Where stored fingerprints cannot be evaluated without querying underlying data, label verification scope honestly; hash files only as appropriate.
3. Determine whether preserved data include each observation's `asset`, `horizon`, `forecast_origin`, `fold`, `predicted_variance` for Ridge/EWMA, `realized_variance`, `individual_qlike`, and any forecast-floor/information metadata. If missing, provide a coverage map per diagnostic.
4. Verify Phase 21 ledger bytes unchanged against saved full SHA-256; verify Phase 24 ledger remains absent. Never read protected, unscored forecast outcomes.
5. Store immutable baseline findings and status without modifying any original artifact. All outputs go under a **new** timestamped Phase 29 run directory.

**Gate A decision:** `ARTIFACTS_VERIFIED`, `PARTIAL_ARTIFACT_COVERAGE`, or `INTEGRITY_FAILURE`. On `INTEGRITY_FAILURE`, stop empirical diagnostics and produce a failure report.

---

## 4. Gate B — Reproduce frozen matched losses (not new evaluation)

Using the **existing OOF predictions and outcomes only**:

1. Recompute the original QLIKE according to the Phase 28.2 frozen formula, variance floor, weighting, fold definitions, and sign convention. Check exact predicted-variance transformations as stored. Do not apply alternative floors as substitutes for official scores.
2. Assert matched prediction-origin and target IDs for Ridge vs EWMA, one-to-one within each horizon/fold; identify any duplicates or missing rows. Preserve native observation-order semantics and purged fold audit.
3. Reconcile counts 1,246 / 1,244 / 1,237 and mean loss differences +4.591 / +0.611 / +0.301 within declared numerical tolerance, using canonical unrounded figures where present.
4. Reproduce **existing** familywise confidence intervals only if exact stored resample indices or deterministic protocol make replay unambiguous; otherwise validate bounds arithmetically and mark replication limitations. Do not select another bootstrap configuration after seeing losses.
5. Show absolute QLIKE for both models if materialized, plus paired differences and fold-level variation. State clearly that pooling repeated/overlapping horizons as independent forecasts is inappropriate.

**Gate B:** `LOSSES_REPRODUCED`, `PARTIAL_RECONCILIATION`, or `SCORE_MISMATCH`. A material mismatch stops interpretations.

---

## 5. Gate C — Pre-specified descriptive failure attribution (post hoc)

Apply the following **bounded** diagnostic battery to the **original frozen OOF rows**. For each, distinguish a visual explanation from a statistical test, and state whether the conclusion is descriptive, arithmetic, or inferential.

### C1. QLIKE tail concentration and shock sensitivity

- Rank paired loss differences by absolute contribution / positive deterioration **within each horizon**, not across incomparable units.
- Report top-1, top-5, top-10 contributions and fractions of total net paired loss, plus concentration ratio. For sums near zero, report the instability of percentage ratios rather than misleading numbers.
- Compare mean vs median vs trimmed descriptive summaries (e.g. fixed 1% and 5% trims, clearly labelled **sensitivity-only**). Leave the primary registered mean unchanged.
- Leave-one-largest-contributor-out and leave-one-fold-out diagnostic calculations; explicitly do **not** call these alternate official performance results.
- Examine shock days and whether high observed variance coincides with underprediction, extreme forecast scaling, or floors; avoid unsupported causal labels such as `bad provider bar` without evidence.
- Verify if heavy-tail attribution follows from actual frozen values; do not assume the ^GSPC results mirror the XAUUSD 2020 shock.

### C2. Forecast magnitude, calibration, and loss geometry

- Distribution summaries for forecast-to-target ratio, log forecast/target ratio (when target >0), positivity, near-floor hits, quantiles of forecasts and target, and large squared/log ratios. Handle target=0 and floor rules explicitly.
- Error decomposition into underforecast/overforecast cases; identify whether rare very-small forecasts dominate the QLIKE penalty.
- Optional reliability/conditional-bin plots only as *descriptive calibration checks*, with bins frozen before plotting (e.g. predefined quantile bins based on pooled forecast values and clearly post hoc), no threshold optimization.
- Do not claim Ridge is intrinsically misspecified or that a particular transform would improve results; distinguish symptoms from identified mechanisms.

### C3. Fold/horizon heterogeneity

- For each h, show per-fold count, Ridge QLIKE, EWMA QLIKE, paired mean, median, variance/dispersion, sign frequency.
- Diagnose whether deterioration is stable across folds vs concentrated in specific periods; no retrospective selection of favorable folds or horizon.
- Account for horizon overlap and temporal dependence; do not interpret h=1/5/20 as independent replications.

### C4. Numerical and implementation checks

- Check finite values, target support, positivity constraints, floor frequency, duplicate predictions, model identity hashes, feature availability cutoff and variance/volatility dimensional consistency.
- Compare computational implementation against frozen code and recorded configuration. No refit; no changing the official forecast stream.
- Document possible numerical issues as either `CONFIRMED`, `SUSPECTED`, `NOT_OBSERVED`, or `NOT_ESTIMABLE`; do not assert root cause without direct evidence.

### C5. Prior result comparison without metric pooling

- Contrast qualitative patterns with Phase 15.3 XAUUSD and Phase 19.6 attribution: EWMA baseline performance, concentrated loss tails, failed continuation gates, and historical selection/adaptivity.
- Display cross-asset **within-asset** evidence panels; no direct pooling of mean QLIKE values or common inferred effect size absent a separate method.
- Audit reused development histories, post-selection bias, and independent-sample absence. Explain why a repeated negative result is not proof of universal EWMA optimality.

**Strict work budget:** one registered diagnostic script/protocol, one pass per diagnostic family, at most two targeted bug-fix passes if tests reveal *implementation errors*. Do not use the diagnostic outputs to generate and test fresh candidates. Do not infer new model-selection gates from these analyses.

---

## 6. Gate D — Independent skeptical review

Have a reviewer independently inspect canonical inputs and derived summaries without trusting the main attribution code. Review at least:

- original vs recomputed QLIKE and row alignment;
- top shock contributions and aggregate arithmetic;
- the difference between a positive upper confidence bound and a statistically supported inferiority claim;
- horizon overlap, fold dependence, familywise adjustment, and post-hoc subgroup analyses;
- causal limitations: unverified PIT, session/source identity, independent holdout;
- any misleading conclusion framed as `Feature family X will win`, `Ridge can be fixed by tuning`, `EWMA is globally optimal`, or `prospective performance verified`.

Generate an independent review artifact with `PASS`, `PASS_WITH_LIMITATIONS`, or `FAIL`, reasons, checked hashes, numerical tolerances and unresolved questions. Do not mark reviewer independent if it only reruns the same helper function.

---

## 7. Gate E — Future research decision, without fitting

Generate an evidence-indexed, ranked **hypothesis registry**, not a new model protocol by default. Each entry must contain:

- hypothesis and falsifiable mechanism;
- new evidence uniquely supporting it vs existing negative results;
- what observable or acquisition/provenance evidence would change the decision;
- whether it reuses already-mined data or requires truly new observations;
- the minimal future preregistration; 
- status: `NO_NEW_EVIDENCE`, `DESCRIPTIVE_ONLY`, `ENGINEERING_FIX_NEEDED`, or `ELIGIBLE_FOR_SEPARATE_PREREGISTRATION`.

No automatic authorization to develop HMM, Kernel Regression, HAR, GARCH, neural networks, feature searches, or alternate EWMA decay. If a genuinely new question exists, propose **a bounded future protocol for human approval**, not an execution.

Choose one terminal decision with explicit gate logic:

- `STOP_NO_NEW_EVIDENCE` — verified diagnostics explain existing losses but do not justify a new study.
- `FAILURE_ATTRIBUTED_NO_PROMOTION` — defensible, reproducible mechanism attribution, still no model promotion.
- `SEPARATE_PROTOCOL_REVIEW_REQUIRED` — a novel falsifiable question merits independent preregistration but **not** immediate fitting.
- `BLOCKED_ARTIFACT_INSUFFICIENCY` — evidence cannot support required diagnostics.
- `INTEGRITY_OR_REPRODUCIBILITY_FAILURE` — material mismatch detected; preserve and stop.

In all cases preserve Phase 28.2's historical `BOUNDED_OFFLINE_NEGATIVE_RESULT` unchanged. Phase 29's decision is a distinct diagnostic decision.

---

## 8. Verification / adversarial tests

Add focused synthetic/unit tests for any new diagnostic code, covering:

- QLIKE reproduction across small positive forecasts and targets, zero-target edge semantics, near-floor values, non-finite numbers;
- exact one-to-one paired origin/fold/horizon alignment and detection of duplicates;
- contribution decomposition summing exactly (within tolerance) to original loss gap;
- top-k and trim definitions with deterministic ties;
- leave-one-out and leave-one-fold-out arithmetic;
- assertions that diagnostic scripts cannot fit models, read new market data, commit forecasts, or alter originals;
- exact manifests and stable nonchanging input artifact SHA-256.

Run focused suite, relevant repository suite, `compileall` or equivalent, existing CLI help smoke checks, `git diff --check`, and final full suite when feasible. Record **actual** test counts and failures, do not assume prior Phase 28.2 522-pass result persists. Verify new artifact manifest hashes/sizes. Compare worktree changes against pre-run state; no destructive cleanup or git commit.

---

## 9. Required deliverables

Write **new** outputs (never overwrite earlier run artifacts):

1. `EDA/Final_Report/Phase29_Cross_Asset_Baseline_Failure_Attribution.md` — executive answer, gates, tables, figures, explicit limits, decision.
2. `reports/figures/YYYY-MM-DD_HH-mm-ss_phase29_baseline_failure_attribution/` containing:
   - `input_artifact_inventory.json` + baseline digests;
   - `diagnostic_protocol.json` (frozen before reading loss patterns);
   - `score_reconciliation.json`;
   - `paired_loss_attribution_by_horizon.csv` **only if original OOF data already permit it**; otherwise absence documented;
   - `tail_sensitivity.json`, `fold_horizon_diagnostics.csv`, `numerical_audit.json` as estimable;
   - labeled plots for tail concentration, forecast magnitude, and per-fold effects (do not invent figures from unavailable columns);
   - `cross_asset_evidence_matrix.md` / `.json` with separate XAUUSD vs ^GSPC context;
   - `future_hypothesis_registry.json` with stop/go reasoning;
   - `independent_review.json` and final `manifest.json` with SHA-256 and sizes.
3. Chief-only update to `EDA_MISSION.md` recording inputs, negative result preservation, Gate A–E outcomes, rejected hypotheses, and next action.
4. Concise terminal summary including: which artifacts were reused, whether each statistic was estimable, whether a genuine failure mechanism was established, limits, tests, unchanged ledger hashes, phase decision, and reproducible paths.

If a required deliverable is impossible without new observations, state that explicitly and produce a partial evidence report. Never fabricate missing artifacts, model outcomes, values, dates, or test totals.

---

## 10. Definition of done

Phase 29 is complete **only when** original Phase 28.2 results are preserved, input artifacts are verified, matched-loss arithmetic is reconciled or a documented block exists, diagnostics are explicitly post-hoc and limited, independent review is recorded, no new fits or forecasts are made, reproducibility checks finish, and one terminal Phase 29 decision is issued.

**Ultimate research question:** *Can we explain the existing Ridge–EWMA variance-loss gap and identify any genuinely new falsifiable evidence, without turning an already inspected development sample into an adaptive feature/model search?*

Proceed autonomously through bounded diagnostics. Do not request routine approval for non-destructive reads of existing artifacts. **Stop** at any empirical integrity or source-mismatch gate; never repair results to force a favorable conclusion.
