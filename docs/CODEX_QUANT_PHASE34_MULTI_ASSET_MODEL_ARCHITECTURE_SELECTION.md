# Phase 34 — Multi-Asset Research Synthesis & Model Architecture Selection

## Codex mission prompt

Use **`$chief-of-staff`** as the lead orchestrator. Execute a bounded, evidence-led, multi-agent research synthesis that determines whether any genuinely different model architecture merits **one separately authorized offline experiment** after the XAUUSD, `^GSPC`, and `DX-Y.NYB` variance studies. This phase is **protocol/design only**: no model fitting, new predictive scoring, tuning, feature search, or prospective forecast commitment.

**Current status and historical anchors (verify against repository; do not silently overwrite):**
- Phase 15.3 XAUUSD: the frozen historical variance baseline comparison found EWMA(0.94) lowest pooled QLIKE among the tested baselines at h=1/5/20. Multiple confidence intervals crossed zero. Historical observations were repeatedly inspected; findings are exploratory, not independently validated.
- Phase 28.1: `^GSPC` four-input frozen panel (`squared_return`, `realized_variance_5`, `realized_variance_20`, `volatility_of_variance_20`), cumulative forward realized variance h=1/5/20, preregistered purged folds and source digest.
- Phase 28.2: `^GSPC` `BOUNDED_OFFLINE_NEGATIVE_RESULT`; Ridge-minus-EWMA mean QLIKE differences +4.5913 / +0.6109 / +0.3009 at h=1/5/20; 3,727 paired origins, 63 Ridge fits.
- Phase 29: failed reconciliation and quarantined post-stop outputs; **never** reuse them as empirical findings. Original mismatch cause unknown.
- Phase 29.2: `QLIKE_EVIDENCE_CERTIFIED` for archived Phase 28.2 row scores and recorded bootstrap bounds after independent replay; this does not authenticate source clocks or the historical Phase 29 exception. Phase 21 ledger byte hash matched anchor in latest verification, but logical chain investigation was not completed and the earlier contradictory hash observation was not explained.
- Phase 30: `DIAGNOSTIC_ATTRIBUTION_COMPLETE_NO_NEW_MODEL_EVIDENCE`. Positive QLIKE tail accounts for much of the Ridge mean gap, but negative findings remain after removing the five largest positive-loss rows. Attribution is arithmetic/descriptive, **not causal**. XAUUSD historical study is `NOT_COMPARABLE` for direct pooled inference with `^GSPC`.
- Phase 31: 4 multi-asset tracks considered; DXY was the only conditional candidate. XAGUSD Jan 29 2026 extreme return remains unresolved/quarantined; VIX clock/units, macro and COT release/vintage clocks remain unresolved.
- Phase 32: separate DXY four-feature native-variance study protocol conditionally approved, source fingerprint gate required.
- Phase 33: DXY `BOUNDED_OFFLINE_NEGATIVE_RESULT`; Ridge-minus-EWMA mean paired QLIKE +2.076013 / +0.108586 / +0.075815, one-sided adjusted upper bounds +2.505058 / +0.175195 / +0.150415, h=1/5/20; 3,727 paired rows, 99 Ridge fits; independent replay matched 7,454 row scores and bootstrap bounds. **Positive upper bounds alone do not establish statistically robust EWMA superiority**; seek full intervals before stronger statements. Validator and summary-writer defects were repaired without a model refit; verify regression coverage and preserved output identity.
- Phase 21: 3 original XAUUSD forecasts pending; Phase 24 ledger absent. No on-time prospective certification because source, session, bar-completion, and PIT clocks are unverified. Phase 26 ingestion verification is paused at `FIX_INGESTION_BUG_PENDING_VERIFICATION` per owner direction.

### Mission question
> Which, if any, **one** non-Ridge model-family hypothesis is justified by existing, reproducible evidence; on which target/asset; with what causal information set, meaningful falsification criterion, and constrained research budget? If evidence is inadequate, explicitly stop rather than create a candidate to fill a quota.

## Non-negotiable operating rules

1. **Shared agent memory:** `EDA_MISSION.md` is the single shared Markdown memory/checkpoint; only chief-of-staff writes to it. Subagents return structured findings to the chief, and avoid creating competing shared memory files. Existing phase reports and immutable artifacts are evidence, not interchangeable shared memories.
2. **Data access:** prioritize existing verified reports, contracts, run manifests, row-level diagnostics, and frozen forecasts. Read-only metadata access to PostgreSQL is permitted **only if essential to determine feasibility**, with rationale logged beforehand; do not read outcome labels, fit, or build new targets. Never query a protected holdout. No web/provider fetch unless explicitly authorized.
3. **No execution in Phase 34:** Do not train, refit, retune, benchmark, backtest, make fresh forecasts, recompute post-hoc predictive metrics for new candidates, or run broad automated model search. Mathematical/engineering feasibility simulations may use synthetic fixtures exclusively and must be clearly marked synthetic.
4. **Preserve history:** never edit Phase 9–33 frozen protocols, metrics, forecast CSVs, SQLite ledgers, or original manifests. Do not change the preregistered decision after seeing results. Verify input artifacts' fingerprints before relying on them. Place *new* Phase 34 outputs in a timestamped folder under `reports/figures/YYYY-MM-DD_HH-mm-ss_phase34_architecture_selection/`.
5. **Honest labels:** development-sample results are exploratory; descriptive evidence is not predictive evidence; a candidate architecture is not a selected model; source identity/PIT/independent holdout are unverified. Keep forecast readiness and offline research readiness independent. Do not require authenticated historic PIT as a blanket blocker for a clearly labelled, native-order, offline classroom feasibility exercise; do require a documented forecast-information assumption and leakage controls.
6. **Multiple-testing budget:** historical research has extensively reused the same XAUUSD and `^GSPC` data. Do not select based on unregistered favorable retrospective results. Treat all new protocol ideas as hypotheses needing new data for confirmation, even when an offline feasibility protocol is frozen.
7. **Dirty worktree:** inventory Git status and source fingerprints; never reset, clean, commit, rebase, or modify unrelated changes. If any code repair is required, create a documented proposal rather than making broad fixes; Phase 34 primarily writes new reports, tests of contracts if necessary, and the single mission checkpoint.

## Orchestration design

Chief delegates parallel, read-only tasks with non-overlapping ownership:
- **Evidence/Provenance Agent:** trace XAUUSD, `^GSPC`, DXY findings and confidence limits to exact reports, manifest hashes, protocols, frozen score and review identities; distinguish mathematically reproducible from independently authenticated.
- **Statistical Risk Agent:** inspect effects of tail concentration, proper scoring rule QLIKE, baseline error asymmetry, overfitting/adaptive reuse, selection bias, and multi-horizon dependence; do not treat post-hoc attribution as validated mechanism.
- **Feature/Target Contract Agent:** inventory available causal feature definitions, target transformations, information cutoffs, lagged availability assumptions and overlap of old hypotheses; preserve four-vs-six distinction (feature IDs vs horizon readiness rows).
- **Architecture Agent:** reason over at most **four** candidate families below, using evidence and complexity constraints rather than new scores.
- **Protocol & Independent Review Agent:** challenge every candidate for distinctiveness, identifiability, leakage, calibration, comparative baselines, fold design, falsifiability and required data; independently check the final design against the evidence ledger.

Chief resolves disagreements with explicit evidence references, including dissent; report gaps rather than voting away uncertainty.

## Gate 0 — Evidence and reproducibility lock

Build an immutable evidence inventory with: phase, claim, exact file path, SHA-256, sample, target scale, horizons, rows, model family, evaluation metric, uncertainty method, source assumptions and comparability status. In particular:
- Verify Phase 28.2 and 33 independent score/uncertainty audit outputs and manifests before citing them as certified.
- Preserve Phase 29 quarantine exclusions.
- Confirm whether Phase 33's two repaired implementation defects have regression tests and distinguish repair of report code from rerunning the model.
- Do not average raw QLIKE levels across assets, horizons, targets, or dissimilar folds.
- Check whether confidence-interval **lower bounds** and fold-level evidence support a stronger claim; if unavailable, keep narrower `FAILED_IMPROVEMENT_GATE`, not `EWMA_STATISTICALLY_SUPERIOR`.

If fundamental evidence hashes fail, stop on `BLOCKED_EVIDENCE_INTEGRITY` with exact affected artifacts, no candidate recommendation.

## Gate 1 — Question taxonomy and negative-result learning

Synthesize what was actually tested and what was not, in separate columns:
- target: daily/aggregated cumulative realized variance, volatility (square-root) and risk event are not interchangeable;
- asset: XAUUSD, `^GSPC`, DXY must not be treated as pooled independent replications;
- information set: lagged/native OHLC, lagged VIX under strict-prior assumption, macro/COT only with publication/revision controls;
- model/algorithm: Ridge and existing baselines, HAR/GARCH on XAUUSD, prior hypothesis families; do not generalize a Ridge failure to all linear methods or all nonlinear methods;
- observed failure: QLIKE mean gap, positive-tail concentration, forecast scale/calibration patterns, and uncertainty limits;
- evidence gap: architecture-level mechanism is **not yet established**.

Create a `tested_vs_unexplored_matrix` with deduplication keys referencing the earlier phase index. Never relabel an old failed experiment as novel.

## Gate 2 — Evaluate bounded candidate families (design-only)

Compare **at most these four families**, and allow `NONE`:

1. **Fixed multi-scale/HAR-like linear specification:** interpretable aggregation of lagged realized variance. Note XAUUSD HAR Ridge negative historical evidence; for a new asset require an explicit distinction, not a formula remix. Must include EWMA(0.94) as baseline.
2. **State-aware volatility / HMM:** regime probabilities estimated **only** using training history, causal online filtering (not full-series smoothing), deterministic label handling, stable states, and state uncertainty. Require a hypothesis for why regimes improve a proper variance score out of sample, not just describing clusters.
3. **Kernel/nonparametric conditional variance:** predeclared kernel, bandwidth-selection budget, distance scaling fitted within each training fold, effective sample size, tail calibration and complexity checks. No unbounded kernel/bandwidth sweep.
4. **EWMA calibration/conditioning extension:** predeclared calibration map or state conditioning learned train-only; distinguish from retuning lambda after historic outcomes. Test against the fixed original EWMA baseline, with clear falsification rules.

For each family, provide: causal hypothesis, mechanism distinct from Ridge, supported vs speculative evidence, exact allowable features, target and asset scope, minimum observations, sample/effective-state feasibility, hyperparameters and upper bound on training fits, computational cost, robustness to tails, failure modes, interpretability, data-timing dependencies, leakage risks, proposed negative controls, and reasons to reject. Do **not** use the existence of more complex models as an argument for trying them.

## Gate 3 — Asset and data feasibility

Review all existing asset families instead of silently defaulting to `^GSPC`:
- `^GSPC`: usable archived four-feature contract; already inspected development history; any new architecture is exploratory and selection on the same data is adaptive.
- DXY (`DX-Y.NYB`): frozen exploratory variance contract but provider symbol/interval/session not authenticated; Phase 33 negative baseline comparison.
- XAUUSD: extensive development reuse and legacy negative evidence; prospective ledger pending.
- XAGUSD: unresolved Jan 29 anomaly; retain quarantine for predictive commitment. May describe an outlier-robust offline *design*, but cannot silently clean it or promote a candidate based on the quarantined event.
- VIX: index level needs unit/horizon transformation; same-date market-session availability not proven.
- CPI/DFF/DFII10/GOLD COT: observation dates are not release availability; macro vintage and weekly COT delays must be modeled or blocked for predictive features.

For every proposed panel, document forecast-origin event ordering, lookback, strict-prior cross-asset joins, warmup losses, native observation counts, target maturity and purging. A feature may be engineering-ready and still not be validated.

## Gate 4 — Select 0 or 1 hypothesis and draft only if justified

Use a predeclared rubric with defensible evidence, not post-hoc rankings disguised as validation:
- Distinctness versus already-tested Phase 9–33 claims (25%)
- Temporal/data feasibility without unverifiable information leakage (25%)
- Falsifiability against simple strong baseline on proper loss (20%)
- Statistical power/complexity relative to available folds and observations (15%)
- Interpretability, reliability and implementation cost (15%).

Record each criterion as `PASS`, `CONDITIONAL`, or `FAIL` with a one-paragraph explanation; scores are prioritization heuristics, never empirical p-values. Hard-fail if target or information set cannot be defined without leakage, or if the novelty claim is not substantively different. **Never force a winner.**

If and only if one hypothesis passes, prepare a **DRAFT (not approved) Phase 35 protocol** containing:
- precise asset, source identity/snapshot fingerprint requirement and source drift stop;
- exact target and horizon with units, positivity/QLIKE floor;
- fixed feature IDs and formula/lag availability contracts;
- exact outer/nested chronological folds, purge/embargo and sample-count verification to be frozen in a separate preregistration gate;
- fixed EWMA and other relevant non-learned baselines;
- candidate model, training-only transforms, alpha/bandwidth/state grid, deterministic seeds, optimizer and capped fit budget;
- primary preregistered endpoint and signed paired-loss improvement rule;
- within-fold dependent block bootstrap or justified dependence-aware uncertainty, multiplicity control, CI lower/upper bounds, tail diagnostics as secondary only;
- exact row keys, saved forecasts/targets and score provenance, independent score and uncertainty replay;
- explicit exploration vs confirmation labels, holdout policy, stop conditions and safeguards against repeated data snooping.

Do not assert `READY_TO_EXECUTE` in Phase 34: the draft must receive a **separate** independent Gate A preregistration/source/fold freeze and owner authorization before any fitting. If no candidate qualifies, publish a concrete negative decision and prerequisites to reopen research.

## Gate 5 — Independent skeptical reviewer

A reviewer who did not author the candidate ranking must audit:
- dedup against Phase 9–33;
- unsupported equivalence between different assets or QLIKE scales;
- unsupported use of upper CI bound as proof of EWMA superiority;
- hindsight bias due to three repeatedly inspected development series;
- temporal validity under source-clock uncertainty;
- any assumption that a Phase 32/33 protocol automatically transfers to a different model family;
- architecture complexity and fit budget;
- alignment between the final verdict, evidence links, and actually executed work.

Reviewer verdict is one of `PASS_DRAFT_ONLY`, `FAIL_UNSUPPORTED_HYPOTHESIS`, `FAIL_DATA_OR_TIMING`, `FAIL_REUSE_OR_MULTIPLICITY`, `FAIL_AUDIT_TRAIL`. A review of file hashes alone is not sufficient; reviewer must inspect claim-level evidence and protocol text.

## Gate 6 — Reporting, preservation and final decisions

Write a comprehensive report at `EDA/Final_Report/Phase34_Multi_Asset_Model_Architecture_Selection.md`, plus a timestamped Phase 34 run directory with:
- `evidence_inventory.json` / `.md` with refs and SHA-256;
- `tested_vs_unexplored_matrix.csv`;
- `candidate_architecture_cards.json`;
- `feasibility_and_risk_matrix.csv`;
- `hypothesis_rubric.json` and `candidate_dissent.md`;
- `independent_review.json` including concrete review notes;
- `phase35_draft_protocol.md` **only if** a candidate passes, clearly stamped DRAFT;
- `run_manifest.json` enumerating existing files and sha256/size verification;
- `verification_results.json` including exact operations performed and not performed.

Avoid placeholder metric CSVs, fake charts, fabricated fold counts, or unused empirical output stubs. All diagrams must represent documented relationships. Update `EDA_MISSION.md` **only by the chief** with findings, open blockers, original negative decisions retained, and next evidence needed. Verify `git diff --check` and output manifest; run only focused synthetic/contract tests if code is touched. Report full-suite tests as `NOT_RUN` unless actually executed.

Choose **exactly one** final decision:
- `PHASE35_DRAFT_HYPOTHESIS_READY_FOR_PREREGISTRATION_REVIEW` — one evidence-justified draft, **not** execution approval;
- `NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED` — no justified next model family on currently inspected evidence;
- `BLOCKED_DATA_TIMING_OR_FEASIBILITY` — a specific contract constraint prevents a defensible draft;
- `BLOCKED_EVIDENCE_INTEGRITY` — foundational artifacts failed verification;
- `REVIEW_FAILED` — skeptical review found unsupported claims.

In all cases explicitly state: **no Phase 34 model fit, no new target scoring, no forecast commitment, no independent performance claim.**

## Final answer format (return to owner in chat)

Provide:
1. Decision and one-paragraph rationale.
2. Audit summary of each of the three historical markets, with counts, metrics and limitations accurately attributed.
3. Candidate-family comparison table with reasons for inclusion/exclusion.
4. Any single selected hypothesis, or `NONE`, with exact falsifiable prediction and required information set.
5. If candidate: draft Phase 35 scope, what remains to freeze and why execution is still unauthorized.
6. Independent reviewer verdict and dissent.
7. Verification/testing/manifest counts and changed-file inventory.
8. Exact report/artifact paths and next single actionable gate.

**Do not conflate scientific progress with an obligation to choose a new model. A well-supported stop is a valid Phase 34 completion.**
