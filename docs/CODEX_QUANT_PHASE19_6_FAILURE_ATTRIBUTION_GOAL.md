# Codex Goal — Phase 19.6: Feature Failure Attribution & Research Direction

## Mission

Use **`$chief-of-staff`** to execute a rigorous, **diagnostic-first** follow-up to the completed Phase 19.5 Gate Repair & G1 Replay. Explain **why** the repaired, frozen Phase 19.2 G1 feature candidates failed their continuation criteria; separate genuine negative forecasting evidence from non-estimability, implementation issues, and strict-but-correct screening rules. Do **not** optimize or select features in this phase.

**Execution priority:** inspect existing code, frozen protocols, artifacts, reports, and `EDA_MISSION.md`; implement only the diagnostics and tests needed to answer the specific open questions. This is an academic quantitative research project, not a trading system.

## Authoritative starting facts (do not silently rewrite)

- Source of empirical observations: **read-only PostgreSQL warehouse**, with owner-provided academic ML research authorization. Reuse existing database connection and query infrastructure; no new external feeds, scraping, CSV substitution, or synthetic inputs in empirical results.
- Phase 19.5 snapshot: **2,076 real daily XAUUSD observations**, frozen snapshot hash matched.
- Repaired G1 replay: **54 evaluation identities** = **30 `COMPARABLE`**, **24 `NOT_COMPARABLE`**, **0 `REDUNDANT`**. All 30 comparable identities passed coverage but **0/30 passed all continuation criteria**. No feature selected in any of the nine outer folds. No outer candidate forecasts or candidate confidence intervals were produced.
- G2 and G3 **were not run**. Phase 19.3 historical output is immutable; Phase 19.5 result is `FIX_VALIDATED_G1_REPLAY_NEGATIVE`.
- Earlier Phase 19.4 identified undefined Pearson correlation for constant pairs incorrectly mapped to 1.0. The repaired behavior excludes undefined pairs from comparison; a candidate with no comparable pairs becomes `NOT_COMPARABLE` and fails closed.
- Phase 15.3 is the fair-information-cutoff benchmark, with EWMA(0.94) lowest pooled QLIKE on the explored sample. This does **not** constitute independent validation.
- Previous verification: 395 repository tests passed, one skipped. Historical PIT availability is not authenticated. Research status: `ACADEMIC_RESEARCH_ACTIVE` / `UNVERIFIED_EXPLORATORY_REAL` / not independently validated / not for trading.

**Research question:** What precisely accounts for the 24 non-comparable and 30 comparable-but-ineligible evaluations? Which limitations are methodological, data-dependent, numerical, or substantive? What new, genuinely distinct evidence would be required before reopening feature evolution?

## Non-negotiable guardrails

1. **No feature or model search:** Do not create new feature families, change frozen thresholds, run G2/G3, select winners, or tune configurations against inspected development results. Diagnostic calculations are not model-selection evidence.
2. **Respect immutable history:** Never overwrite Phase 19.2–19.5 protocols, historical reports, prior run directories, decisions, or checksums. Clearly label any new code/fix/protocol version and maintain traceability.
3. **PostgreSQL only for empirical data:** Read-only transaction or equivalent permissions. Never update tables, persist raw market rows, export row-level forecasts, or log credentials. Feature and target transformations based on real warehouse rows are valid real-data-derived observations; synthetic fixtures are for software tests only.
4. **No repeated external-license/PIT blocker:** Owner authorization is reported as owner-provided, not independently authenticated; missing historical PIT metadata is a **limitation**, not an exploratory-execution block. Do not claim verified PIT or executable trading profitability.
5. **No label peeking in feature gates:** Gate diagnostics may examine previously generated training/inner-fold development evidence; do not access protected holdouts or create unauthorized outer candidate evaluations. Preserve train-only information boundaries.
6. **Avoid post-hoc threshold relaxation:** Do not change the historical selection outcome based on diagnostics. If a gate is defective, report the defect and propose a **separately versioned future protocol**, not a backdated result.
7. **One shared Markdown file:** `EDA_MISSION.md` is the sole shared agent communication, checkpoint, and memory document. Only `$chief-of-staff` writes it. Subagents return structured findings to the chief; new artifacts/reports for this run may be JSON/CSV/plots and a final report if repository conventions require, but must **not** become alternate agent memory files.

## Chief-of-Staff orchestration

At start, read `EDA_MISSION.md`, then recover exact sources of truth, frozen G1 candidate definitions, correlation gate logic, stop thresholds, folds and prior diagnostics from the repository. Delegate *independent, read-only investigations* in parallel with explicit file ownership:

| Agent | Responsibility | Required evidence |
|---|---|---|
| A — Protocol & Gate Forensics | Trace every frozen gate, logical conjunction and numeric threshold, including candidate lineage and original outcome | Versioned gate specification; stage-by-stage 54-identity audit |
| B — Non-comparability Diagnosis | Explain 24 `NOT_COMPARABLE` outcomes from per-fold constants, missingness, minimal variance, alignment, available pairs | Mutually explicit root-cause flags; counts by candidate/horizon/fold; no false claims |
| C — Forecast & Loss Diagnostics | Analyze 30 comparable evaluations using only existing inner-fold development diagnostics | Signed QLIKE differences, positive forecast/target scale, fold heterogeneity, tail sensitivity |
| D — Statistical / Leakage Reviewer | Independently inspect chronological folds, information cutoffs, label purging, multiple testing and inference assumptions | Adversarial tests and mismatches; no holdout access |
| E — Knowledge & Synthesis | Review `docs/`, `output/pdf/Complete_EDA_Compendium.pdf`, Phase 15.3–19.5 reports and code comments for relevant, untested hypotheses | Source-path citations, explicit distinction between known results and proposals |
| F — Integration / Reproducibility | Implement small diagnostic CLI/report artifacts and scoped tests only where missing; run regression suite safely | Deterministic outputs, hash manifest, unit/integration summary |

Subagents must not modify each other's files or `EDA_MISSION.md`. Prefer reuse of existing project APIs to parallel reimplementations. If the repository supports fewer concurrent agents, the chief can schedule work sequentially while preserving evidence independence.

## Stage 0 — Preflight and protocol freeze

1. Locate Phase 19.2 frozen protocol, Phase 19.3 original run, Phase 19.4 gate repair, Phase 19.5 canonical replay and the exact training/evaluation entry points.
2. Verify source hash, frozen candidate identities, horizons (expected h=1/5/20), outer-fold identifiers, alpha grids and continuation gates from **actual repo artifacts**. Do not assume details that cannot be recovered.
3. Confirm 54 identities reconcile to 30 comparable + 24 not comparable, 0 redundant, 0 selected; if mismatch, **fail fast** with a discrepancy report before producing interpretations.
4. Freeze a Phase 19.6 **diagnostic protocol** that lists questions, calculations, error-handling, permissible data access, statistical comparisons and research decisions **before examining any newly generated diagnostics**. Record protocol hash. The analysis is retrospective and must be labeled as such.

## Stage 1 — Root-cause ledger for every evaluation identity

Produce **one row per evaluation identity** with stable keys (candidate ID, horizon, fold, model/config where applicable), without dumping raw source rows or per-origin predictions:

- Data eligibility and effective training sample size.
- Candidate and parent feature variance/unique-count after training-only transformations.
- Finite observation counts, missing/invalid percentage, and overlap with parent features.
- Number of `COMPARABLE`, undefined/constant, and excluded pairs; highest finite |Pearson| (if any).
- Gate input values, thresholds, status and explicit reason codes.
- Whether the gate was evaluated, failed, or was not applicable.

**Distinguish carefully:** `NOT_COMPARABLE` ≠ `REDUNDANT` ≠ `NO_INFORMATION` ≠ `FAILED_PERFORMANCE`. If one identity has multiple possible causes, preserve multiple flags and mark a **primary attribution** only where the evidence identifies it; never force mutually exclusive attribution without justification. Verify aggregates against 54/30/24/0 totals.

Check numerically difficult cases: all-constant vectors; one constant and one variable vector; near-zero variance; all-NaN; disjoint finite masks; zero comparable overlap; numerical overflow; an empty training fold. Undefined Pearson correlation must never be converted to 1.0 or 0.0 just to force a pass/fail.

## Stage 2 — Failure waterfall for the 30 comparable evaluations

For **each** eligible identity, reconstruct the strict continuation decision from already-frozen criteria, using preserved inner-fold measurements or a deterministic recomputation limited to the **same training-only/inner development scope**.

Deliver:

- A gate-by-gate pass/fail/not-evaluated matrix.
- Counts failing each gate (non-exclusive), the **first failure** in the frozen ordered gating logic, and counts that would remain after each gate (waterfall).
- Distribution of training/inner-fold paired QLIKE differences (define sign e.g. `candidate_minus_reference`; positive means worse).
- Fold coverage and effect heterogeneity; variance-floor and prediction-positivity checks.
- Separate estimates of **uncertainty** from **point improvement**; do not equate a confidence interval overlapping zero with proof of equality.
- Multiple-comparison scope and adjustment as actually defined by the protocol; no post-hoc selective tests.

If required inner-fold losses/predictions are absent, classify diagnostics as **not estimable** rather than inventing scores. Recalculation must be minimal, with exact model/feature/fold/config parity, and labeled retrospective. Do not generate outer candidate performance or re-rank candidates using information from protected evaluation folds.

## Stage 3 — Alignment and causality audit

Review the gap feature family especially for timestamp semantics and missing/effective-sample issues:

- For a forecast made at the assumed after-bar-close origin `t`, verify the features contain only observed data through the explicitly shared cutoff (no future `t+1...t+h` inputs).
- Align OHLC features and forward variance target precisely; honor the saved event-time/day-label convention without inferring historical PIT authentication.
- Ensure all model comparisons (Ridge, ElasticNet, EWMA reference) share forecast origins, targets and information cutoffs; audit any parent/candidate imputation and scaling as training-only.
- Purge overlapping training-label intervals at fold boundaries; verify that embargo conventions are implemented as specified.
- Check malformed OHLC, missing days, zero or invalid prices, gaps, constant features, incomplete folds and lead/lag off-by-one failures.
- Use **synthetic adversarial fixtures only** for targeted software invariants (future-row perturbations, constant-pair checks, alignment edge cases, repeated timestamps).

Report precisely whether the six previously non-estimable gap comparisons became diagnosable under corrected **diagnostic code**; do **not** change historical scoring conclusions or claim newly valid evidence without actual, admissible comparisons.

## Stage 4 — Independent interpretability and evidence review

Use prior PDF/docs and saved research findings to explain why these candidate definitions might carry little incremental predictive information **without turning explanations into proven causes**. Distinguish:

- Empirically demonstrated causes (e.g. exact constant mask or missing comparable pairs).
- Plausible mechanisms (e.g. signal already captured by rolling volatility / EWMA; weak conditional effect; target noise; regime instability).
- Unknowns requiring new data, new measurement frequency, a new preregistration or a genuinely untouched holdout.

Do not rerun broad EDA, mine a new feature family, or use retrospective subgroups to justify promotion. Research alternatives are allowed as a *future* proposal only, not an executed Phase 19.6 evolution.

## Stage 5 — Minimal engineering, tests and artifacts

Prefer extending existing diagnostic modules/CLI under:

- `src/quant/eda/`
- `src/quant/models/` **only if truly necessary**
- `tests/` following project conventions

Use a new collision-safe timestamped output folder:

`reports/figures/YYYY-MM-DD_HH-mm-ss_xauusd_phase19_6_failure_attribution/`

Required artifacts (filenames can follow repo patterns):

- `protocol.json` with protocol hash and source/fold/model fingerprints.
- `gate_failure_ledger.json` with **54 aggregate identity records** (no row-level source data).
- `failure_waterfall.json` with per-gate counts and exact status labels.
- `noncomparability_diagnostics.json` with root-cause attribution for 24 identities.
- `conditional_loss_diagnostics.json` for **permitted training/inner evidence only**, plus explicit not-estimable sections.
- `audit_summary.json` including the final decision and separately listed limitations.
- Diagnostic figures: a failure waterfall, non-comparability breakdown and inner-fold paired-loss distribution **only where grounded in available data**; no fake or placeholder plots.
- `manifest.json` listing artifact sizes and SHA-256 hashes, with reproducible run fingerprints and no secrets.

Do not persist raw XAUUSD rows, per-origin forecasts/labels or database credentials. Ensure figures do not leak raw values through embedded metadata. Record genuine and expected differences between repeat-run timestamps/directories separately from deterministic analytical output.

## Stage 6 — Verification and decision gates

### Tests (mandatory)

- Undefined, constant, near-constant, and all-missing correlation behavior; no comparable pairs fail closed.
- Row/identity reconciliation: exact 54 → 30 comparable + 24 not comparable, 0 redundant, 0 selected for frozen historical replay.
- Gate waterfall arithmetic and all continuation predicates.
- Date, OHLC, target-shift and shared-information-cutoff invariants.
- Train-only preprocessing and nested folds; purge and embargo boundary cases.
- QLIKE reference implementation (positive variance and unit matching), sign convention, finite and tail cases.
- Future-perturbation and duplicated/shuffled input tests.
- Deterministic same-snapshot/same-seed diagnostics.
- Read-only PostgreSQL access and no raw row persistence.

Run focused Phase 19 tests and the **full repository suite**, provided test entry points are safe and do not make unintended writes or network calls. Review and isolate unsafe integrations first; if a full suite cannot safely run, explicitly document why and what was executed. Run `py_compile`, CLI `--help` smoke tests, `git diff --check`, hash verification and a second deterministic diagnostic run.

### Exact final decision (choose one)

1. `FIX_GATE_OR_ALIGNMENT_BUG` — A reproducible implementation issue remains or is newly detected; report the failing invariant and minimal remediation, no model promotion.
2. `G1_DIAGNOSTICS_NEGATIVE` — All diagnostic invariants pass and available inner evidence does not justify continuation. Preserve Phase 19.5 negative outcome and recommend stopping this family on the existing development sample.
3. `INSUFFICIENT_DIAGNOSTIC_EVIDENCE` — Missing internal artifacts/measurements prevent reliable attribution; report the precise gap and a minimal legitimate next measurement (not a fabricated score).

These decisions cannot mean `PROMOTE_FEATURE` or `CONTINUE_G2_G3`. Any new future protocol must be separately proposed, frozen and justified; do not execute it in this phase.

## Acceptance criteria

Completion requires:

- Every one of the **54 identities** is traced to frozen gate inputs and reason codes or marked explicitly unrecoverable.
- Root-cause accounting of the **24 `NOT_COMPARABLE`** identities is backed by reproducible computations.
- The **30 `COMPARABLE` but ineligible** identities have a complete, numerically consistent gate failure waterfall.
- No protected evaluation labels, invented outer forecasts, new candidates, feature promotions, or G2/G3 evaluation.
- A reviewer can independently reproduce diagnostic aggregates without seeing raw market data.
- Existing Phase 19.3/19.5 results and historical decisions remain intact.
- Focused tests, safe full-suite status, clean diff, and verified checksummed artifacts are reported truthfully.
- `$chief-of-staff` updates **only `EDA_MISSION.md`** as the shared memory with the final decision, evidence locations, limitations, and next justified action.

## Execution instruction

**Start now.** Read the repository's actual Phase 19.2–19.5 artifacts and `EDA_MISSION.md` first, delegate bounded independent tasks, validate assumptions against code, implement the smallest necessary diagnostic additions, execute real read-only PostgreSQL analysis and adversarial software checks, and report the final decision. Do not respond with a plan alone; produce verified Phase 19.6 artifacts or a precise, reproducible technical blocker.
