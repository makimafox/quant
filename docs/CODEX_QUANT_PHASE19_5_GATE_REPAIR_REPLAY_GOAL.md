# Codex Goal — Phase 19.5: Gate Repair, Gap-Feature Alignment & Controlled G1 Replay

## Mission

Use **`$chief-of-staff`** to execute a long-horizon, multi-agent, implementation-first research task in the existing Quant repository. **Do not rebuild the pipeline from scratch.** Diagnose and test the Phase 19.4 correlation-gate correction, investigate why the six gap-feature conditional comparisons were non-estimable, and run **one controlled, versioned replay of the frozen Phase 19.2/19.3 G1 protocol** on the existing PostgreSQL XAUUSD research snapshot **only after the required preflight gates pass**.

The key outcome is a defensible answer to: *Did the corrected gate or alignment logic change candidate eligibility and, if so, does any eligible candidate add predictive value beyond parent models and EWMA under matched forecast conditions?* A valid **negative, non-estimable, or blocked** result is a successful research outcome.

This is academic, non-trading research. The project owner has confirmed permission to use the existing PostgreSQL warehouse for academic ML training/testing; record that as **owner-provided**, not independently verified vendor evidence. Do not restart the same source-rights review solely for absence of a vendor letter. Historical PIT availability remains unverified and must be labeled as such. Preserve all pre-existing research conclusions and artifacts.

## Baseline Context — Do Not Rewrite History

- Phase 15.3: matched-cutoff XAUUSD variance benchmark, seven models over 5,322 horizon-origin forecasts (h=1,5,20); EWMA(0.94) had the lowest pooled QLIKE, but some familywise paired intervals crossed zero. Decision: `RESEARCH_NEGATIVE_RESULT`.
- Phase 19.2: frozen OHLC gap/range-asymmetry evolution protocol; up to three generations, three candidate definitions per generation, nested chronological evaluation; none yet established as predictive.
- Phase 19.3: PostgreSQL-only 2,076-row daily XAUUSD snapshot (2016-11-06 to 2024-11-19), G1 stopped with 0/54 gates passed; no G2/G3 and no outer candidate comparisons.
- Phase 19.4: previous undefined Pearson correlations from constant feature pairs were incorrectly stored as `1.0`. Fix excludes undefined pairs and marks candidates without comparable pairs `NOT_COMPARABLE` / fail-closed. **Historical 0/54 remains a historical result**, not retroactively revised.
- Phase 19.4 conditional study: three estimable body-range mean QLIKE changes were adverse/inconclusive, with intervals crossing zero and Holm-adjusted p-values of 1.0. Six gap-feature comparisons were **non-estimable**. Decision: `FIX_GATE_OR_ALIGNMENT_BUG`.
- Phase 19.4 verification reported 372 passed and 1 skipped in the full repository suite.

Read `EDA_MISSION.md`, the Phase 19.2–19.4 reports, protocol files, and exact implementation/tests **before making changes**. Treat these summaries as orientation; resolve code-level details from repository artifacts.

## Hard Constraints

1. **PostgreSQL is the only empirical observation source.** Use existing read-only warehouse adapters/configuration; do not query TradingView/Yahoo/FRED/COT or read CSVs as alternate empirical sources. JSON protocols and prior artifacts may be read for comparison, not as replacement empirical observations. Do not mutate warehouse tables or persist raw market rows or per-origin prediction rows unless current project policy explicitly permits them; prefer aggregate metrics and hashes.
2. **Real X and Y:** empirical features and targets must derive exclusively from real PostgreSQL observations. Synthetic fixtures are for tests only and never included in empirical scores.
3. **Single shared Markdown memory:** `EDA_MISSION.md` is the sole inter-agent shared memory, decision log, progress checkpoint and summary. `$chief-of-staff` is the **only writer**. Other agents report to the chief through task responses and own distinct code/test/artifact paths. Ordinary project reports and machine-readable run artifacts are permitted, but do not create additional agent-memory/checkpoint Markdown files.
4. Preserve older protocol, runs, gate results and experiment ledger. Any corrected replay **must receive a new protocol version, ID, checksum and timestamped output directory**; don't overwrite or silently amend historical metrics.
5. **No silent threshold changes or search-budget reset.** The correlation threshold and selection criteria remain frozen. Any necessary bug fix must be separately classified, justified, tested and versioned. If the freeze is insufficiently specified, stop and document ambiguity rather than inventing values.
6. For empirical claims use `UNVERIFIED_EXPLORATORY_REAL` / `NOT VALIDATED / NOT FOR TRADING`. Unknown historical PIT clocks are a limitation, not a blocker for the owner-authorized academic experiment. Do not claim independent validation, statistical certainty or profitability.
7. Keep numerical correctness and chronological leakage controls: common after-close forecast cutoff, horizon-specific target definitions, purging of overlapping labels, appropriate embargo, train-only transforms/selection/tuning, nonnegative realized variance, strictly positive finite forecast variance, and deterministic seeds.

## Agent Organization and Parallelism

Chief should inspect file ownership and dependencies, then delegate non-overlapping workstreams in parallel where safe:

- **Agent A — Gate Forensics and Numerical Semantics:** analyze constant/near-constant/NaN/zero-overlap correlations; formally specify `COMPARABLE`, `NOT_COMPARABLE`, `REDUNDANT`, and other gate outcomes; verify repaired gate, no NaN-as-1 coercion, and threshold semantics. Own targeted gate code/tests.
- **Agent B — Gap Alignment and Target Contracts:** trace gap feature timestamps, prior-close/open relationships, market-session boundaries, missing opens, NaNs, folds, horizon labels and eligible origins; locate exactly why six comparisons were non-estimable. Own alignment code/tests. **Never fabricate opens or backfill missing bars from future rows.**
- **Agent C — Evaluation and Statistical Audit:** independently check matched forecast keys, exact target values, information cutoffs, QLIKE reference formula, variance floors, inner/outer fold boundaries, overlap-aware block resampling and experiment multiplicity. Own audit tests/review code.
- **Agent D — Knowledge and Protocol Review:** read `docs/`, `output/pdf/Complete_EDA_Compendium.pdf`, Phase 15.3–19.4 reports and frozen protocols for contradictory assumptions. Provide evidence-linked recommendations to chief; do not invent new hypotheses for this phase.
- **Agent E — Integration and Reproduction:** own CLI integration, manifest verification, artifact schema, safe full-suite test inventory and reproducible run comparison. Coordinate interfaces before editing overlapping modules.

**Chief** controls execution order and sole-writes `EDA_MISSION.md` after checkpoints; integrate and review every agent change, resolve conflicts and execute final go/no-go decision. Avoid running competing empirical experiments concurrently against the same evolving protocol.

## Phase 0 — Preflight and Freeze Recovery (Required Before Replay)

- Inspect `git status`, relevant code, tests, Phase 19.2 frozen protocol/hash and Phase 19.3/19.4 reports.
- Recover exact candidate definitions, feature lineage, parent reference, model configs, correlation-gate formula/threshold, target horizons, folds, embargo, seeds, training budget, multiple-testing rules and allowed claims.
- Confirm the warehouse target/sample and source digest match the intended research snapshot; never silently substitute a changed dataset or use an already inspected segment as a protected holdout.
- Make a **replay change manifest**: what is a bug fix vs what must remain frozen. If the correction changes evaluation sample, forecast timing, targets or hypothesis family, stop and request a new protocol rather than calling it a like-for-like replay.
- Classify exact source of each G1 failure in the prior ledger. Separate `CORRELATION_UNDEFINED`, `NOT_COMPARABLE`, `HIGH_CORRELATION`, `MISSING_FEATURE`, `ALIGNMENT_ERROR`, `INSUFFICIENT_SAMPLES`, and downstream gate failures. Do not count 54 evaluations as 54 independent features.

**Gate P0:** All key definitions recovered and reconciliation of the historical counts completed, or finish with `BLOCKED_PROTOCOL_AMBIGUITY` plus actionable evidence.

## Phase 1 — Correlation Gate Repair Verification

Create a documented decision table and focused regression tests for:

- Constant–constant, constant–varying, and varying–varying pairs; zero variance and near-zero variance with numeric tolerance.
- No common finite observations, small overlap, and pairwise missing-value behavior.
- Positive and negative correlations near the frozen absolute-correlation threshold.
- Repeated values, numerical overflow, feature scaling and deterministic ordering.
- A candidate with some valid comparable pairs and some undefined pairs: compare only valid pairs, while reporting complete coverage and reasons.
- A candidate with **no valid comparable pairs**: `NOT_COMPARABLE`, fail closed; never imply low redundancy from missing evidence.
- Check whether folds count duplicated features from monotone transforms that preserve rank and whether the gate uses Pearson vs Spearman exactly as frozen.

Use fixed numerical fixtures and property tests where practical. Include assertions that source Pearson undefined values are **never** silently replaced with `1.0`, `0.0`, or an invented correlation.

**Gate P1:** Gate semantics are deterministic, transparent and validated independently.

## Phase 2 — Gap-Feature Non-Estimability Root-Cause Analysis

For each of six earlier non-estimable comparisons, produce **reason codes** and diagnostic counts by horizon/fold:

- Nominal rows, valid lagged feature rows, valid target rows, common forecast origins, inner training samples, outer evaluation samples and purged/embargoed rows.
- Verify whether the input has true open prices and whether overnight gaps are meaningful for the gold daily session convention; do not assume an equity-market overnight gap model automatically fits XAUUSD.
- Confirm feature-known-at timing: use only past/current **completed** OHLC observations under the declared origin, and no future forward-filled gaps or fitted statistics.
- Check for zero/nonfinite denominators, constant feature within folds, inadequate finite overlaps and group/index alignment mistakes.
- Test a representative synthetic fixture where a valid gap signal exists and an adversarial fixture where it cannot be identified. Keep such fixtures outside empirical results.
- Make the smallest justified code correction with new regression tests; report when the underlying data cannot support a feature, rather than force estimability.

**Gate P2:** Each previously non-estimable comparison is explained; alignment correctness is verified. A genuinely non-estimable feature remains excluded.

## Phase 3 — Controlled Post-fix G1 Replay (Conditional)

Run **only if P0–P2 pass** and the original freeze remains comparable.

1. Use the frozen G1 candidate definitions and exactly the same intended warehouse sample, horizons h=1/5/20, forecast convention, evaluation budget, thresholds and fixed seed. No newly invented features or hyperparameter sweeps.
2. Snapshot/read PostgreSQL in a read-only, repeatable manner; capture dataset hash, protocol version and git commit. Do not export raw source rows into reports.
3. Apply corrected gate code; emit stage-by-stage eligibility counts and reason codes. **Do not infer that fixing the previous bug automatically grants eligibility.**
4. Fit candidate Ridge/ElasticNet only for eligible cases according to the frozen protocol. Compare each to its frozen parent and same-cutoff EWMA(0.94) using identical target values, horizon, folds and forecast origins. Preserve any other frozen baselines.
5. Hyperparameters and preprocessing are fit exclusively on inner chronological training partitions. Outer folds are not for candidate selection or iterative adaptation; use predeclared gates to decide continuation.
6. Compute QLIKE `y / vhat + log(vhat)` for consistently defined, finite positive predicted variance; record forecast clipping/floor policy and stress-test outliers. Show paired loss deltas `candidate - reference` (negative favors candidate), effective sample sizes and overlap-aware confidence intervals.
7. Apply the frozen multiplicity correction to all actually attempted comparable tests, explaining which trials are non-estimable and why; never drop losing trials from the ledger.
8. **G2 and G3 remain disabled by default for this repair-focused phase.** If G1 passes all predeclared continuation criteria, stop at `ELIGIBLE_FOR_NEW_FROZEN_EVOLUTION_PROTOCOL` and propose a separately approved Phase 19.6. Do not automatically create or test a new feature family.
9. This is a **post-fix adaptive development replay**, not independent confirmation, even if the scores look favorable.

**Gate P3:** Either a correct reproducible replay with interpretable gate outcomes, or a specific and reproducible reason no empirical replay was appropriate.

## Phase 4 — Independent Checks and Reproducibility

- Run focused gate, gap-alignment, fold-purge, QLIKE, and information-cutoff tests, including adversarial future-row injection that cannot alter earlier forecasts.
- Before full-suite execution, inspect potentially destructive network/DB/subprocess test paths. Run the full repository tests safely; if anything cannot be isolated, execute the safe subset and explicitly list what was omitted and why. Never claim a full-suite pass without running it.
- Compile changed Python modules; run CLI help/smoke checks; run `git diff --check`.
- Execute two identical fixed-seed runs when feasible. Compare canonical protocol fingerprint, sample digest, eligibility ledger, target/origin keys, fold definitions, metrics and figure hashes. Explain permitted differences like run folder timestamps.
- Write `reports/figures/YYYY-MM-DD_HH-mm-ss_xauusd_phase19_5_gate_replay/` with machine-readable protocol, summary, gate audit, gap reasons, aggregate evaluation tables, model cards if fitted, plots where meaningful, and SHA-256/size manifest. Verify each manifest entry and avoid exposing secrets/DSNs.
- Never include empirical raw warehouse rows in report files.

## Acceptance Criteria

- [ ] Phase 19.2 frozen protocol and Phase 19.3/19.4 history reconciled without rewriting historical outputs.
- [ ] Undefined/constant-correlation semantics are explicit and regression-tested.
- [ ] All six gap-feature non-estimability cases are assigned a supported reason.
- [ ] Forecast origin, target construction and horizon-fold alignment pass independent checks.
- [ ] Only originally eligible and correctly gated G1 hypotheses receive candidate fits; no opportunistic new search.
- [ ] QLIKE and paired loss are independently verified for any fitted models.
- [ ] Multiplicity accounting covers all attempted comparisons.
- [ ] Full safe test coverage and any omissions are reported truthfully.
- [ ] Runs are reproducible, artifacts manifest-verified, figures checked where generated.
- [ ] Chief updates `EDA_MISSION.md` with code changes, evidence, negative results, and final decision.

## Final Decision — Return Exactly One

- `FIX_VALIDATED_G1_REPLAY_NEGATIVE` — corrected logic verified; replay does not clear improvement/continuation gates.
- `ELIGIBLE_FOR_NEW_FROZEN_EVOLUTION_PROTOCOL` — G1 is newly eligible and passes **all** frozen criteria; this is development evidence only, not feature promotion or independent validation.
- `STOP_NOT_COMPARABLE` — corrected rules show candidates lack valid comparable information, with no justified way to evaluate them.
- `BLOCKED_PROTOCOL_AMBIGUITY` — key frozen definitions or equivalence cannot be recovered.
- `FIX_EVALUATION_PIPELINE` — unresolved technical or leakage defect makes empirical metrics unsafe.

Report the exact **number of candidates, feature/horizon/fold evaluations, fits and model comparisons** separately to avoid inflating independent experiment counts. If no model fit occurs, state this prominently.

## Final Response Format for Codex

1. One-line decision and academic evidence classification.
2. What was wrong and what changed (old/new semantics).
3. G1 gate funnel and gap-feature reasons by horizon/fold.
4. Matched model results and uncertainty, **only if run**.
5. Tests executed, skipped and reasons; reproducibility and manifest checks.
6. Artifact directory, source files changed and single checkpoint path.
7. Explicit next action, with no claim of verified PIT or trading edge.

**Start now:** inspect the repository and `EDA_MISSION.md`, delegate separate ownership to agents, recover the frozen protocol, implement minimal repairs, run justified validation and replay, and conclude with one auditable decision. Do not stop after writing a plan.
