# Codex Goal — Phase 19.4: Feature Redundancy & Conditional Information Audit

## Mission

Use `$chief-of-staff` to conduct a **long-horizon, diagnostic-first quantitative research phase** after Phase 19.3 stopped at Generation 1. Determine *why* all 54 candidate evaluations failed the train-only correlation gate, whether any rejected OHLC gap/range-asymmetry feature contains **incremental information conditional on its parent feature panel**, and whether a new, clearly distinct and predeclared research protocol is justified.

**Do not resume G2 or G3 of the frozen Phase 19.2/19.3 evolution protocol. Do not relax the original gate retroactively. Do not claim a candidate failed predictive performance when it was never scored in the outer evaluation.**

The project is academic research, not a trading system. Empirical X and Y must be derived solely from real observations read from the existing **PostgreSQL warehouse**; synthetic records may be used only in isolated software tests.

## Canonical starting evidence (verify from repository)

- Phase 19.3: 2,076 daily XAUUSD observations, 2016-11-06 through 2024-11-19; warehouse queried read-only.
- Frozen G1: 54 candidate evaluations; **0/54 passed the train-only correlation gate** and no candidate proceeded to outer evaluation; G2/G3 did not run.
- Ridge/ElasticNet, EWMA(0.94) and parent forecast artifacts exist; do not invent outer candidate QLIKE comparisons.
- Phase 19.3: 17 focused tests, 360 repository tests passed, 1 skipped; prior run was reproducible.
- Existing output: `reports/figures/2026-11-08_13-32-04_xauusd_phase19_3_real/`.
- Existing documents: `EDA_MISSION.md`, `EDA/Final_Report/Phase19_3_Real_Data_Feature_Evolution.md`, Phase 19.2 frozen protocol, Phase 15.3 canonical fair-cutoff results, `docs/`, `output/pdf/Complete_EDA_Compendium.pdf`.

Inspect the actual repository and correct any path/contract assumptions before implementation. Preserve existing history and all negative results.

## Execution policy

1. **Single empirical data source:** existing PostgreSQL warehouse. Reuse its connection/configuration/warehouse loaders. Do not fetch or substitute TradingView, files, external APIs or additional feeds for empirical X/Y. Do not write to source tables. Avoid exporting raw warehouse observations when aggregated diagnostics suffice.
2. **Owner authorization:** the owner has confirmed academic ML training/testing use of the warehouse. Record it accurately as **owner-provided**, not independently authenticated vendor evidence. Do not repeat `BLOCKED_SOURCE_RIGHTS` solely due to missing independent paperwork. Follow applicable data-use terms; if actual contrary restrictions are discovered, record and escalate rather than concealing them.
3. **PIT status:** historical source timing remains unverified. This does not block exploratory diagnostics; label every empirical result `UNVERIFIED_EXPLORATORY_REAL`, `NOT VALIDATED / NOT FOR TRADING`.
4. **Leakage rules:** identical information cutoffs, no future inputs, chronological evaluation, train-only transforms, purging of overlapping targets, embargo when protocol requires, no protected holdout access.
5. **Single shared Markdown:** `EDA_MISSION.md` is the *only* agent communication, handover and persistent memory Markdown; `$chief-of-staff` is its sole writer. Technical reports and reproducible machine-readable artifacts are permitted, but do not create additional agent scratch/memory Markdown files.
6. **Code ownership:** implement only where needed in `src/quant/eda/`, `src/quant/models/` and corresponding tests. Prefer reuse to duplication.
7. **Run folder:** `reports/figures/YYYY-MM-DD_HH-mm-ss_xauusd_phase19_4_redundancy_audit/`; ensure collision-safe naming, manifest hashes and reproducibility metadata.

## Orchestration: parallel subagents with bounded ownership

The Chief of Staff should inspect dependencies, assign disjoint files, launch independent tasks in parallel, integrate findings, and update `EDA_MISSION.md` at each irreversible decision.

- **Agent A — Protocol / Gate Forensics:** Recover exact frozen candidate IDs, parent groups, gate definitions, thresholds, fold membership, data windows, and the 54 rejection records. Reconstruct failures without changing any rules. Produce a machine-readable gate attribution table.
- **Agent B — EDA / Feature Geometry:** Within *training folds only*, compute pairwise Pearson/Spearman matrices (as appropriate to gate), clustering, condition numbers/VIF where defined, and sign/scale sensitivity. Determine duplicate representations and whether ties or deterministic transforms explain rejection. Annotate missingness and effective sample sizes.
- **Agent C — Conditional Information:** Design **diagnostic-only**, predeclared residualized/orthogonalized comparisons. Fit residualization against parents strictly inside each training fold, then apply frozen transformations to validation rows. Test whether rejected candidates add information beyond the parent panel, without treating this as promotion under the old frozen protocol. Separate conditional target association from genuine incremental forecast value.
- **Agent D — Statistical / Leakage Review:** Independently challenge alignment, target horizon, cutoff, overlapping labels, preprocessing, selection bias, multiple testing across 54 evaluations, and any new diagnostic families. Provide negative controls and adversarial tests. Reject tests that inadvertently examine protected holdout labels.
- **Agent E — Integration / Testing:** Build/reuse a deterministic CLI, compact reports, figures, checksummed manifest, focused tests and safe full-suite checks. Verify all emitted files.
- **Agent F — Knowledge Scout (fallback):** Review `docs/`, PDF, prior runs and repository data catalog for scientifically distinct hypotheses *only if* gate diagnostics reveal a specific information gap. Do not generate new candidates merely to exhaust a budget.

No agent writes to `EDA_MISSION.md` except the Chief. Agents return concise findings, evidence paths and decision recommendations to the Chief.

## Stages & hard gates

### Stage 0 — Preflight, freeze, and scope control

- Locate and checksum the original Phase 19.2 protocol and Phase 19.3 artifacts.
- Reconstruct exactly what was tested: candidate definitions, horizons, folds, feature panels, eligibility checks, gate order, statistic/threshold and parent feature sets.
- Establish a **new separate Phase 19.4 diagnostic protocol** with a limited test budget before examining conditional-model scores.
- If any frozen state cannot be recovered, mark `PROTOCOL_RECONSTRUCTION_INCOMPLETE`, document the mismatch and avoid claiming an exact replay.

### Stage 1 — Explain the 0/54 gate outcome

For each evaluation, report:

- Candidate ID, family, horizon, fold and exact row count.
- Correlation gate statistic, threshold, comparator feature(s), missingness and direction.
- Whether failure reflects direct duplication, monotone transform, parent leakage/overlap, instability, insufficient observations, or an unresolved issue.
- Aggregate breakdown by candidate, horizon and fold; identify whether '54' is trials, unique candidates or trial-fold combinations, using the actual ledger rather than assuming equivalence.

**Deliverable:** a reproducible gate-failure matrix and a small set of diagnostic plots. Do not relabel previous rejections.

### Stage 2 — Feature redundancy and stability diagnostics

- Evaluate feature clusters and rank-equivalence; label statistics with the precise training subset used.
- Recompute correlation under controlled transformations only for *explanation*, not for retrospective selection.
- Check rolling training-window stability and regime dependence where sample sizes permit; never estimate regimes using future data.
- Compare candidate feature information to parent features, and distinguish redundancy from irrelevance.

**Gate:** If candidates are merely deterministic/near-deterministic copies and no independent residual signal is plausible, stop after Stage 2 with `STOP_REDUNDANT_FEATURE_FAMILY`.

### Stage 3 — Conditional information study (only if justified)

Pre-register a small diagnostic comparison set (default **max 3 distinct candidate questions**). Reuse saved outer development boundaries but treat *all* scores as adaptive diagnostics due to previous inspection. Never use an untouched or sealed holdout.

For each comparison:

1. Compute candidate residuals from parent features on the training portion only, with train-only preprocessing and regularization as needed.
2. Test diagnostic association with training-fold targets and stability across eligible folds.
3. If justified, compare the **same parent model vs parent + residualized candidate** at matched forecast origins and information cutoffs, using strictly training-only inner tuning and purged chronological evaluation.
4. Use QLIKE for positive cumulative forward variance predictions at h=1/5/20, with matched targets and units. Do not report QLIKE for invalid nonpositive predictions without a predefined valid forecast policy.
5. Compute paired loss deltas, uncertainty with dependence-aware blocks, and multiplicity adjustment across hypotheses/models/horizons. Report means, medians and tail contributions.
6. Run shuffled-label and future-data perturbation controls; success of controls does not prove the absence of leakage.

**Never transform diagnostic evidence into a feature promotion under Phase 19.3.** A new feature-selection protocol requires new independent evidence and a prospective or otherwise untouched evaluation path.

### Stage 4 — Research reflection and conditional evolution proposal

Only if a genuinely distinct hypothesis emerges from Stage 1–3 or from justified project knowledge:

- Write an explicit, **unexecuted** Phase 19.5 proposal containing its scientific rationale, feature formula, lineage, causal timing assumption, predicted direction, candidate budget, success threshold and stop condition.
- Explain why the proposal is not simply a rename/reparameterization of a previously rejected candidate.
- Do not auto-run G2/G3 or unlock an open-ended search on the same development sample.

Otherwise close with a negative result.

### Stage 5 — Engineering verification and reporting

- Run focused unit, integration and adversarial tests; then the full repository suite after auditing local-data and subprocess side effects. If unsafe, run a documented safe subset and explicitly identify the unrun tests.
- Include independent calculations for gate statistics, fold chronology and model comparison when executed.
- Verify `py_compile`, `git diff --check`, whitespace scans, checksums, array shapes, graph inputs and saved run metadata.
- Re-run the fixed protocol with the same snapshot and seed and compare deterministic files/metrics (allow only declared timestamp-specific metadata differences).
- Inspect rendered figures for misleading axes, missing labels or ungrounded claims.
- Update `EDA_MISSION.md` with the exact outcome, what was and was not run, evidence paths, skipped tests, blockers, and restart condition.

## Research decision rules

Return **one** final decision:

- `STOP_REDUNDANT_FEATURE_FAMILY`: all worthwhile diagnostics show near-duplicate candidate information.
- `CONDITIONAL_INFORMATION_INCONCLUSIVE`: some residual signal exists but lacks stability, power or controlled forecast benefit.
- `PROPOSE_NEW_PROTOCOL_ONLY`: a distinct, evidence-motivated hypothesis merits a separately preregistered future experiment; no automatic promotion.
- `FIX_GATE_OR_ALIGNMENT_BUG`: a genuine implementation error was verified; repair and regression-test it, retaining the original frozen record and clearly separating corrected rerun results.
- `BLOCKED_TECHNICAL_INTEGRITY`: cannot safely interpret results due to unrecoverable protocol, unsafe test environment or broken warehouse contract.

Never force a positive result. If no new evidence exists, terminate and preserve Phase 15.3 and Phase 19.3 negative findings. Avoid reporting empirical training when only synthetic fixtures ran.

## Required outputs

- `protocol.json` — exact Phase 19.4 frozen diagnostic plan and source fingerprints.
- `gate_failure_matrix.csv` or `.parquet` — all 54 original evaluation identities and failure attributions; no raw XAUUSD rows.
- `feature_clusters.json` and diagnostics — redundancy measures with training sample provenance.
- `conditional_tests.json` — only if justified, including all attempted questions and multiplicity family.
- `paired_loss_summary.json` — only if predictive diagnostics were actually evaluated.
- `run_summary.json` — research decision and limitations.
- Diagnostic figures in `plots/` with explicit 'exploratory' labels.
- `manifest.json` — SHA-256, sizes, protocol/version/git identity and source-snapshot fingerprint.
- Updated existing `EDA/Final_Report/Phase19_3_Real_Data_Feature_Evolution.md` or a clearly named Phase 19.4 technical report as appropriate; **no new shared agent-memory Markdown**.
- Updated `EDA_MISSION.md` by the Chief only.

## Non-negotiable acceptance criteria

1. The original Phase 19.3 0/54 result is accurately explained, not overwritten or reinterpreted as 54 outer-model failures.
2. Every empirical computation uses real PostgreSQL-sourced observations, with read-only access and no synthetic X/Y mixing.
3. Any train-fitted transformation is isolated within its chronological fold; matched forecasts use common cutoffs.
4. No protected holdout is accessed, and no verified PIT / independent validation / trading claim is made.
5. Any conditional experiment uses a bounded, frozen, auditable multiplicity family and records null results.
6. The implementation is tested, reproducible, checksummed and summarized by one explicit research decision.
7. `EDA_MISSION.md` is the sole shared agent memory/checkpoint and preserves prior phases.

## Start instruction

**Start now.** First inspect `EDA_MISSION.md`, the Phase 19.2 frozen protocol, the Phase 19.3 run ledger, existing PostgreSQL loaders, `src/quant/eda/` and `src/quant/models/`. Then delegate parallel, non-overlapping subagent work under `$chief-of-staff`. Diagnose the current gate before proposing any new feature evolution. Complete the current bounded phase, record honest results, and stop when the evidence does not support another cycle.
