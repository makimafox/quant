# Codex Master Goal — Phase 29.2: Independent Evidence Certification & Ledger Preservation Forensics

## Mission and authority

Use `$chief-of-staff` as orchestrator and skeptical integration owner. **Execute Phase 29.2 as an independent, reproducible audit**, not model research. Maintain `EDA_MISSION.md` as the *single shared Markdown checkpoint*, with the Chief as the only writer. Other agents communicate through scoped outputs or direct handoffs; do not create competing shared-memory Markdown files. Split into two **independent** tracks, A (Phase 28.2 score and uncertainty) and B (Phase 21 ledger preservation). Their results and decisions MUST remain separate. A cannot be made to fail merely because B remains unresolved, or vice versa.

Research context and fixed historical decisions:
- Phase 28.2: `BOUNDED_OFFLINE_NEGATIVE_RESULT`, 3,727 matched ^GSPC rows, h=1:1,246 / h=5:1,244 / h=20:1,237. Reported Ridge−EWMA pooled QLIKE: +4.591 / +0.611 / +0.301; reported adjusted upper bounds +5.554 / +0.857 / +0.533. These are claims to independently verify, not assumed truths.
- Phase 29: `INTEGRITY_OR_REPRODUCIBILITY_FAILURE` after `ValueError: row score mismatch (ridge)` at 1e-12; first offending key, error and traceback not preserved. Its 11 post-stop outputs are quarantined, never empirical evidence.
- Phase 29.1: producer-side replay reported 7,454/7,454 scores match, max absolute error 0, but independent reviewer did not recompute rows: `REPLAY_MATCH_PRIOR_FAILURE_UNEXPLAINED` / `AUDIT_TRAIL_UNCERTIFIED`.
- Evidence collection identified Phase 21 ledger anchor SHA-256 `657f679a5f9380b6643669a954674d9cc6937deb0a1e22585953b124cd509d72` versus observed current file SHA-256 `e5e3d9185bb3932742b02b13ad69b9d85448a0adac28c60f358bb093bf2478ef` (98,304 B). Treat both as time-scoped observations requiring remeasurement, not proof of tampering. Saved chain head reportedly `289edc7321db52a1bea2c53cfc97596ab27bc807f21d07ee82e70218547cfa63`.
- Phase 21 has three pending XAUUSD forecasts (six ledger records). Phase 24 v2 ledger does not exist. Prospective source clocks and historical PIT remain unverified.

## Absolute boundaries

1. NO PostgreSQL query, provider fetch, new targets, training, tuning, model fitting, feature selection, bootstrap-based *research discovery*, or Airflow operations.
2. NO edits to Phase 28.1, 28.2, 29, 29.1, 21 or 24 historical artifacts, protocols, hashes, ledger files, or quarantined records. No changes to historical research decisions. Output only new files in one timestamped Phase 29.2 run folder and a report under `EDA/Final_Report/`; Chief may append `EDA_MISSION.md`.
3. The independent reviewer MUST NOT import/call producer `model_execution.py` scoring or its bootstrap helpers, nor copy-paste their implementation as the new implementation. Read their documented contract to understand it; author a distinct implementation and tests. Record independent source hash and dependency versions.
4. Do not relax the frozen `1e-12` absolute row-loss threshold. Diagnose any mismatch without tuning, correcting original scores, rounding away the difference or silently changing the contract.
5. Phase 21 track starts with **byte-level and metadata-only** preservation audit. DO NOT open the original ledger with SQLite, run integrity pragma on it, checkpoint WAL, vacuum, or modify it. If logical verification is needed, use an **immutable forensic copy of all relevant SQLite/WAL/SHM files** only if a safe snapshot can be established, then open the copy strictly read-only/immutable; otherwise report `LEDGER_INTEGRITY_UNRESOLVED`. Never claim file-byte sameness based solely on chain-head matching.
6. All numerical conclusions need calculation evidence; no preallocated nonempty placeholder outputs masquerading as results. If a stop gate fires, emit minimal machine-readable stop record, no fabricated metrics or figures.
7. Preexisting dirty worktree stays untouched. Do not commit or clean it. No test may modify preserved source files or ledgers.

## Gate 0 — Evidence lock and preflight

- Locate actual files from previous run manifests; do not guess paths or rely on copied summaries. Record path, size, SHA-256, mtime/ctime if available, symlink target, filesystem identity, snapshot time, file-access mode, whether WAL/SHM exist, and current Git HEAD/diff summary.
- Verify original Phase 28.2 manifest 26/26; Phase 29.1 manifest 13/13; flag any failures rather than continuing with untrusted files. Independently hash `paired_forecasts.csv`, `fold_metrics.csv`, `model_results.json`, `frozen_protocol.json`, `model_execution.py`, review artifacts. Expected paired CSV SHA `f0f1cba361517939d06fc14b58297e95bc037a2d7861c1808bb03c23d543ac07`.
- Preserve input file hash list *before and after* the work. Use no tool that may alter original SQLite or artifacts. If bytes change unexpectedly, stop the affected track with forensic detail.
- Read exact full frozen protocol, fold contract, target and score contract, saved bootstrap configuration. If these contradict the evidence collection report, prefer actual preserved files and document conflict before proceeding.
- Capture stable toolchain and runtime information (`python`, numpy, pandas, platform, BLAS if accessible) and code hashes. Record how reproducible execution was launched.

## Track A — Independent Phase 28.2 numerical certification

### A1. Row identity and data validity

Use `paired_forecasts.csv` ONLY, without database access. Validate expected columns:
`horizon, outer_fold, origin_date, target_end_date, actual_rv, ridge_forecast, ewma_forecast, ridge_qlike, ewma_qlike, delta_ridge_minus_ewma`.
- Composite key `(horizon,outer_fold,origin_date,target_end_date)` is unique; assert strict counts 1,246/1,244/1,237 and total 3,727. Validate column types, finite target/forecasts/scores, target >=0, forecasts >0, date ordering, within-horizon origin monotonicity, duplicate/missing-key counts, per-fold counts, and no accidental CSV row shifts.
- Check saved target and forecast ranges vs evidence report; do not correct outliers. Count floor activations independently and compare with recorded fold metrics.
- Record whether external expected key coverage can be proven (likely **no**, without source snapshot). Explicitly distinguish internal CSV alignment from original-source completeness.

### A2. Independent QLIKE implementation

Frozen loss: `L(y,f) = ln(max(f,1e-12)) + y/max(f,1e-12)`, with positive finite forecasts and nonnegative finite y, binary64. No target-dependent constant added; do not substitute the alternative QLIKE definition. Compute independently (e.g., Python stdlib `math.log` and scalar float iteration), without calling any production scoring helper.
- For **all 7,454** model-row scores compare against saved columns with absolute tolerance 1e-12; also compare each saved `delta_ridge_minus_ewma` to newly calculated Ridge−EWMA.
- Save maximum absolute and relative discrepancy for each model, exact first offending composite key, stored/recomputed values, ULP difference when available, mismatch counts and histogram by horizon/fold. Save **zero** explicitly when exact match; report row digest for recomputed values.
- Test implementation using independent hand-calculated toy cases (y=0, y=f, near floor, tiny positive forecast, huge ratio), invalid values NaN, infinity, negatives, zeros, and CSV float roundtrip. Do not confuse `np.log` vs `math.log` tiny representation differences with a substantive cause; still enforce frozen tolerance.
- If any row exceeds tolerance, **stop dependent summary/uncertainty certification** and issue `INDEPENDENT_REPLAY_MISMATCH`; preserve exact evidence, not tail diagnostics.

### A3. Fold, pooled statistics and improvement gate

If A2 passes, independently recompute from row losses:
- Per horizon, per outer-fold: n, mean Ridge QLIKE, EWMA QLIKE, mean paired difference; pooled horizon means weighted by matched row count (not equal fold weights).
- Reconcile row-level and fold-level values against saved `fold_metrics.csv`, `model_results.json`, and published +4.591/+0.611/+0.301 **at their recorded rounding**, checking full precision in artifacts wherever available.
- Check the preregistered improvement rule and number of comparisons; DO NOT reinterpret the negative result based on observed outcomes or promote any model.
- Record discrepancies and their exact source. Difference between QLIKE conventions may cancel in paired differences, but never use this to accept mismatched absolute row scores.

### A4. Frozen uncertainty replay

Read the actual bootstrap protocol from preserved source + protocol, then independently implement its *semantics*, not its producer code. Evidence report suggests 10,000 circular moving-block replicates, seed 2701, independently within each outer fold, pooled by fold row counts, one-sided Bonferroni alpha 0.05/3 for three horizons (98.333333% upper percentile), but independently verify block lengths, RNG kind, iteration and percentile interpolation from actual frozen files. **Do not assume a given seed implies identical streams across independent RNG algorithms.**
- Implement using separately authored logic. Document RNG generator and sampling order. Where frozen contract fails to specify RNG identity, sample order, block widths, percentile method or an exact reproducibility requirement, explicitly mark **`UNCERTAINTY_PROTOCOL_UNDERSPECIFIED`**, do not claim exact certification based on matching a rounded upper bound alone.
- Report exact reproducibility (if possible), and otherwise distinguish distributional consistency from exact seeded replay; show horizon-level point estimates, one-sided adjusted upper bounds, bootstrap replicate counts, effective block scheme, relevant numerical uncertainty, differences from saved values, and what remains unverified.
- If independent uncertainty cannot be certified, row-score certification may still pass: `SCORE_CERTIFIED_UNCERTAINTY_PENDING`.

### A5. Independent reviewer evidence

A separate skeptical reviewer/subagent inspects **raw CSV, independent audit source, stdout, numerical outputs and manifest**, not just narrative assertions. Reviewer must either execute independent code or inspect complete execution evidence containing exact inputs/outputs and recomputation checks. Save reviewer verdict, exceptions, reviewer identity/role, code and data hashes, exact tested commands, runtime. If reviewer does not actually verify rows, label `AUDIT_TRAIL_UNCERTIFIED`; no decorative "independent review passed" language.

## Track B — Phase 21 ledger preservation forensics (independent decision)

### B1. Non-invasive metadata and byte audit

- Identify authoritative Phase 21 ledger path from historical manifest, saved anchor, chain-head record, any copies/backups, and chronological ledger-check reports. Extract historical hash timeline and tool actions that may have changed the file. Record **current SHA-256 twice** in stable, non-mutating read conditions, size, file times, inode/device, symlink resolution, and filesystem context. Check for SQLite `-wal`, `-shm`, `-journal` sibling files, sizes/times/hashes without opening database. Beware that live writers could change files between measurements.
- Determine whether earlier checks hashed the same exact path and state; differentiate logical chain head, SQLite database bytes and sidecars. Investigate archival copies, file copies, SQLite journaling/checkpoint, authorized append/write history, and paths in the code without running any operations against the original ledger.
- No "tampering" claim without supporting evidence; equally no "unchanged" claim based on unverifiable assumptions.

### B2. Conditional logical inspection on copy only

Only if a consistent forensic copy can be made **without modifying original** and with no competing writer or torn WAL state: copy full database + relevant SQLite sidecars into the new run folder; record pre/post hashes of originals and copy, and safety basis. If a safe copy cannot be established, stop Track B at metadata audit and state why.
- Open **only the copied database** in strict read-only mode; use immutable mode only when the copy is a complete standalone consistent snapshot and no uncheckpointed WAL needs to be consumed. Otherwise use suitable read-only access to the copy, avoiding writes/checkpoints. Verify SQLite integrity, schema, event count, original 3 forecast IDs and payloads, 6 claimed records, chain links and head against saved independent anchor, earliest/latest event timestamps, and changed rows/events if baseline comparable snapshots exist.
- Compare original anchors to logical audit results. If same logical chain but differing file hash, report precisely `LEDGER_BYTES_CHANGED_LOGICAL_INTEGRITY_VERIFIED`, with causes **possible vs proven** separated. If any logical difference/chain failure, report `LEDGER_INTEGRITY_UNRESOLVED`, evidence, and no destructive repair.
- The copy is audit-only; never feed it back to production or replace the original.

### B3. Reviewer checks

Independent reviewer verifies hash observations, ledger copy provenance, logical chain verification (if performed), and any claimed reason for byte changes. Record uncertain custody. Track B's status must not overwrite Track A's result.

## Historical Phase 29 failed-gate issue

- Optional narrow log forensics: search existing logs and artifacts for contemporaneous failing row, traceback or process details. Bounded read-only search only; no re-executing failed Phase 29 diagnostic, and no hypothesis mining. If unavailable: `HISTORICAL_FAILURE_CAUSE_UNKNOWN`.
- Verify quarantine index of 11 outputs; do not interpret placeholder figures/tables as measurements. Note any consumers if found; no mutation to old artifacts.

## Strict outcome definitions

**Track A:**
- `QLIKE_EVIDENCE_CERTIFIED`: independent 7,454 row scores + paired differences, fold/pooled statistics, and frozen uncertainty method fully verified with traceable independent code and reviewer execution.
- `SCORE_CERTIFIED_UNCERTAINTY_PENDING`: row/paired/fold metrics independently verified but bootstrap certification incomplete or underspecified.
- `INDEPENDENT_REPLAY_MISMATCH`: at least one score/summary exceeds the frozen tolerance; preserve exact key/error.
- `AUDIT_TRAIL_UNCERTIFIED`: not independently executed/reviewed with durable proof.

**Track B:**
- `LEDGER_BYTES_UNCHANGED`: current exact ledger file bytes equal the original saved anchor after same-path verification (do not infer logical integrity unless independently checked).
- `LEDGER_BYTES_CHANGED_LOGICAL_INTEGRITY_VERIFIED`: current bytes differ but a consistent forensic copy independently proves preserved logical records/chain against authenticated anchors; causal mechanism may remain unknown.
- `LEDGER_INTEGRITY_UNRESOLVED`: byte mismatch without sufficient logical/custody verification, inconsistent copy, missing anchors, or chain error.

**Historical Phase 29:** `HISTORICAL_FAILURE_CAUSE_IDENTIFIED` only with contemporaneous evidence, otherwise `HISTORICAL_FAILURE_CAUSE_UNKNOWN`.

Do not invent a single combined "PASS" that suppresses unresolved findings. Do not retroactively rewrite `BOUNDED_OFFLINE_NEGATIVE_RESULT`, Phase 29 stop verdict, Phase 29.1 verdict or earlier manifests. Recommend an evidence-status annotation separately and only if justified.

## Required durable outputs

Directory: `reports/figures/YYYY-MM-DD_HH-mm-ss_phase29_2_independent_certification/`.

1. `preflight_evidence_inventory.json`: exact original paths, full hashes, sizes, times, expected vs observed, source-contract and runtime hashes.
2. `independent_qlike_audit.py` + test file: genuinely independent implementation and deterministic executable CLI.
3. `independent_row_replay.json`: complete numeric audit, counts, mismatches/keys, digests; optional CSV **only** for real computed rows, not placeholders.
4. `independent_fold_summary.csv` and `pooled_qlike_audit.json`: generated only if A2 passes.
5. `independent_bootstrap_audit.json` + independent replay source: generated only after qualifying A2/A3; include underspecification clearly.
6. `phase21_byte_timeline.json` and `phase21_ledger_preservation_audit.json`: audited metadata and logical findings, no original mutations.
7. `phase29_historical_failure_evidence.json`: available contemporaneous evidence or explicit unavailable fields.
8. `independent_review.json`: method, commands, numerical checks, source/inputs digests and explicit independent verdict by track.
9. `run_manifest.json`: exact SHA-256/size for EVERY generated artifact, no self-referential hash and no unvalidated placeholder outputs.
10. `EDA/Final_Report/Phase29_2_Independent_Evidence_Certification.md`: separate Track A/B decisions, precise figures, evidence pointers, uncertainty/limitations, whether Phase 28.2 evidence status can change and what remains unresolved.
11. `EDA_MISSION.md`: Chief-only append of final checkpoint and next authorized action.

## Acceptance & stop gates

- Gate 0: pristine original-artifact hashes and complete frozen protocol; otherwise stop affected track.
- Gate A1: validated keys/data; otherwise stop numerical certification.
- Gate A2: independent 7,454 row scores within <=1e-12; otherwise capture exact failure then stop numerical downstream.
- Gate A3: independent fold/pooled metrics; otherwise do not certify Phase 28.2 quantitative conclusion.
- Gate A4: independent uncertainty replay with documented limits; insufficient bootstrap specification means score-only certification, not false full pass.
- Gate B1: non-invasive hash timeline; if mismatch, never call original immutable merely because chain head is historically saved.
- Gate B2: inspect copied SQLite only when a consistent copy can be proven; otherwise unresolved, no access to original.
- Gate Final: independent skeptical review actually verifies the results and manifests; if reviewer skips recomputation, `AUDIT_TRAIL_UNCERTIFIED`.

Run focused tests and relevant repository regression checks without overstepping boundaries. Run `compileall`, `git diff --check`, validate manifest. Verify all protected file hashes again on completion. Do not allow artifacts from failed gates to be interpreted as empirical findings.

## Final user-facing answer required from Codex

Provide a substantive concise report in the conversation, **with exact values and paths**, addressing:
1. Did all 7,454 independent QLIKE scores match? Maximum error, count above threshold, first mismatch key if any?
2. Were paired differences and full-precision per-horizon point estimates independently reproduced?
3. Could the frozen 10k-bootstrap/Bonferroni bounds be independently reproduced exactly, approximately, or not at all? Why?
4. Can Phase 28.2's **score/uncertainty evidence status** be upgraded? To what precise status, without changing historical decision?
5. Is the original Phase 29 failure cause now proved or unknown?
6. What is the current ledger hash, historical anchor, timeline and sidecar status?
7. Was a safe SQLite forensic copy made? Did chain and original forecast contents verify? If not, why not?
8. Were all original files unchanged? Provide before/after hashes and any exceptions.
9. What remains unverified about market data, PIT, independent holdout and source completeness?
10. What is the **minimum**, evidence-justified next action for each track?

Execute the bounded audit now, stop cleanly on each failing gate, and never claim a stronger result than the preserved evidence warrants.
