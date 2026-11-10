# CODEX MASTER GOAL — PHASE 29.1
## Forensic QLIKE Provenance, Row-Level Reconciliation & Deterministic Replay Audit

**Orchestrator:** `$chief-of-staff`  
**Project:** `quant`  
**Predecessors:** Phase 27 → Phase 28 → Phase 28.1 → Phase 28.2 → Phase 29  
**Scope:** Forensic integrity and reproducibility audit only. **No model development or predictive discovery.**

> **USER GOAL / EXECUTION AUTHORIZATION**
>
> Investigate why Phase 29's one permitted replay found a Ridge row-level QLIKE mismatch greater than the frozen `1e-12` absolute tolerance. Establish the exact first and worst mismatches, determine whether they are caused by calculation, data identity, serialization, environment/code drift, row/fold alignment, or audit-harness error, and produce independently verifiable evidence. Preserve all prior research decisions and artifacts. Do not reinterpret exploratory development results as independent validation.
>
> This request authorizes a strictly scoped **read-only forensic investigation** and new derivative *audit artifacts*. It does **not** authorize new PostgreSQL reads, target queries, model fitting/tuning, feature search, new forecasts, ledger writes, rewriting past artifacts, or an automatic rerun of Phase 29 statistical diagnostics. If evidence is missing or protected, report the precise blocker and a minimal separate authorization request. Never fabricate missing evidence.

---

## 0. Binding facts and nonnegotiable invariants

1. **Phase 28.2 historical decision:** `BOUNDED_OFFLINE_NEGATIVE_RESULT` for a once-executed bounded `^GSPC` variance study. Preserve this decision as the archived study decision, even if the evidence supporting its reproducibility becomes qualified or invalidated. Do not silently replace or promote it.
2. **Phase 29 terminal decision:** `INTEGRITY_OR_REPRODUCIBILITY_FAILURE`. Its single allowed reconciliation found at least one **Ridge row QLIKE** discrepancy `> 1e-12`; exact maximum error was *not captured*. No failure-attribution statistics were legitimately executed. Nonempty placeholder outputs existed and the independent reviewer refused audit-trail certification. Treat every Phase 29 stopped-gate placeholder as **UNVALIDATED**, not empirical evidence.
3. **Phase 28.2 source:** 2,513 historical `^GSPC` observations through `2026-11-05`, PostgreSQL repeatable-read/read-only snapshot during original run. Date-key SHA-256 prefix `db306fe4…eb43bf1`; ordered-close SHA-256 prefix `a8a294ea…8ffc534`. Resolve complete hashes only from actual frozen manifests/contracts; never infer omitted hex characters.
4. **Frozen target:** `RV[t,h] = sum_{j=1..h} (ln(C[t+j] / C[t+j-1]))^2`, horizons `h={1,5,20}` on native **observation** order, not calendar days; **variance**, not sqrt(volatility).
5. **Frozen feature IDs:** `squared_return`, `realized_variance_5`, `realized_variance_20`, `volatility_of_variance_20`. The six Phase 27 readiness matrix rows were two families × three horizons, not six features.
6. **Original matched out-of-fold counts:** `h=1:1246`, `h=5:1244`, `h=20:1237`. `63 Ridge fits` in original study; do not retrain or reconstruct trained coefficients by fitting.
7. **Original reported Ridge minus EWMA(0.94) mean QLIKE differences:** `+4.591, +0.611, +0.301` for `h=1,5,20`; adjusted *upper* bounds `+5.554,+0.857,+0.533`. These are **reported historical results**, not trusted recomputed truths; rounded summary numbers cannot satisfy row-level `1e-12` reconciliation. Keep them labeled accordingly.
8. **Phase 28.2 manifest:** 26 entries reportedly verified, canonical manifest SHA prefix `c18b3f1d…2ee99ca2`; verify full values from repository, do not hardcode partial values for comparison.
9. **Ledger preservation:** Phase 21 file SHA anchor begins `657f679a` and ends `d509d72`, chain head begins `289edc73` and ends `47cfa63`; 3 pending forecasts, 6 ledger records; Phase 24 ledger absent. Do not open/write SQLite merely to audit its forecast contents. A read-only file hash comparison against full recorded anchors is sufficient if specified in prior protocol.
10. **Source clocks and PIT remain unverified.** Nothing in this audit grants prospective, live, deployable or independent-holdout claims.
11. **Current Git worktree is broadly dirty** (historically 437 status entries). Do not checkout/reset/clean/stash, change branches, commit, or rewrite historical source. Preserve pre-existing changes; identify executed source bytes by content hash, not HEAD alone.
12. **Only chief-of-staff writes `EDA_MISSION.md`.** Subagents send structured findings to chief; do not create competing agent-memory Markdown files. Reports/artifacts are allowed research deliverables, not additional shared agent-memory stores.

## 1. Mandatory first step: forensic evidence inventory (Gate 0)

Read, without modification, the actual relevant paths in the repo:

- `EDA/Final_Report/Phase28_1_Protocol_Reconciliation.md`
- `EDA/Final_Report/Phase28_2_GSPC_Variance_Execution.md`
- `EDA/Final_Report/Phase29_Cross_Asset_Baseline_Failure_Attribution.md`
- `EDA_MISSION.md` (chief-only writes to append/update the checkpoint)
- Phase 28.1 protocol, fold contract, source fingerprint and Gate A review under `reports/figures/2026-11-09_09-55-25_phase28_1_protocol_reconciliation/`
- Phase 28.2 run artifacts, `run_manifest.json`, forecast/score outputs, evaluator and Gate F review under `reports/figures/2026-11-09_10-36-00_phase28_2_gspc_variance_execution/`
- Phase 29 run artifacts, stopped-gate output(s), audit trail, review and manifest under `reports/figures/2026-11-09_11-54-44_phase29_baseline_failure_attribution/`
- Relevant implementation in `src/quant/eda/`, `src/quant/models/`, and tests; discover exact file/function names rather than assuming them.

Create a **read-only inventory** containing for every source: concrete path, existence, byte size, SHA-256, JSON/CSV schema, producer invocation if recorded, upstream dependencies, generation timestamp provenance, trust level (original frozen / post-hoc / unvalidated / missing), and whether input rows are present or only aggregate scores exist. Make hash-verification separate from statistical verification. Preserve filesystem metadata but never assume `mtime` proves original creation time.

**Stop and report** if critical frozen inputs or row-level artifacts are absent: never backfill by querying PostgreSQL or rerunning the entire study without a separate explicit authorization. If rows cannot be reconstructed faithfully from existing frozen artifacts, identify the exact missing bytes/columns and what minimal future access would be required.

## 2. Orchestration and bounded execution

Use `$chief-of-staff` to parallelize **read-only** tasks if subagents are available. Chief owns gate decisions, protocol interpretation, new audit manifest, consolidated report, and the only edits to `EDA_MISSION.md`.

Suggested narrowly scoped agents:

- **A. Evidence & Provenance Agent:** freeze inventory, hash provenance, reconcile Phase 28.1/28.2/29 manifests, code snapshots, dependency/environment versions, CLI invocation evidence.
- **B. Math & Numerical Agent:** derive frozen QLIKE row formula and compare scoring implementations independently; inspect floors, type conversions and numerical order.
- **C. Alignment & Data Contracts Agent:** inspect exact row keys, horizons, origin cutoff, fold IDs, OOF membership, duplicates, ordering and target units, strictly on saved artifacts.
- **D. Audit Harness & Security Agent:** test how Phase 29 replay selected columns/rows, generated placeholders, handled failure exception and wrote unvalidated outputs; verify fail-closed behavior.
- **E. Skeptical Independent Reviewer:** implement or hand-execute a truly separate minimal recomputation from immutable inputs, not importing the same score routine, and challenge any proposed root cause.

If agents are unavailable, run the same independent lanes sequentially. Do not falsely claim independence if both reconcilers share the same code path/formula implementation or data frame transformations.

Run **at most two targeted verification passes**: (1) locate/quantify discrepancy and (2) discriminate the best-supported cause. No iterative threshold/parameter adjustment to achieve success. Favor minimal tests and bounded local inspection; full test suite only if code changes are necessary and justified.

## 3. Gate 1 — Reconstruct the exact score contract

Find exact frozen definitions from Phase 28.1/28.2 artifacts; do not retrofit a formula or interpretation. Verify:

1. Is QLIKE implemented as `log(predicted_variance) + realized_variance / predicted_variance` or `realized_variance / predicted_variance - log(realized_variance / predicted_variance) - 1` (or another documented form)? The two common formulas differ by a **target-only additive term** and are *not* equal at the per-row level. A constant-free QLIKE comparison may be valid across models on matched rows yet fail row-by-row if formulas are mixed. The frozen formula, not preference, governs replay.
2. Does output store absolute model QLIKE, Ridge-minus-EWMA paired difference, shifted QLIKE, normalized score, log-target term, or fold/pooled aggregate? Never compare unlike quantities.
3. Forecast variance scale: single-period variance vs h-step cumulative variance; sums vs averages; squared returns vs percent-squared vs log returns; daily vs horizon scale; unit consistency. Never silently rescale.
4. Forecast sanitization: strict positivity, epsilon/clipping/floor, overflow/underflow, NaN/Inf handling, `float32` vs `float64`, decimal parsing, string formatting and exact order of operations (e.g. `log(close_next/close_prev)` vs `log(close_next)-log(close_prev)`). Document implementation behavior vs frozen spec.
5. Is the reported loss persisted pre-rounding or after a `round`, `to_csv(float_format=...)`, JSON serialization, pandas/numpy conversion? Check for `-0.0`, locale, scientific notation, nulls and dtype promotion.
6. Are interval/bootstrap metrics versus per-observation QLIKE mistakenly compared? Do not compute new inference to investigate.
7. Is the frozen tolerance **absolute 1e-12**, and if any relative tolerance exists, where is it prescribed? Do not change it for this audit. Record separate absolute and relative errors for diagnostic description, without using a relaxed gate to pass.

Produce a **formula provenance table** mapping each calculation/column to source file/function, content hash and exact expression, with labels `FROZEN_DOCUMENT`, `PHASE28_2_EXECUTED_CODE`, `PHASE29_REPLAYER_CODE`, `INDEPENDENT_REPLAY`.

## 4. Gate 2 — Strict key-based row reconciliation

From *original, saved* row artifacts, derive a stable canonical key for each actual forecast row. Use exactly the real fields available: instrument, protocol/source/target identity, horizon, forecast origin date/index, fold ID, candidate model ID, and any OOF sequence key. Do **not** use DataFrame row position as a surrogate for identity.

Required checks, by horizon, model and fold:

- Row count and uniqueness; one-to-one join with no missing, duplicate, fanout or many-to-many matches.
- Exact original OOF counts `1246/1244/1237`, and original fold date ranges and embargo/purges.
- Ordering of native observations, off-by-one errors in `t`, `t-1`, `t+h`, overlapping label handling, horizon labels versus actual observation counts.
- Whether loss was recomputed from **the same stored forecast and target values** as the saved output; expose if only rounded values survive and precision loss prevents `1e-12` exact replay.
- Whether Ridge/EWMA rows are actually matched on origin+horizon+fold and the same realized target, rather than joined on date only.
- Any implicit filtering (zeros/nonfinite, floor hits, missingness), unstable sort, categorical ordering, CSV index or timezone/date string coercion.
- Verify raw source fingerprint **against saved frozen digest metadata only**; no new PostgreSQL query, no target reconstruction from the live warehouse.

Create an audit-only *minimal mismatch table* with keys, saved score, independently recomputed score, **signed difference**, absolute/relative difference, stored prediction/target if permitted, and provenance pointers. If target values are protected or too sensitive to duplicate into outputs, write only keyed hash/reference and numerical loss differences; avoid unnecessary replication of raw rows.

**Mandatory mismatch metrics:** compared count, exact mismatch count `abs_err > 1e-12`, maximum absolute error **and full-precision value**, maximum relative error (define denominator), first mismatch under canonical sort, worst mismatch row key, per-horizon/fold summary, missing/extra row counts, and fraction of disagreements attributable to serialization roundoff versus exact formula differences if demonstrable. Handle floating-point tie cases deterministically.

If no discrepancies can be reproduced, do not declare the Phase 29 finding false automatically: investigate whether the replay input/code/env changed or the earlier mismatch log omitted essential identifying data. Classify as *not reproduced under current evidence* rather than certified reproducible.

## 5. Gate 3 — Code, runtime, and artifact provenance

Audit end-to-end provenance as a directed dependency chain:

`Phase28.1 frozen protocol` → `Phase28.2 actual source bytes + params + dependency versions` → `source snapshot/digests` → `per-fold forecasts & realized variance rows` → `saved row QLIKE` → `aggregated Ridge−EWMA metrics` → `Phase29 replayer source bytes` → `Phase29 mismatch detection + stopped-gate artifacts`.

For each link, classify `PROVEN`, `CORROBORATED`, `ASSUMED`, `MISSING`, or `CONTRADICTED` with concrete evidence refs. Examine:

- Git HEAD vs dirty tracked/untracked modifications and their pre-existing status (do not modify them).
- Whether phase-specific source snapshots, wheel hashes, lockfile hashes, Python/numpy/pandas/scipy versions, hash-seed settings, BLAS implementations, platform differences, use of threading or nondeterministic routines were recorded. If not, say **unknown**.
- Difference in `numpy.log`, `math.log`, `np.log1p`, pandas `Series`, float formatting, vectorization, dtype and object/string coercions.
- Whether Phase 28.2 and Phase 29 used identical target definitions, precision floors, aggregation weights and join keys; distinguish formula mismatch from row alignment and precision mismatch.
- Whether a Phase 29 replayer accidentally recomputed *new* or modified predicted variances rather than using saved predictions, or compared a saved row from one model/horizon with another.
- Protocol/manifest timestamp semantics; whether historical outputs were generated before code changes, and whether the change history is recoverable.
- Whether a hash check only proves bytes remained unchanged since manifest creation, not that the creator was correct or authorized.

No dependency installation, network fetch, source-control reset or checkout permitted. Use only local tools and known versions. If binary environment cannot be restored, classify reproducibility appropriately rather than manufacturing an exact environment.

## 6. Gate 4 — Investigate Phase 29 audit-trail breach

Independently inspect why nonempty placeholder CSV/JSON/plots/summary files existed even though the replay stop gate fired. Identify all such paths and distinguish:

- **Predated artifacts / scaffold files** vs files newly written after the gate failed.
- Empty schema-only placeholders vs populated pseudo-data vs partially computed but invalid outputs.
- `status=STOPPED_UNVALIDATED` / `failure_reason` markers vs missing/ambiguous markers.
- Runner flow: artifact creation before gate check, error-handling/finally behavior, exception swallowing, stale files from prior runs, manifest generation after failed gate, and reviewer inputs.

Never reuse, read as empirical evidence, rename to appear valid, or delete historical files. Append a **quarantine index** (new audit directory only) recording path, hash, reason, blocked downstream uses and validation status. A genuine stop must yield no inference-bearing artifacts with a misleading `PASS` or empirical summary status. Implement fail-closed fixes **only in newly added audit tooling or minimal explicitly justified code**, preserving historical artifacts and exact frozen scoring behavior; if modifying production code would affect the original experiment, stop and propose a separate patch instead.

## 7. Gate 5 — Bounded independent reproduction

Build a small, well-tested audit-only replayer that takes **already saved** forecast+target rows and frozen specification, reads inputs without mutation and produces a new, timestamped audit bundle. It must:

- Not import the same scoring function under audit. Independently implement the frozen expression, documented dtype, floor and aggregation.
- Validate input hashes and canonical keys *before* computing; fail closed for missing data, duplicate rows, unexpected hashes, row count mismatch, invalid targets/predictions, incompatible units, lack of key metadata.
- Log exact input path/hash, process/tool versions, calculation description, computation precision, observed tolerance and software source hash.
- Preserve full diagnostic error (including exact max) rather than dropping it in exception messages.
- Keep comparison targets distinct: **row QLIKE**, paired differences, and aggregate QLIKE; certification of one does not establish certification of the others.
- Never call PostgreSQL, fetch providers, read Phase 21 SQLite ledger, fit Ridge, generate fresh forecasting decisions, or alter older scoring outputs.
- Use deterministic ordering, stable serializing and reproducible manifest generation; include SHA-256/byte counts for all produced files.
- Run fresh synthetic adversarial unit tests: same formula vs alternate QLIKE forms; rounding/truncation; float32 vs float64; NaN/Inf/zero/negative forecasts; floor activation; horizon-unit mismatch; row shuffle; duplicate key; missing row; mismatched fold/origin; swapped model; wrong target; date/tz shift; corrupt hash; file truncation; crash after partial outputs. Include a valid golden case.

Where frozen source lacks enough information to reproduce, perform a metadata-only forensic report; do not invent close values, forecasts, targets, model coefficients, or independent rows.

### Reconciliation interpretation rules

- If **exact match** at `1e-12`, demonstrate it on all available keyed rows, explain why Phase 29 differed using concrete provenance; otherwise classify as `REPLAY_MATCH_BUT_PRIOR_MISMATCH_UNEXPLAINED`.
- If **difference explained** by formula, rounding, dtype, joins, floors, code version or artifact corruption, show a falsifiable test reproducing the observed discrepancy pattern and specify which component violated the frozen contract. Do not call it resolved on conjecture alone.
- If source scores are invalid or not reproducible, do **not** quietly replace Phase 28.2 reported QLIKE or announce a revised model winner. Distinguish `HISTORICAL_NEGATIVE_RESULT_RECORDED` from `STATISTICAL_EVIDENCE_UNDER_INTEGRITY_REVIEW`.
- Never replace preregistered `1e-12` pass threshold after observing error. If tolerance was unrealistic for serialized precision, document a *future* protocol amendment proposal only, not retroactive certification.

## 8. Gate 6 — Independent skeptical review

Reviewer must not be the author of the audit code or its initial diagnosis, where separate roles are available. Reviewer must independently verify:

1. Source byte hashes and evidence inventory (including absence claims).
2. Formula choice and actual frozen contract.
3. Key uniqueness/coverage and full measured mismatch magnitude, including first/worst rows.
4. Whether identified root cause is supported by a controlled, minimal counterexample and excludes key alternatives.
5. Whether Phase 29 invalid placeholder outputs are quarantined and are not interpreted as empirical findings.
6. All output statuses reflect the true stop gate; no fake empty/recovery success or discarded logs.
7. Original Phase 28.2 and Phase 29 decisions are preserved as historical records; any necessary **new qualification** is explicit and dated.
8. No forbidden PostgreSQL/ledger/network/model operations and no source file mutations occurred.

Reviewer outputs one of `CERTIFIED_RECONCILIATION`, `CERTIFIED_ROOT_CAUSE_WITH_LIMITATIONS`, `REPRODUCIBILITY_UNRESOLVED`, or `AUDIT_TRAIL_UNCERTIFIED`, with an issue-by-issue evidence table. Reviewer cannot claim independent certification if it relies on the exact same executed calculation/library path for the decisive check.

## 9. Decision taxonomy — pick exactly one terminal decision

- **`RECONCILED_EXACT_ROOT_CAUSE_PROVEN`** — original row scores and independent replay reconcile under frozen contract, and Phase 29 discrepancy has a specific demonstrated root cause. Reviewer certifies full audit trail.
- **`MISMATCH_PROVEN_CAUSE_IDENTIFIED`** — mismatch is reproducible and root cause (e.g. original scorer or replayer violation) is proven, but original saved scores still do not reconcile. Historical study remains flagged pending separate authorized correction protocol.
- **`REPLAY_MATCH_PRIOR_FAILURE_UNEXPLAINED`** — current replay matches but Phase 29 mismatch cannot be explained with preserved evidence; not equivalent to unqualified PASS.
- **`PROVENANCE_INCOMPLETE_BLOCKED`** — critical source rows, exact code, hashes or metadata are missing; report explicit blockers and minimum further authorization.
- **`INTEGRITY_OR_REPRODUCIBILITY_FAILURE_UNRESOLVED`** — mismatch persists or audit trail fails independent review without proven cause.

Use a separate, orthogonal validity status for Phase 28.2 evidence: `VERIFIED_UNDER_FROZEN_PROTOCOL`, `QUALIFIED_BUT_DIRECTION_UNCHANGED`, `UNDER_INTEGRITY_REVIEW`, `NOT_REPRODUCIBLE`, or `NOT_ASSESSED`. Do not change the archived Phase 28.2 terminal decision, and do not assert directional robustness unless actually verified at the prescribed level.

**Default on ambiguity: fail closed and preserve evidence.** A null/missing exact max must be shown as missing; a numeric max can only come from actual preserved rows and a deterministic comparison.

## 10. Deliverables (new files only, no historical overwrite)

Place audit outputs in:

`reports/figures/YYYY-MM-DD_HH-mm-ss_phase29_1_qlike_provenance_audit/`

Required, with explicitly labeled `NOT_COMPUTED` or `BLOCKED` entries if data unavailable:

1. `evidence_inventory.json` — path, hash, size, provenance and trust level.
2. `formula_provenance.json` — frozen vs implementation vs replayer expressions, precision, floor and serialized representations.
3. `alignment_audit.json` — keys, counts, duplicate/missing/fanout checks, fold+horizon coverage.
4. `row_reconciliation_summary.json` — exact threshold, per horizon/fold/model mismatch counts, **full exact max**, first/worst key, error definitions; omit sensitive raw rows.
5. `mismatch_examples.csv` — minimal safe row-level examples only if genuine rows exist; otherwise write an explicit `BLOCKED` metadata summary rather than fake example rows.
6. `code_environment_provenance.json` — source content hashes, runtime and dependency details, evidence confidence.
7. `phase29_quarantine_index.json` — all unvalidated placeholders and blocked downstream uses.
8. `root_cause_hypotheses.json` — candidate explanations, evidence for/against, falsification attempts, final status; **hypotheses are not findings**.
9. `independent_review.json` — review findings, reviewer independence limitations and verdict.
10. `run_manifest.json` — SHA-256, byte size, schema, verification of all genuine artifacts, deterministic inventory and completeness status.
11. `audit_commands.md` — exact executable read-only reproducibility procedure, inputs required and permitted operation scope. This is a procedural artifact, **not** a second agent memory file.
12. `EDA/Final_Report/Phase29_1_QLIKE_Provenance_Audit.md` — executive decision, exact measured discrepancies, root-cause classification, unresolved gaps, gate-by-gate pass/block/fail, preservation proof and next minimal action.
13. Chief-only checkpoint update in existing `EDA_MISSION.md` with concise latest decision and evidence pointers.

**Important:** Do not emit nonempty fake placeholders for a stopped gate. Prefer a small, explicit `{ "status": "BLOCKED", "reason": "...", "empirical_results": null }` file for required schema artifacts or list absent files and why in the manifest. The manifest must not describe such stubs as empirical analyses.

## 11. Final verification checklist

- [ ] No PostgreSQL or provider/network queries; no target construction from live data.
- [ ] No model fitting, tuning, feature search, new forecasting, QLIKE bootstrap or diagnostic post-hoc predictive research.
- [ ] No Phase 21/24 SQLite open/write, and baseline hash anchors unchanged if checked.
- [ ] Original Phase 28.1, 28.2 and 29 report/manifests/results unchanged byte-for-byte.
- [ ] Frozen formula and cutoff tested against true source artifacts, not asserted from memory.
- [ ] Exact mismatch maximum captured **if and only if** sufficient saved row data exist.
- [ ] No silent tolerance relaxations, score rewriting, date/fold/key shifts or interpolation.
- [ ] First/worst keyed mismatch reported and unit/precision distinctions explicit.
- [ ] Phase 29 invalid placeholder files individually quarantined by path/hash without deleting them.
- [ ] Synthetic adversarial tests pass, plus relevant focused regression tests.
- [ ] Compilation, CLI help (where affected), `git diff --check`, and new manifest integrity tests pass.
- [ ] Initial `git status --porcelain` captured; unrelated dirty worktree preserved; no implicit git commit/reset.
- [ ] Independent reviewer reports certification or explicit refusal with reasons.
- [ ] Chief updates `EDA_MISSION.md` as sole writer.
- [ ] Final result never claims an independent validation sample or recovered prospective source clocks.

## 12. Final response contract

Return a concise but evidence-indexed summary with:

- Exact terminal **Phase 29.1 decision** and independent reviewer verdict.
- Whether the `1e-12` Ridge row mismatch was reproduced; **exact max error and keyed first/worst rows** if available.
- Frozen formula vs actual scorer vs Phase 29 replayer: match/mismatch/unknown.
- Root cause: proven, strongly suggested but unproven, or unknown—with counterexample evidence.
- Status of Phase 28.2 historical decision **separate from** its current statistical reproducibility qualification.
- Phase 29 placeholder-quarantine status.
- Operations performed/not performed, focused test counts, manifest verification and ledger preservation.
- Concrete report and run-directory paths, plus next **smallest authorized** action.

**STOP CONDITION:** After one original reconciliation pass, one targeted discrimination pass, and independent review, stop. Do not turn this into unrestricted model or data exploration. A rigorous unresolved failure is an acceptable scientific outcome.
