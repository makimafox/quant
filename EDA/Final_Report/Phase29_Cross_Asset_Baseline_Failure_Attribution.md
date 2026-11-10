# Phase 29 — Cross-Asset Baseline Failure Attribution

## Executive result

**Terminal decision: `INTEGRITY_OR_REPRODUCIBILITY_FAILURE`.** Gate A passed with limitations. During the single permitted Gate B pass, recomputed Ridge row QLIKE did not reconcile with the frozen `ridge_qlike` values within the predeclared absolute tolerance of `1e-12`. The observed maximum error is known only to be greater than `1e-12`; the exact value was not persisted before fail-fast termination. Empirical rows were not revisited. Under the frozen stop rule, no tail, forecast-magnitude, fold, or bootstrap interpretation was performed. This establishes a score-reproducibility failure, not a market failure mechanism.

Phase 28.2 remains `BOUNDED_OFFLINE_NEGATIVE_RESULT`. Nothing in this diagnostic changes its forecasts, decision, or original claims.

## Gate outcomes

| Gate | Outcome | Evidence |
|---|---|---|
| A — artifact identity | `PASS_WITH_LIMITATIONS` | 26 Phase 28.2 manifest entries verified; protocol/code/input hashes match inventory. Historical PIT, session, availability, and source clocks remain unverified. |
| B — saved score reconciliation | `FAILED_TOLERANCE` | Ridge per-row QLIKE mismatch exceeds `1e-12`; exact maximum not estimable from retained exception evidence. See `score_reconciliation.json`. |
| C — diagnostics | `NOT_RUN_PER_FROZEN_STOP_RULE` | C1 tail attribution, C2 magnitude/calibration, C3 fold summaries and official bootstrap replay were not performed. |
| D — independent review | `FAIL` | Reviewer verified Phase 28 preservation but could not certify Phase 29 stop compliance: nonempty post-gate placeholder artifacts conflict on their face with `NOT_RUN` status and script flow. The reviewer did not inspect empirical values. Treat diagnostic outputs as unvalidated. |
| E — future research | `NO_PROMOTION; REPRODUCIBILITY ISSUE FIRST` | No specific Ridge failure mechanism or new evidence-backed predictive hypothesis established. |

## Existing context (not pooled)

Phase 28.2 frozen summary: 2,513 ^GSPC daily observations through 2026-11-05; OOF matched counts 1,246/1,244/1,237 at h=1/5/20; Ridge−EWMA mean QLIKE differences +4.591/+0.611/+0.301 with adjusted upper bounds +5.554/+0.857/+0.533. These summary values do not substitute for the failed Phase 29 reconciliation.

The manifest-backed Phase 15.3 XAUUSD reproduction contains 2,076 daily rows (2016-11-06 through 2024-11-19); EWMA(0.94) had the lowest pooled QLIKE among compared baselines at h=1/5/20. That is separate within-asset context, not evidence that the ^GSPC gap has the same cause. See the cross-asset matrix and source context for complete intervals and hashes.

## Estimability

| Quantity | Status |
|---|---|
| Phase 28.2 manifest/protocol/code integrity | Verified by hashes and manifests |
| Ridge row-score identity | Failed frozen tolerance (`>1e-12`) |
| Exact maximum row-score error | Not estimable; not retained and no reread allowed in this run |
| EWMA/delta/key row checks, aggregate decompositions, bootstrap bounds | Not run after first failure |
| C1 tails, C2 forecasts/targets, C3 fold effects, plots as empirical evidence | Not estimable under stop rule; files explicitly labeled stopped/not estimable |
| Feature-time/target reconstruction and source clock | Not estimable from retained artifacts; no source query performed |
| PIT/prospective/live readiness | Not verified |

## Preservation, verification, and next actions

No PostgreSQL query, provider request, model fit, forecast, target reconstruction, or Phase 21/24 ledger access occurred in Phase 29. The Phase 21 ledger hash was checked against its saved anchor without opening SQLite; Phase 24 remains absent. Historical Phase 28 results and protocols were not modified. Six focused synthetic tests passed (`python test_phase29_diagnostics.py`); `compileall` and `git diff --check` passed. A first unittest module invocation from repository root failed to import the standalone helper; the direct test-file invocation passed all six. Independent review failed certification because post-gate placeholder files were present alongside the stopped-gate record; the Phase 28 artifacts still verify unchanged. The Phase29 outputs are unvalidated, preserved for audit, and are not used as empirical findings.

Highest-impact next actions:

1. Independently audit the stopped run and verify historical artifact/ledger hashes remain unchanged.
2. Investigate why frozen Phase 28 scoring code does not reproduce its saved Ridge row scores; keep this as a provenance/integrity investigation and do not amend frozen results.
3. Resume predictive research only after the reproducibility issue is resolved under a separately scoped protocol and a genuinely untouched, access-logged sample with authenticated availability clocks exists.

## Reproducibility paths

Run bundle: `reports/figures/2026-11-09_11-54-44_phase29_baseline_failure_attribution/`. Primary records: `diagnostic_protocol.json`, `input_artifact_inventory.json`, `score_reconciliation.json`, `numerical_audit.json`, `cross_asset_evidence_matrix.json`, `future_hypothesis_registry.json`, and `independent_review.json`.
