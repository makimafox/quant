# Phase 37 — Data and Holdout Readiness

**Decision: `DATA_HOLDOUT_NOT_READY`.** No candidate source and genuinely untouched evaluation sample are evidenced with the rights, source identity, point-in-time clocks, revision history, and custody controls required to design a confirmatory protocol. This finding does not authorize data access or empirical execution and does not change Phase 34's `NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED` decision.

## Gate decision

| Gate | Verdict | Finding |
|---|---|---|
| A — Candidate source and rights | FAIL | Reviewed source metadata names candidate families but does not authenticate source/feed identity or document durable research-use rights. |
| B — Event time and availability | FAIL | Bar completion, first availability, publication/release, and revision/vintage history cannot be reconstructed from authenticated evidence. Dates and application timestamps are insufficient. |
| C — Untouched evaluation sample | FAIL | No exact new sample boundary, exposure/access history, custodian, sealed status, or auditable opening control is evidenced. Previously examined periods are development data. |
| D — Evaluation contract feasibility | UNVERIFIED | Without a candidate sample and authenticated clocks, the information cutoff, maturity rule, horizon sufficiency, split, and purge contract cannot be reconciled. No target or model was selected. |
| E — Independent review | UNVERIFIED | A separate reviewer did not participate. The preparer's consistency check is not independent review. |

The Phase 17 metadata-only readiness inventory provides the source-family history and records that no untouched confirmatory sample was established. Phase 36 and 36.1 document synthetic-only software readiness and do not supply source rights or real-data custody evidence. These documents were used as documentation; no observations were assessed.

## Scope and preservation

No PostgreSQL connection/query, provider retrieval, market observation, protected label, fit, target construction, score, model comparison, forecast commitment, or authorization change was performed. The flags remain `EMPIRICAL_EXECUTION_AUTHORIZED=false`, `PROSPECTIVE_READY=false`, and `MODEL_SUPERIORITY_ESTABLISHED=false`.

**Scope breach disclosed:** an initial broad `rg` traversal of `EDA/` included Phase 21 and Phase 24 ledger paths despite attempted exclusions. No ledger was intentionally opened or cited, but that command may have read their text. The phase therefore cannot attest to zero ledger access. Further access stopped. This incident is recorded in the evidence bundle and prevents an unqualified no-ledger-access attestation.

The initial dirty worktree entries (`.DS_Store`, the supplied Phase 37 plan, `output/.DS_Store`, and `tmp/`) were preserved. Phase 37 added only this summary, the mission checkpoint, and its timestamped evidence bundle.

## Reopening condition

Reopen readiness only when a candidate package supplies: (1) durable source identity and permitted-use evidence; (2) authenticated event/completion/availability and revision clocks; (3) exact new sample boundaries and auditable access history showing no outcome exposure; (4) a custodian, seal, and opening log; and (5) a pre-access target/origin/horizon/maturity/key/split/comparator contract. An independent reviewer must then assess the evidence and final hashes before any future protocol-design readiness claim. Any empirical execution requires separate explicit authorization.

## Artifacts

The timestamped bundle at `reports/figures/2026-11-12_16-53-37_phase37_data_holdout_readiness/` contains source inventory and cards, custody assessment, clock contract, evaluation feasibility, acceptance matrix, independent-review status, scope record, and SHA-256 manifest. `run_manifest.json` covers every regular file in the bundle except itself. The manifest is integrity evidence, not source authentication.
