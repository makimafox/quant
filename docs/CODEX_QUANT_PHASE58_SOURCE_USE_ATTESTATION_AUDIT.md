# Phase 58 — Source-Use Attestation and Research-Memory Audit (2026-11-12)

## Decision

`ATTESTATION_GATE_CONFIRMED; BLOCKED_SOURCE_RIGHTS`. The current validator already enforces the reviewer-attestation and exact-protocol requirements specified by the source-use README. Phase56's two independent reviewers had also confirmed those corrections with no remaining findings. This phase made no model or feature changes; it reconciles research memory and the hypothesis registry with the Phase57 result, then rechecks the fail-closed command.

## Gate verification

The live worktree implementation at `src/quant/eda/prospective_features.py` (SHA-256 `bbe380886e1b351ec7b68fce8d8f3c07d0c9298669bbc9c4ed8c15049fe39b54`) requires all of the following before H49 can access source rows or write prospective events:

- `status=AUTHORIZED`, `review_status=APPROVED`, and nonempty `reviewed_by`;
- timezone-aware `reviewed_at`;
- `source=tradingview`, `instrument=XAUUSD`, and both ML training and testing uses;
- exact active protocol ID and internal protocol hash;
- nonempty referenced evidence whose computed SHA-256 matches both `evidence_sha256` and `reviewed_evidence_sha256`.

The host protocol and Airflow-mounted protocol are byte-identical in the current worktree, each with file SHA-256 `4ad9936a4f6631b3c2e0e0d7dc2ab329354e91112d9d5796aed7ecdce854074d`. The protocol's internal canonical hash is `9ccbe54cc5bd1d923657751d50d8d8145a560e24debb872cfec9e8203d25a65f`; these are different hash domains and are both recorded in research memory. No authorization manifest or written authorization evidence is present in `docs/source_use/`.

`uv run quant-prospective-features observe` returned `BLOCKED_SOURCE_RIGHTS`, `database_read=false`, and `ledger_write=false`. This command checked the guard and did not query PostgreSQL. The H49 prospective event ledger remains absent. The software checks the manifest structure and evidence bytes; it cannot establish reviewer identity or decide the legal meaning of a permission document. The evidence must be human reviewed before any manifest is created.

## Research-memory reconciliation

The earlier Phase57 report and negative candidate decision are unchanged. `research/memory/research_state.json` now identifies Phase58 as current, carries the exact v8 protocol hashes and source-rights terminal state, and lists the actual resume requirements. `research/hypotheses/hypothesis_registry.md` records that H49 remains the only materially distinct candidate retained from the current screen and is blocked; RV20 remains an engineering duplicate. `research/experiments/experiment_registry.json` still records zero forecasts, zero targets, no fit, and no evaluation.

The stored warehouse evidence is carried forward from Phase56, not refreshed in this phase: snapshot `783:783:`, XAUUSD through 2026-11-05. No database query/write, DAG trigger, target construction, model fit, statistical score, or test run occurred.

## Exact resume conditions

1. A human-reviewed written grant or applicable terms covering ML training and testing on the TradingView-labeled OANDA:XAUUSD source, retained unmodified under `docs/source_use/` and SHA-256 referenced by a complete manifest.
2. A matching protocol-bound manifest/evidence copy in the Airflow mounted path before scheduled H49 tasks can proceed.
3. A quality-valid XAUUSD row strictly after 2026-11-12 and fetched after protocol creation, followed by later native data to mature the target. Historical PIT claims still require an authenticated source publication/bar-completion clock or internal first-seen/vintage record.
4. At least 250 eligible development pairs and 252 mature prospective evaluation targets under the frozen H49 protocol.

Until these conditions hold, do not bypass H49's rights gate or compute a model result. The prior RV20 family and existing cross-asset/co-jump screens do not currently justify another candidate.

## Independent review and verification

The Phase56 independent review covered the attestation requirements and recorded no remaining findings; see [`phase56_source_rights_gate_review.md`](../research/audits/phase56_source_rights_gate_review.md). The Phase58 gate recheck is documented at [`phase58_source_use_gate_recheck.md`](../research/audits/phase58_source_use_gate_recheck.md); it is a repository consistency recheck, not an independent external review. The Phase56 independent reviewers covered the authorization gate. The memory changes were checked against the actual protocol file, mounted copy, validator, README, registries, and CLI response. `git diff --check` is run after adding this report. No tests were run.

