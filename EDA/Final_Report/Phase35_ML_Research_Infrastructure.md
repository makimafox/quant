# Phase 35 — Reproducible ML Research Infrastructure and Evidence Governance

**Proposed decision:** `ML_RESEARCH_INFRASTRUCTURE_READY_FOR_SYNTHETIC_USE`  
**Phase 34 decision retained:** `NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED`  
**Research boundary:** no empirical query, market-row training, new target construction, predictive search, forecast commitment, or trading/inference.

## Executive summary

Phase35 adds a small experiment control plane around existing Quant repository components. It provides versioned typed contracts, canonical content identities, a local append-only plan registry, distinct review and approval events, a fixture-only keyed QLIKE runner, a narrow synthetic Ridge fit adapter, tamper/missing/unexpected-file checks, a read-only legacy index, and a small deterministic example. Phase21 and Phase24 forecast ledgers remain separate and untouched. Phase29 quarantine records are indexed by existing recorded hashes and remain excluded from empirical summaries.

The complete test suite passed after installing the missing `pytest` runner into the ignored local `.venv`; this changed no project dependency file. The Phase35-focused suite separately tests the newly added surfaces. A separate skeptical reviewer returned `PASS_WITH_LIMITATIONS`; its attributed review is recorded in the run bundle. Local reviewer identity is not cryptographically authenticated.

**No Phase35 empirical result exists.** The fixture score outputs below are synthetic software checks only. The synthetic Ridge adapter fits only a deterministic generated fixture, never market data. Phase34's `NO_DISTINCT_MODEL_HYPOTHESIS_SUPPORTED` decision is unchanged.

## Architecture map

```mermaid
flowchart LR
    A[Existing feature registry] --> C[ExperimentPlan contracts]
    B[Existing dataset and PIT contracts] --> C
    D[Existing purged split utilities] --> C
    E[ModelSpec and MetricSpec] --> C
    C --> R[Hash-addressed filesystem registry]
    R -->|freeze, independent review, separate approval| X[Synthetic-only runner]
    X --> Q[Existing QLIKE helper]
    X --> O[Typed ExperimentRun and artifact manifest]
    O --> V[Keyed replay audit and quarantine filter]
```

The plan registry is not the Phase21 forecast ledger. It stores plan bytes and a hash-chained append-only event file under a separate caller-supplied root. The only executable scorer enforces `source_type == SYNTHETIC`; the synthetic Ridge helper also requires `classification == SYNTHETIC_SOFTWARE_TEST`.

## Reused and built capabilities

| Capability | Existing component reused | Phase35 addition / outcome |
|---|---|---|
| Feature formulas and lineage | `src/quant/eda/features/registry.py` | `FeatureSetContract` binds a unique ID set and registry digest; it rejects duplicate IDs and formula-hash mismatch. |
| Dataset snapshot/readiness | `src/quant/eda/datasets/contract.py` | `DatasetSnapshotContract` records source/schema/ordered-key/ordered-value/adapter digests, bounds, provenance status, acquisition/access clock provenance and confidence. Existing dataset contracts were not changed. |
| Source and PIT evidence | `src/quant/eda/provenance_contract.py` and `src/quant/eda/acquisition/contracts.py` | Status values remain explicit. Unknown or unverified clocks are never promoted from a date label or ingestion timestamp. |
| Walk-forward purging | `src/quant/eda/validation/chronological.py` | `SplitContract` binds ordered boundaries, train/validation membership hashes, purge/embargo counts, and optional inner/outer split references. |
| Training and score primitives | `src/quant/models/offline_volatility_training.py` | The fixture Ridge adapter calls existing fold-local Ridge/QLIKE code. The keyed supplied-forecast path calls the existing QLIKE helper. Both paths accept synthetic fixtures only. |
| Synthetic broad lifecycle | `src/quant/eda/demo.py` | Preserved unchanged. A smaller control-plane fixture exercises plan registration, freeze, review, approval, replay, run record, and manifest. |
| Forecast ledger | `src/quant/eda/forecast_ledger.py` | Not opened, imported, migrated, or modified. New experiment state is held in a distinct filesystem registry. |

Machine-readable map: `reports/figures/2026-11-09_10-52-09_phase35_ml_research_infrastructure/reuse_vs_build_matrix.json`.

## Contract and state coverage

All contracts use schema version `1.0.0` and typed frozen dataclasses in `src/quant/eda/experiments/contracts.py`. Canonical identity is UTF-8 JSON with sorted object keys, compact separators, finite IEEE-754 binary64 values, and timezone-aware timestamps normalized to UTC `Z`. Nonfinite numbers and naive timestamps are rejected. Identity is a SHA-256 of canonical content, not a filename.

| Contract | Important frozen fields and guards |
|---|---|
| `DatasetSnapshotContract` | source type/identity/namespace/instrument/interval; observation semantics; schema, ordered-key/value and adapter digests; snapshot ID; row count/date bounds; acquisition/access time plus provenance/confidence; provenance state. `input_signature` hashes all fields. |
| `TargetContract` | task/target ID/formula; `target_kind` (`variance` distinct from `volatility`); units; positive unique horizons and `horizon_unit`; origin/end/maturity and leakage rules; optional target-source fingerprint. |
| `FeatureSetContract` | unique feature IDs (not feature×horizon readiness rows); registry digest; one exact formula/version/hash and lookback/lag/availability/lineage/fold-local/missing/clipping definition per ID. |
| `SplitContract` | chronologically ordered train/validation boundaries and key digests, explicit purge/embargo, provenance, optional inner/outer split digests. It rejects overlapping/out-of-order folds. |
| `ModelSpec` | baseline/candidate/fixture role, feature-contract hash, fixed configuration, explicit seeds, environment/code digests and fit restrictions. |
| `MetricSpec` | QLIKE formula, omitted target-only constant, target/prediction units, variance floor/clipping, unique composite keys, row/aggregate and fold weighting, paired comparison, and full RNG/block/resampling/percentile fields whenever uncertainty is configured. |
| `ExperimentPlan` | links every contract, hypothesis, bounded budget, phase, allowed operations, stop rules, author/time and optional superseded-plan hash. Metric units must match target units; each model's feature-contract digest must match the frozen feature set. |
| `ExperimentRun` | one plan hash; dataset/code/environment fingerprints; timestamps and event digest; output identities; failures; classification, decision, numerical certification state and caveats. Synthetic output remains `PRODUCER_SCORE_ONLY`. |

Registry states are `DRAFT → FROZEN → APPROVED_FOR_SEPARATE_EXECUTION → RUNNING → COMPLETED`, with `STOPPED`, `FAILED`, and `QUARANTINED` terminal alternatives. Completed artifacts may be quarantined if replay hashes fail. Plan registration is idempotent by content hash; amendments make new identities and preserve `supersedes_plan_sha256`; state events are hash-chained under a process lock. The approval transition requires a prior passing review from an identity distinct from the author and an approver distinct from both. Local actor IDs and evidence references are **not cryptographically authenticated** (`LOCAL_IDENTITY_UNVERIFIED`); the demo approval string is not owner authorization.

## Synthetic lifecycle and numerical audit

The archived demo run is under `reports/figures/2026-11-09_10-52-09_phase35_ml_research_infrastructure/synthetic_example/`. The supplied forecast fixture has three explicit composite origin/horizon keys, two model identifiers and six row scores. Its exact row-loss contract is the production implementation from `src/quant/models/offline_volatility_training.py`: `log(max(prediction, 1e-12)) + target / max(prediction, 1e-12)`, with finite nonnegative variance targets and finite positive variance predictions. The shared target-only constant is omitted. No bootstrap or cross-fold pooling is attempted for this fixture.

The fixture generated these scores (software test only):

| Origin | Model | Target | Prediction | QLIKE |
|---|---|---:|---:|---:|
| fixture-001 | candidate_fixture | 0.04 | 0.06 | -2.1467440500933694 |
| fixture-001 | ewma_fixture | 0.04 | 0.05 | -2.195732273553991 |
| fixture-002 | candidate_fixture | 0.09 | 0.10 | -1.4025850929940455 |
| fixture-002 | ewma_fixture | 0.09 | 0.08 | -1.4007286443082556 |
| fixture-003 | candidate_fixture | 0.01 | 0.03 | -3.1732245639866483 |
| fixture-003 | ewma_fixture | 0.01 | 0.02 | -3.412023005428146 |

These hard-coded synthetic targets and predictions are not a candidate comparison or evidence of performance. The candidate and baseline means are present only to exercise typed serialization; they must not be used to claim superiority.

`fit_synthetic_ridge_fixture` is a separate tiny adapter to existing fold-local Ridge code. The deterministic smoke fixture uses 40 generated rows, one input column, 30 outer training rows, one 20/10 inner split, 10 evaluation rows, five registered Ridge inner configurations and one final outer fit (six total fit calls). It emits only `SYNTHETIC_SOFTWARE_TEST` rows, and is deliberately not part of the supplied-prediction plan run.

The test suite independently checks each fixture QLIKE using the literal Python `math.log(prediction) + target / prediction` expression. For mismatch audits, `compare_keyed_scores` aligns by the full composite key and records the offending key, expected/actual score, absolute and relative error, tolerance, scorer/environment digests, and exception traceback when a comparison errors. `write_replay_audit` writes once and refuses overwrite. An exercised divergence was `o1/horizon=1`, expected `2.0`, actual `2.1`, absolute error `0.1`, relative error `0.04761904761904766`; the record was written in a temporary test directory.

## Artifact provenance and legacy handling

The example run writes `plan.json`, `fixture.json`, `row_scores.json`, `results.json`, `run_event.json`, typed `run_record.json`, and a per-run `manifest.json` with SHA-256 and byte size for every other file. `run_event.json` records actual source-file-content digests for contracts, registry, runner, and existing training helper; Python/platform and NumPy/pandas/scikit-learn versions; Git HEAD and dirty-worktree count as **metadata only**. Git HEAD is not presented as the source identity. Manifest verification blocks missing, unexpected, mismatched or symlink artifacts. Replaying an identical completed plan returns verified artifacts without rescoring; a tampered replay moves the plan to `QUARANTINED`.

`legacy_index.json` is metadata-only: it records file path, byte count, current SHA, whether a saved historical manifest/index hash matched, copied classification labels, quarantine flag, and explicit no-import/no-mutation flags. It includes 25 selected records, of which all 11 Phase29 quarantine artifacts matched the Phase29.1 quarantine index and remain quarantined; four selected Phase15.3/28.2/29.2/33 files matched their saved manifest entries; ten selected files had no matching historical manifest entry in this index and are marked `NOT_LISTED_OR_NO_MANIFEST`, not upgraded. Quarantined contents were not parsed as evidence. Hash match establishes byte identity only, not mathematical correctness or source truth.

## Acceptance-gate status

| Gate | Status | Evidence / limitation |
|---|---|---|
| 0 — Repository/evidence inventory | PASS | Reuse/build map, metadata-only legacy index, frozen-state preservation. Entry HEAD `9e5454c07abad349c7e9669c8c08474fc9e5a970`; Phase35 entry metadata recorded 454 status entries. The refreshed demo run recorded 457 status entries, matching the current worktree; counts are time-specific and include Phase35 artifacts added during the phase. No cleanup or reset. |
| 1 — Versioned contracts | PASS for implemented subset | Eight contract types, canonical hashes, key/unit/time/fold guards and explicit unknown states; examples and tests present. Not a replacement for existing row-level dataset/PIT readiness gates. |
| 2 — Registry/state machine | PASS for local synthetic control plane | Immutable content-addressed plans, append-only hash-chained events, approvals require distinct review and approval identities, terminal negative/quarantine retention and idempotency. Signatures/trust roots/concurrent network writers are not implemented. |
| 3 — Synthetic runner | PASS for synthetic use, bounded | Supplied forecasts go through exact-key QLIKE replay; a separate Ridge adapter invokes the existing fold-local fit helper only on a generated fixture. The two smoke paths are distinct; no generic real-data training runner was added. |
| 4 — Provenance/reporting | PASS for local artifacts | Typed run, source code and environment fingerprints, event records, per-run manifest, read-only legacy index and quarantine filter. Local identity and artifact hashes do not prove upstream timing. |
| 5 — Adversarial verification | PASS for covered cases | 29 Phase35 tests and 7 subtests cover canonicalization, tamper, states, concurrency/idempotency, key/unit/fold checks, no-faux-output stops, quarantines, Ridge synthetic fit, and independent score arithmetic. See exact commands below. |
| 6 — Independent review | PASS_WITH_LIMITATIONS | Separate reviewer inspected code and artifacts, independently computed all six synthetic row scores, checked source digests and 6/6 run manifest entries, and reviewed registry separation and fail-closed tests. Local actor strings are not authenticated; no empirical validity is claimed. See `independent_review.json` and `independent_review.md`. |

## Verification and preservation

- Phase35-focused: `PYTHONPATH=src .venv/bin/python -m pytest -q tests/eda/test_phase35_experiments.py` — **29 passed, 7 subtests passed**.
- Full repository suite (final rerun after the synthetic Ridge chronology guard): `PYTHONPATH=src .venv/bin/python -m pytest -q` — **601 passed, 18 skipped, 41 warnings, 76 subtests passed** in 94.66 seconds. Skips are the existing disabled provider integration tests. Pytest was installed into the ignored local `.venv` only; `pyproject.toml` and lockfiles were not changed.
- `compileall` for Phase35 package/tests, existing EDA CLI `--help`, models CLI `--help`, and `git diff --check` passed. No new Phase35 CLI was added: the project `quant` entry point is a placeholder and the EDA CLI is a broad historical workflow.
- The full suite uses mocks/temp fixtures for database/ledger coverage. Phase35 itself did not query PostgreSQL, access protected labels, open Phase21/24 ledgers, invoke Airflow/schedulers, run historical model fitting, score historical targets, or create forecasts.
- The Phase35 entry worktree snapshot recorded 454 status entries at HEAD `9e5454c07abad349c7e9669c8c08474fc9e5a970`. The synthetic demo later recorded 457 entries; the current status count is 457. These are snapshots at different points, not a claim that all dirty files predated Phase35. Only Phase35 package/tests/report/checkpoint/artifact files were created by this phase. No Phase9–34 historical result, protocol, manifest, forecast, source permission, or ledger was modified.

## Built, reused, deferred, blocked

- **Built:** versioned contracts, local plan state registry, synthetic supplied-score runner, synthetic Ridge adapter, keyed numerical incident recorder, quarantine-aware filtering, read-only legacy index, reproducible example and adversarial tests.
- **Reused:** existing feature registry, dataset/PIT contracts, chronological split tools, fold-local Ridge/QLIKE helper, manifest/hash patterns, and mock/test conventions.
- **Deferred:** CLI surface, online inference, scheduling, external experiment tracking, generic resampling engine, signed reviewer identity, real-data execution and model-family search.
- **Blocked by evidence/authority:** authenticated provider/session/availability clocks, source-backed point-in-time claims, any new empirical fit or forecast, and any independent performance claim. Those require separate authority and source-fingerprint gates.

## Independent skeptical review

**Verdict: `PASS_WITH_LIMITATIONS`.** Reviewer `/root/p35_independent_skeptical_review` inspected the implementation and run bundle. Its standalone `math.log(max(prediction,1e-12)) + target/max(prediction,1e-12)` implementation matched all six saved scores exactly; all four source digests matched the working tree and the run manifest verified 6/6 files. The reviewer checked distinct author/reviewer/approver strings, approval after passing review, fail-before-output/tamper quarantine tests, Ridge chronology guards, and the scoped Git status. No code correction was requested. This review certifies synthetic software behavior only. Local identity labels are `LOCAL_IDENTITY_UNVERIFIED`, not cryptographic signatures; the review does not certify real-data provenance or empirical results. Full attributed findings are in the Phase35 bundle.

## Decision and handoff

Phase35 builds a bounded **synthetic-only** control plane, while leaving real-data training and empirical claims disabled. Final decision: `ML_RESEARCH_INFRASTRUCTURE_READY_FOR_SYNTHETIC_USE`, with the limitations above. This status does not authorize a real-data model run, any new predictive hypothesis, or change to Phase34's decision. The next research step requires separate preregistration and source/holdout approval for a future justified study.
