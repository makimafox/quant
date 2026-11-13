# Phase 49 — Prospective Reported-Volume Protocol (2026-11-12)

## Decision

`FROZEN_AWAITING_PROSPECTIVE_OBSERVATIONS`. The live Docker database is available, but its market feed has not advanced past 2026-11-05. No forecast origins or labels exist, no model has been fitted, and no score has been computed. The Phase 48 realized-volatility snapshot is a duplicate of prior research and is retained as an engineering artifact only.

## Database evidence

All empirical statements here come from the live Docker PostgreSQL database `quant_warehouse`, queried read-only in repeatable-read snapshots. The market table contains 2,582 XAUUSD and 2,582 XAGUSD daily records. The latest XAUUSD trade date is 2026-11-05; its stored ingestion timestamp is `2026-11-07T23:12:00.676808+00:00`. Protocol baseline snapshot is `783:783:` with source fingerprint `30b01a44da9035afb3fb4eb821350245edaa8d3802b0a0776fce0f412ab75ed9`.

The `quant_data_pipeline` Airflow DAG is active and unpaused, but its last successful warehouse load was 2026-11-07. Three later load attempts (2026-11-08, 2026-11-10, 2026-11-12) failed when stored historical `volume` values differed from incoming values: XAUUSD 2026-11-01 in the first run and XAGUSD 2026-11-05 in the latter two. Task logs reported no other changed fields for these conflicts. The task exited before publishing, so the database has not advanced.

The loader now has an explicit policy for volume-only history revisions: preserve the stored historical volume, append a hash-chained local audit event, and allow unrelated new keys to load in the same transaction. Every other historical field change remains fail-closed. Audit events state they are “not yet committed at audit time”; they do not claim that a warehouse transaction committed. For direct local loader runs the audit path defaults to `research/prospective/market_volume_revision_audit.jsonl`. Airflow overrides it to `logs/research/prospective/market_volume_revision_audit.jsonl` on the host-mounted logs volume; Phase50 documents this persistence correction. No Airflow run was triggered and no PostgreSQL write was made during this phase.

## Duplicate audit

The Phase 48 feature `xauusd_snapshot_realized_volatility_20` computes square-root realized volatility over 20 adjacent close returns. Phase 15.3 already studied `realized_variance_20`, and Phases 9–20 / 23 catalogued closely related realized-volatility features. Its saved live-snapshot value remains `0.06711273645932263`; the refreshed artifact is `research/features/implementations/xauusd_snapshot_realized_volatility_20.json` (SHA-256 `581128c8757d32a63cd97780d5a60d59ebfb5b4a1fb86be9b8eef57db9a75e1b`). It is not a distinct predictive candidate.

## Frozen prospective hypothesis

H49 asks whether a positive shock in the provider-reported XAUUSD `volume` field adds information about next-native-row squared close log return beyond fixed EWMA(0.94) variance.

- Feature: `ln(volume_t / median(volume_{t-20}, ..., volume_{t-1}))`; requires 21 positive rows marked observed and stable source identity. The field's economic units are unverified; it is not interpreted as trade count.
- Target: `(ln(close_{t+1}/close_t))^2` for the next native XAUUSD row, retrieved only in a later database snapshot.
- Candidate: one Ridge model of log next squared return on log EWMA variance and reported-volume log ratio. It will fit once, at the first eligible origin, using only labeled pairs whose target date is no later than the frozen baseline date (2026-11-05); at least 250 training pairs are required.
- Baseline: fixed EWMA variance, decay 0.94.
- Evaluation: first 252 strictly prospective origin forecasts; paired QLIKE; circular moving-block bootstrap (10,000 replicates, block length 20, seed 49048); success only if the upper 95% interval for candidate-minus-baseline QLIKE is below zero. No interim aggregate scoring, tuning, replacements, or relabeling.
- Timing: only the latest unique row in a read-only repeatable-read snapshot may be forecast. The source fingerprint/latest date must remain unchanged in a second read after feature computation. Target construction is a separate command; target date must be after the recorded UTC decision date and absent from the origin snapshot. `ingested_at` remains fetch-time provenance, not a database first-seen timestamp. Any input-prefix revision invalidates the protocol.

Protocol v5 supersedes v1-v4 before any forecast or label was recorded. A shared validator checks every protocol-bound event before observe, mature, or evaluate; it rejects duplicate model fits/origins, orphan targets, and post-evaluation writes. The protocol states explicitly that recursive EWMA is reproducible only against the same unchanged database history (the full close history is not archived in each event). Frozen protocol SHA-256: `78bd95167a60f89adf004e3dd54b5abbb9ff4612ca050364b72192dc73c14288`. Protocol file: `research/prospective/volume_shock_protocol_v5.json`. The v5 local event ledger is `research/prospective/volume_shock_events_v5.jsonl`; it has no events yet. Eligible origin trade dates must be strictly after 2026-11-12.

## Current results and next action

The actual database returned latest XAUUSD date 2026-11-05, so observation returned `WAITING_FOR_FRESH_INTERNAL_OBSERVATION`. Maturity returned `NO_PROSPECTIVE_FORECASTS`; evaluation returned `WAITING_FOR_PROSPECTIVE_TARGETS` with 0 of 252 labels and `scores_computed=false`.

The exact data dependency is at least one new, quality-valid XAUUSD native daily row dated strictly after 2026-11-12, committed in the internal warehouse after the protocol start, with 21 valid observed volume values available for its feature. A later next-native-row must arrive to mature its target. Continue only through normal internal ingestion; inspect the local revision audit and run `quant-prospective-features observe`, `mature`, and `evaluate` as the protocol allows. The Airflow loader policy has unit coverage but has not yet been exercised against a live load. Do not treat this protocol as evidence of predictive value or historical point-in-time availability.

## Verification

- Focused tests after v5 shared-ledger validation: 31 passed; phase25 loader compatibility: 12 subtests passed.
- The tests use generated fixtures only to verify code behavior; they contribute no market observations or empirical claims.
- No synthetic or external market data was used for empirical analysis. No Airflow task was triggered, and this work made no PostgreSQL writes.
- Independent audit prompted the v3-v5 linkage and provenance corrections. Static review found the timing controls fail-closed; no eligible live origin exists to exercise them. The audit record is `research/audits/phase49_independent_review.md`.

## Artifacts

- Implementation: `src/quant/eda/prospective_features.py`
- Loader policy: `src/quant/data/pipeline/db_loader.py`
- Tests: `tests/eda/test_prospective_features.py`, `tests/test_market_loader_history_guard.py`
- Registries: `research/features/registry.json`, `research/hypotheses/hypothesis_registry.md`, `research/experiments/experiment_registry.json`
- State: `research/memory/research_state.json`, `research/memory/blockers.json`
