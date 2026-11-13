# Phase 73 — Predictive Research Eligibility

**Primary decision: `BLOCKED_EVIDENCE`.** No current internal dataset is cleared for historical predictive target construction, training, or evaluation. No empirical targets, model fits, scores, or predictions were created in this phase. A future-only path is specified, but it is **not currently ready** because operation-specific rights and prospective timestamp evidence are incomplete.

## Decision summary

| Dataset | Descriptive research / features | Historical predictive research | Prospective path |
| --- | --- | --- | --- |
| `public.market_prices` | Partially verified under owner attestation; features remain `HISTORICAL_DESCRIPTIVE_ONLY` | Blocked: bar completion, publication/first availability, revisions and rights unresolved; evaluation intervals exposed | Possible after source/instrument rights, immutable source clocks and prospective controls pass |
| `public.macro_indicators` | Partially verified under owner attestation; features remain `HISTORICAL_DESCRIPTIVE_ONLY` | Blocked: release times, vintages/revisions and predictive rights unresolved; evaluation intervals exposed | Possible after per-series release/vintage capture and rights pass |
| `public.cot_positioning` | Partially verified under owner attestation; features remain `HISTORICAL_DESCRIPTIVE_ONLY` | Blocked: report publication/first availability and revisions are absent; evaluation intervals exposed | Possible after publication/receipt and revision history are captured and rights pass |
| `public.quant_daily_features` | Descriptive derived table only; session-aligned lineage is partly documented | Blocked: joined dependency clocks do not establish as-of availability; no separate target rights or untouched interval evidence | Rebuild from separately authorized sources with every dependency available by a frozen cutoff |

The owner attestation in `EDA_MISSION.md` is broad, but the recorded authorization registry lists descriptive, feature-engineering and reproducibility purposes, while source-use controls require explicit protocol-bound predictive evidence. These records conflict in scope. The conflict is preserved as unresolved; this phase does not elevate the attestation into a predictive gate pass. Publication or export rights are also unverified.

## Evidence findings

The inspected Phase 72 matrix is tied to database snapshot ID `783:783:` and has reproducible matrix file hashes. The prior snapshot record states that the warehouse does not retain an immutable export, so the ID does not make the current warehouse contents independently reproducible. Phase 72 records feature engineering and source lineage as passed for the three curated datasets; its G3 PIT status is `UNKNOWN`, predictive authorization and target construction are `UNKNOWN`, and G6 interval integrity is `FAIL`. Its dry run performed no target construction or model fit.

Stored observation labels and batch ingestion times are not authenticated source publication or first-availability times. Market bar labels do not prove bar completion. Macro observation dates do not prove release times or historical vintages. COT report dates do not prove publication/availability. The source metadata audit and matrix manifests document missing availability clocks and revision history. No prediction-cutoff/source-availability pairs are verified.

Prior empirical model scores and adaptive development work do exist beyond the current Phase 71/72 registry. The Phase 15.3 XAUUSD run scored 5,322 matched model-origin records over a documented source sample from 2016-11-06 through 2024-11-19. Phase 28.2 reports 3,727 paired ^GSPC origins with validation windows spanning 2019-11-25 through 2025-04-02; Phase 33 reports 3,727 paired DX-Y.NYB origins, though the exact scored-origin interval still needs reconstruction from its archived fold artifacts. Earlier Phase 9 XAUUSD scores and Phase 14.1 VIX/XAUUSD feature screening also exposed development samples. These intervals are not untouched holdouts. The H49 prospective registry separately records zero forecasts and zero matured targets. The repository still lacks a complete cross-project human and system access log, so no other historical interval can be certified sealed.

## Operation-level decisions

- **Descriptive research and feature engineering:** Partially verified within the owner-attested read-only internal academic-research scope. This is not independent proof of source/vendor rights. Existing features remain `HISTORICAL_DESCRIPTIVE_ONLY`.
- **Predictive target construction:** Blocked or unverified for all source datasets. Candidate formulas in the rights assessment are proposals only; no target may be built until target-use rights and relevant timing gates pass.
- **Model training and evaluation:** Blocked or unverified. Predictive-use rights, PIT evidence, target eligibility and evaluation integrity are not jointly established for any dataset.
- **Research publication or export:** Unverified. No source-level publication, redistribution or derived-output permission was established.

## Prospective recovery

`research/eligibility/phase73/prospective_evaluation_protocol.json` defines prerequisites without declaring prospective readiness. Before collection, obtain independently reviewable rights for each source/instrument and operation, preregister and hash the hypothesis and analysis, freeze features and model configuration, and define future-only cohort rules. For every source dependency, retain distinct observation, publication, first-available, warehouse-ingestion, revision/version, snapshot and prediction-cutoff fields. Reject missing, contradictory, revised-without-history, mixed-snapshot or late-ingested records. Keep predictions and access events immutable, prevent outcome access during selection, and apply predeclared target-horizon purges and justified embargoes. Evaluate only once the frozen future cohort has matured and passed an independent audit. No future interval is claimed to exist or have been evaluated.

## Software changes and verification

The Phase 73 evidence helpers add strict PIT timestamp validation, single-snapshot checks, and fail-closed prospective-readiness checks. Tests use synthetic records only to verify software behavior. The dataset matrix and evidence manifest link each decision to local evidence. These additions do not change production warehouse data, query external sources, modify Airflow, generate empirical targets or train models.

See [the PIT evidence](../research/eligibility/phase73/pit_evidence.json), [rights and target assessment](../research/eligibility/phase73/rights_target_eligibility.json), [evaluation integrity](../research/eligibility/phase73/evaluation_integrity.json), [dataset eligibility matrix](../research/eligibility/phase73/dataset_eligibility_matrix.json), and [prospective protocol](../research/eligibility/phase73/prospective_evaluation_protocol.json).

Phase 73 figures (each available as PNG, SVG and PDF): [PIT evidence coverage](../reports/figures/phase73/2026-11-13_phase73_pit_evidence_coverage_v9.png), [operation-specific rights](../reports/figures/phase73/2026-11-13_phase73_operation_rights_matrix_v9.png), [historical holdout exposure](../reports/figures/phase73/2026-11-13_phase73_holdout_exposure_timeline_v9.png), [eligibility dependencies](../reports/figures/phase73/2026-11-13_phase73_predictive_eligibility_dependencies_v9.png), [prospective evaluation design](../reports/figures/phase73/2026-11-13_phase73_prospective_evaluation_design_v9.png), and [remaining blockers](../reports/figures/phase73/2026-11-13_phase73_research_blocker_matrix_v9.png). The figure manifest records every versioned export and hash.
