# Phase 71 — Benchmark Preparation and Readiness

**Generated:** 2026-11-12 UTC  
**Source snapshot:** `783:783:` from `research/features/matrices/2026-11-13_snapshot_783/`  
**State:** benchmark preparation artifacts are descriptive/protocol documentation. No target labels or predictive models were generated.

## Reproducible inputs

The verified bundle contains 19,608 rows across three separate source matrices: Market (12,706), Macro (6,380), and COT (522). The matrices remain source-separated. Each has a recorded SHA-256 in the snapshot manifest and its data-use authorization is an owner-provided feature-engineering attestation. Vendor/source terms have not been independently verified.

The Phase 69 registry contains 16 engineering-valid descriptive features: 13 `RETAIN`, one `RETAIN_WITH_WARNING`, and two `DEPRIORITIZE_AS_REDUNDANT`. The warning disposition needs an explicit acknowledgement for default matrix selection. Deprioritized features remain in the registry. All outputs remain `HISTORICAL_DESCRIPTIVE_ONLY`.

## Eligibility findings

Dataset-specific states are recorded in [eligibility_matrix.json](../research/benchmarks/phase71/eligibility_matrix.json). Feature engineering and source-matrix integrity have recorded evidence. Historical PIT availability, predictive-operation authorization, evaluation interval exposure integrity, and model execution are not established. These are independent gates; an unknown gate is not a pass and does not imply a blanket prohibition on unrelated descriptive work.

No target values were computed. Candidate protocols may describe returns, volatility, direction, or regimes, but target construction remains gated on operation-specific authorization and verified time semantics. Existing intervals have prior research exposure; no sealed untouched holdout is asserted.

## Figures and reproduction

Six Phase 71 figure families are stored under `reports/figures/phase71/` as PNG, SVG, and PDF. The root manifest remains `reports/figures/phase71_figure_manifest.json`. Their actual UTC generation date appears in each filename. The superseded pre-dataset-label render and its original manifest are preserved under `research/benchmarks/phase71/prior_render_2026-11-12/`. Empirical panels summarize verified existing artifacts; the chronological split is explicitly schematic. The figure manifest records inputs, hashes, output hashes, sample sizes, interpretation, limitations, and code revision.

Rebuild the Phase 71 selection/readiness artifacts and figures from the stored inputs with:

```bash
.venv/bin/python research/benchmarks/phase71/generate_figures.py
```

The generator refuses to overwrite any same-date figure filename. It reuses a complete same-date render only when source, generator, and output hashes verify. Otherwise, move the prior render with its manifest to an archive before regenerating under a versioned suffix.

### Figure gallery

| Figure | PNG |
| --- | --- |
| Feature eligibility matrix | [Open PNG](../reports/figures/phase71/2026-11-12_phase71_feature_eligibility_matrix.png) |
| Dataset coverage and missingness | [Open PNG](../reports/figures/phase71/2026-11-12_phase71_dataset_coverage_missingness.png) |
| Curated feature selection | [Open PNG](../reports/figures/phase71/2026-11-12_phase71_curated_feature_selection.png) |
| Chronological evaluation protocol | [Open PNG](../reports/figures/phase71/2026-11-12_phase71_chronological_evaluation_protocol.png) |
| Research readiness gaps | [Open PNG](../reports/figures/phase71/2026-11-12_phase71_research_readiness_gaps.png) |
| Feature redundancy overview | [Open PNG](../reports/figures/phase71/2026-11-12_phase71_feature_redundancy_overview.png) |

## Readiness gap summary

| Requirement | Evidence state |
| --- | --- |
| Feature engineering | Verified by Phase 69 registry and recorded focused checks |
| Within-source matrix provenance | Verified snapshot manifest; no cross-source joins |
| Historical PIT timing | Unknown; release/bar-close/first-available timing is not authenticated |
| Predictive-use rights | Unknown; owner attestation is not independent vendor-rights verification |
| Target construction | Not performed; requires operation-specific authorization |
| Evaluation interval exposure | Unknown; historical exposure exists and no untouched holdout is verified |
| Model execution | Not eligible until the relevant gates pass |

These findings establish preparation progress only. They do not establish predictive validity, model readiness, or permission to use any dataset for a particular predictive operation.

## Independent audit

An independent review verified the Phase 70 source bundle against its manifest, inspected the selection and eligibility code, checked the benchmark specification and split boundaries, matched all source and export hashes in the Phase 71 figure manifest, and visually inspected the rendered figure set. The Phase 71 and relevant matrix/diagnostic tests passed in the combined regression run (115 tests, including the recorded Phase 69 suite). No unresolved material engineering or figure-provenance defects were found. Predictive PIT, operation rights, target eligibility, evaluation exposure integrity, and model execution remain unverified or ineligible; this audit does not assert predictive readiness.
