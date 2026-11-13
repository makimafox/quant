# Phase 69 — Autonomous Quant Feature Quality and Diversity Research

**Date:** 2026-11-13  
**Source snapshot:** `783:783:`  
**Status:** descriptive quality research complete; no predictive validation performed.

## Objective and research boundary

Phase 69 evaluates the 16 Phase 68 descriptive features for redundancy, temporal behavior, robustness, and reproducibility. Inputs are exclusively the stored matrices in `research/features/matrices/2026-11-13_snapshot_783/`. The matrix bundle remains dataset-separated and marked `HISTORICAL_DESCRIPTIVE_ONLY`.

No live warehouse reads or writes, external market data, source-data fabrication, target construction, predictive model training, or cross-source point-in-time joins were used. Source release and historical availability clocks remain unverified. Owner attestation is not treated as independent verification of vendor permission.

## Phase 68 baseline verification

The manifest declares 12,706 market rows with nine features, 6,380 macro rows with four features, and 522 COT rows with three features (19,608 rows total). The three CSV SHA-256 hashes, row counts, feature columns, and bundle registry are verified by `verify_matrix_bundle`. The original CSVs, manifest, feature registry, and stored statistical diagnostics are preserved.

The pre-existing `statistical_diagnostics.json` records verification of the bundle, registries, source snapshot, and implementation hashes. Phase 68 reports a deterministic matrix replay and 79 focused tests. Phase 69 adds no feature formula changes.

## Methods

Reusable code lives in `src/quant/eda/features/quality/`:

- `diagnostics.py` verifies matrix and registry hashes, computes pairwise finite Pearson/Spearman correlations with undefined values kept null, produces time-ordered window summaries, and reports actual-tail sensitivity without modifying observations.
- `research.py` rebuilds redundancy, temporal, and robustness JSON outputs from the stored matrix files. It keeps instrument groups separate and records skipped diagnostics with reasons.
- `registry.py` combines versioned feature definitions with the three diagnostic outputs to produce the machine-readable quality registry. It verifies source matrix bytes before assembly.

The redundancy report uses pairwise finite observations and the existing Phase 68 high-rank-overlap convention (`abs(Spearman rho) >= 0.98`) as a descriptive flag only. Temporal diagnostics use chronological equal-row quarters and first/second-half comparisons. Since no stability cutoff was prespecified, the report does not turn the observed shift into a binary `UNSTABLE` label. Robustness analysis uses existing observations, reports missingness and tail influence, and does not remove outliers.

## Results

All 16 features are `ENGINEERING_VALID` on Phase 68 formula/contract evidence and implementation hashes, source artifact verification, and the Phase 68 focused test run. That label does not mean model validated.

Parkinson and Garman–Klass volatility are not formula-equivalent. Their Spearman correlations range from 0.9849 to 0.9955 across five instruments, with pairwise sample sizes from 2,494 to 2,563. Both are flagged `REDUNDANT` and `DEPRIORITIZE_AS_REDUNDANT` as highly overlapping descriptive representations. No predictive redundancy is inferred, and the diagnostics do not establish which formula to retain if the library chooses one representative.

The most pronounced temporal shift occurs in CPIAUCSL `macro_change_directional_balance_20`: 86 valid observations split 39/47 across the chronological halves (32 missing of 118 rows), standardized mean difference approximately 2.99, and variance ratio approximately 0.161. The registry gives this feature `RETAIN_WITH_WARNING` and records the metric and sample. No binary `UNSTABLE` classification is assigned because a stability decision threshold was not prespecified.

The registry dispositions are 13 `RETAIN`, one `RETAIN_WITH_WARNING`, and two `DEPRIORITIZE_AS_REDUNDANT`. No `QUALITY_BLOCKED` status is supported by current evidence. Temporal stationarity, long-run stability, predictive usefulness, and alpha remain unestablished.

## Deliverables

- `research/features/quality/redundancy_analysis.json`
- `research/features/quality/temporal_stability.json`
- `research/features/quality/robustness_analysis.json`
- `research/features/quality/feature_quality_registry.json`
- `research/features/quality/quality_summary.md`
- `src/quant/eda/features/quality/`
- `tests/eda/test_feature_quality.py`
- `docs/CODEX_QUANT_PHASE69_FEATURE_QUALITY.md`

## Reproduction and tests

Rebuild the machine-readable reports and registry:

```sh
PYTHONPATH=src ./.venv/bin/python - <<'PY'
from quant.eda.features.quality import write_quality_research, write_feature_quality_registry

matrix = "research/features/matrices/2026-11-13_snapshot_783"
quality = "research/features/quality"
write_quality_research(matrix, quality)
write_feature_quality_registry(matrix, quality)
PY
```

The focused suite covers pairwise missing alignment, constant and short samples, irregular timestamps, tail sensitivity, deterministic results, source-manifest and implementation-hash verification, stable feature IDs, and deterministic registry generation. The latest run passed 91 tests.

## Independent audit

An independent read-only review checked the current matrices, output evidence, registry classifications, reusable diagnostic code, test evidence, and documentation. It confirmed all 16 features, all 201 pair records, the source matrix hashes, implementation-hash verification, the test-file hash binding, and the corrected CPIAUCSL valid/missing counts. The reviewer found no unresolved material correctness defects and independently reran `tests/eda/test_feature_quality.py` (12 passed).
