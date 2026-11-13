# Phase 69 Feature Quality Summary

**Source snapshot:** `783:783:`  
**Source bundle:** `research/features/matrices/2026-11-13_snapshot_783/`  
**Scope:** historical descriptive engineering and statistical characterization only.

## Evidence reviewed

The Phase 68 bundle contains 19,608 rows and 16 feature definitions: 12,706 market rows (9 features across five instruments), 6,380 macro rows (4 features across three series), and 522 GOLD COT rows (3 features). The three CSV SHA-256 digests and bundle feature registry match the Phase 68 manifest. The original matrices and manifest were not changed.

All analyses retain dataset and instrument boundaries. They use finite pairwise alignment, chronological time ordering, and actual observations. Undefined correlations remain null. No cross-source joins, targets, models, external datasets, or warehouse writes were used.

## Findings

- **Redundancy:** Parkinson and Garman–Klass volatility have distinct registered formulas, but their empirical association is consistently high across all five market instruments. Spearman rho ranges from 0.9849 to 0.9955, with 2,494–2,563 paired observations per instrument. Both are flagged `REDUNDANT` and recommended for deprioritization as overlapping descriptive representations. This does not establish mathematical or predictive equivalence or select a superior formula.
- **Temporal behavior:** CPIAUCSL `macro_change_directional_balance_20` has 86 valid values across its chronological halves (39 and 47; 32 missing from 118 rows), standardized mean difference about 2.99, and variance ratio about 0.161. This is recorded as a warning. No feature receives a binary `UNSTABLE` classification because no stability cutoff was prespecified.
- **Robustness and data quality:** Diagnostics report per-instrument coverage, actual-tail influence, timestamp gaps, and duplicate timestamps. Actual extreme observations are characterized and retained. Gaps may reflect cadence, weekends, holidays, or market closures; no calendar was used to call them defects. Stored matrices cannot independently reconstruct every source denominator or dependency window.
- **Engineering:** All 16 features are `ENGINEERING_VALID` on available evidence: Phase 68 implementation and matrix contracts, verified source artifacts, and the Phase 68 focused test run. This is not model validation.

## Curated descriptive disposition

| Disposition | Count |
| --- | ---: |
| `RETAIN` | 13 |
| `RETAIN_WITH_WARNING` | 1 |
| `DEPRIORITIZE_AS_REDUNDANT` | 2 |

The warning applies to `macro_change_directional_balance_20`. The two deprioritized features are `parkinson_volatility_20` and `garman_klass_volatility_20`. These are descriptive-library recommendations only. The analysis provides no basis to claim predictive redundancy or choose a winner between the volatility formulas.

## Boundaries and limitations

Every feature remains `HISTORICAL_DESCRIPTIVE_ONLY`. Historical release, bar-completion, and source-availability clocks remain unverified. Owner attestation for internal feature engineering is recorded in the source bundle; vendor permission was not independently verified. Temporal summaries are descriptive and serially dependent. No stability result implies alpha or predictive usefulness.

## Reproduction

From the repository root, regenerate the reports and registry:

```sh
PYTHONPATH=src ./.venv/bin/python - <<'PY'
from quant.eda.features.quality import write_quality_research, write_feature_quality_registry

matrix = "research/features/matrices/2026-11-13_snapshot_783"
quality = "research/features/quality"
write_quality_research(matrix, quality)
write_feature_quality_registry(matrix, quality)
PY
```

The reusable entry points are in `src/quant/eda/features/quality/`. Focused software tests are in `tests/eda/test_feature_quality.py`.
