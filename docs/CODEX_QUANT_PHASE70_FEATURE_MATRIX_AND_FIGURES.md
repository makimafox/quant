# Phase 70 — Historical Feature Matrix and Scientific Figures

**Date:** 2026-11-13  
**Source snapshot:** `783:783:` (`research/features/matrices/2026-11-13_snapshot_783/`)  
**Status:** historical descriptive analysis only; no predictive evaluation was run.

## Executive summary

Phase 70 adds a reusable reader for the immutable Phase 69 feature matrices, a reproducible diagnostic builder, and seven figure families exported as PNG (300 DPI), SVG, and PDF. The matrix reader selects one of Market, Macro, or COT at a time and supports instrument, feature, feature-family, date-range, and curated-disposition filters. It preserves feature NaNs and does not perform cross-source joins.

The existing quality evidence remains: 16 features evaluated across 60 feature/instrument applicability pairs; 13 `RETAIN`, one `RETAIN_WITH_WARNING`, and two `DEPRIORITIZE_AS_REDUNDANT`. Parkinson and Garman–Klass volatility estimates have high within-instrument rank correlations across the five market instruments. CPIAUCSL directional balance has a large chronological half difference. These are descriptive findings, not evidence of predictive equivalence, stationarity failure, or alpha.

All 16 features remain `HISTORICAL_DESCRIPTIVE_ONLY`. The data do not establish point-in-time availability, model eligibility, or model validation.

## Data integrity and coverage

The Phase 69 bundle verifier passed for all three CSVs, snapshot ID, feature registry, and recorded implementation hashes. Verified CSV SHA-256 values and row counts are recorded in [`figure_manifest.json`](../reports/figures/phase70/figure_manifest.json) and [`diagnostics.json`](../reports/figures/phase70/diagnostics.json).

| Source matrix | Rows | Instruments/series | Features |
| --- | ---: | ---: | ---: |
| Market prices | 12,706 | 5 | 9 |
| Macro indicators | 6,380 | 3 | 4 |
| COT positioning | 522 | 1 | 3 |
| **Total** | **19,608** | **9 source series** | **16** |

The coverage heatmap displays valid percentages and counts and retains missing values in denominators. Macro feature coverage varies by series and feature; the market volatility estimators each have 95 missing records in the full matrix. See [Figure 1](../reports/figures/phase70/figure_01_coverage_heatmap.png).

## Feature quality and redundancy

The feature quality overview is a governance summary based on the Phase 69 curated registry. The dispositions are 13 `RETAIN`, one `RETAIN_WITH_WARNING`, and two `DEPRIORITIZE_AS_REDUNDANT`; the two deprioritized features are Parkinson and Garman–Klass volatility. See [Figure 6](../reports/figures/phase70/figure_06_feature_quality_overview.png).

Parkinson and Garman–Klass volatility have Spearman correlations from approximately 0.985 to 0.995 across five instruments, with pairwise valid sample counts between 2,494 and 2,563. This supports descriptive redundancy review while preserving their distinct formulas. It does not establish predictive equivalence or which estimator should be retained. Source units are unspecified, so the plot does not assert a measurement identity relationship. See [Figure 3](../reports/figures/phase70/figure_03_volatility_comparison.png).

The within-series correlation panels use pairwise complete observations and show the valid pair count for each coefficient. Undefined correlations remain undefined. Dataset and instrument populations are kept separate. Correlation does not imply causal or predictive relationships. See [Figure 2](../reports/figures/phase70/figure_02_correlation_heatmaps.png).

## Temporal behavior

CPIAUCSL `macro_change_directional_balance_20` has 118 chronological rows: 86 valid values and 32 missing. The first and second equal-row halves contain 39 and 47 valid values, respectively. The observed standardized mean difference is approximately 2.99. No instability threshold was prespecified, so this remains a descriptive shift rather than an `UNSTABLE` classification. See [Figure 4](../reports/figures/phase70/figure_04_cpi_distribution_shift.png).

Rolling temporal summaries are computed from stored feature values in chronological order; they do not recompute feature values or introduce forward-looking operations. Each rolling window is labeled in rows, not assumed to represent a fixed calendar duration. The nine Figure 5 panels cover all 60 feature/instrument applicability pairs with 60-row windows and valid/missing counts; they keep each feature on its own registry-unit axis. See [all temporal panels](../reports/figures/phase70/) and the detailed rolling records in [`diagnostics.json`](../reports/figures/phase70/diagnostics.json).

Feature-family similarity is summarized from absolute Spearman correlations among eligible feature pairs computed within each source series. Dataset and instrument records remain separate; no Market/Macro/COT joins are used. Empty cells mean there was no within-series pair for those families. The matrix is a descriptive similarity view, not a causal or predictive graph. See [Figure 7](../reports/figures/phase70/figure_07_feature_family_diversity.png).

## Figure gallery

Each figure has PNG, SVG, and PDF exports under [`reports/figures/phase70/`](../reports/figures/phase70/). The machine-readable manifest records source paths and hashes, output hashes, methods, sample-size details, generation timestamps, code revision, and limitations. Analytical values are reproducible from the verified inputs; rendered file bytes can vary by rendering environment.

### Figure 1 — Feature coverage

![Feature coverage heatmap](../reports/figures/phase70/figure_01_coverage_heatmap.png)

Counts and valid percentages describe observed coverage in each dataset/instrument series; missing values are not imputed.

### Figure 2 — Within-series correlation

![Within-series feature correlation heatmaps](../reports/figures/phase70/figure_02_correlation_heatmaps.png)

Pairwise sample counts accompany Spearman correlations. Correlations do not establish causation, predictive usefulness, or point-in-time availability.

### Figure 3 — Volatility estimator comparison

![Parkinson and Garman–Klass volatility comparison](../reports/figures/phase70/figure_03_volatility_comparison.png)

The comparison is evidence of descriptive rank overlap across five market instruments. It does not establish predictive equivalence; the source registry does not state physical units.

### Figure 4 — CPIAUCSL chronological shift

![CPIAUCSL directional balance distribution shift](../reports/figures/phase70/figure_04_cpi_distribution_shift.png)

The chronological halves differ descriptively (valid n=39 and n=47); 32 of 118 rows are missing. The standardized mean difference is descriptive and is not tested against a post hoc threshold.

### Figure 5 — Temporal summaries

![Rolling descriptive feature summaries for XAUUSD](../reports/figures/phase70/figure_05_temporal_market_prices_XAUUSD.png)

Rolling summaries describe stored observations in trailing 60-row windows. The panel set includes Market instruments DX-Y.NYB, XAGUSD, XAUUSD, ^GSPC, and ^VIX; Macro series CPIAUCSL, DFF, and DFII10; and COT GOLD. [Open the DX-Y.NYB panel](../reports/figures/phase70/figure_05_temporal_market_prices_DX-Y.NYB.png), [XAGUSD](../reports/figures/phase70/figure_05_temporal_market_prices_XAGUSD.png), [^GSPC](../reports/figures/phase70/figure_05_temporal_market_prices_GSPC.png), [^VIX](../reports/figures/phase70/figure_05_temporal_market_prices_VIX.png), [CPIAUCSL](../reports/figures/phase70/figure_05_temporal_macro_indicators_CPIAUCSL.png), [DFF](../reports/figures/phase70/figure_05_temporal_macro_indicators_DFF.png), [DFII10](../reports/figures/phase70/figure_05_temporal_macro_indicators_DFII10.png), and [COT GOLD](../reports/figures/phase70/figure_05_temporal_cot_positioning_GOLD.png). The summaries do not prove stationarity or predictive stability.

### Figure 6 — Curated feature quality

![Feature quality disposition overview](../reports/figures/phase70/figure_06_feature_quality_overview.png)

Disposition counts reflect the descriptive research registry and are not machine-learning feature importance.

### Figure 7 — Feature-family diversity

![Feature family similarity heatmap](../reports/figures/phase70/figure_07_feature_family_diversity.png)

Cells summarize absolute within-series Spearman correlations between feature families where eligible pairs exist. Source groups remain separate; empty cells indicate no within-series pair evidence.

## Research eligibility matrix

| Gate | Phase 70 state | Evidence/limitation |
| --- | --- | --- |
| `ENGINEERING_VALID` | Supported by Phase 68/69 evidence for 16 features | Matrix/registry verification and recorded focused test evidence |
| `DESCRIPTIVE_ANALYZED` | Supported for the curated descriptive library | Phase 69 quality, redundancy, temporal, and robustness evidence plus Phase 70 figures |
| `PIT_VERIFIED` | Not established | Historical release/availability clocks are missing or unverified |
| `MODEL_ELIGIBLE` | Not established | No prediction-time authorization and temporal evaluation contract was established here |
| `MODEL_VALIDATED` | Not established | No eligible predictive evaluation was run |

## Limitations

- Historical observations and stored values are descriptive; they do not demonstrate prediction-time availability.
- No cross-source PIT joins were performed.
- Owner data-use attestation is not independently verified against provider or vendor terms.
- Macro/COT row dates are not proven release or first-availability timestamps.
- The temporal splits and rolling windows are descriptive and do not establish stationarity.
- High correlation does not establish causal connection or predictive redundancy.
- No target, forecasting model, statistical significance claim, or alpha claim was produced.

## Conclusions and next eligible research actions

The reusable reader and figure pipeline make the current historical descriptive library easier to inspect without changing the eligibility status of its features. The volatility pair merits a deliberate library-choice decision if a more compact descriptive set is desired. The CPIAUCSL directional-balance shift merits review with longer chronological coverage and a prespecified stability protocol before any stability classification.

Before prediction-time research, establish source-specific publication/availability clocks and rights evidence. Then define a target, horizon, point-in-time construction rules, temporal holdout protocol, and model-eligibility authorization. Until those conditions are evidenced, all Phase 70 outputs remain `HISTORICAL_DESCRIPTIVE_ONLY`.

## Reproduction

From the repository root:

```sh
PYTHONPATH=src ./.venv/bin/python reports/figures/phase70/build_diagnostics.py
PYTHONPATH=src ./.venv/bin/python reports/figures/phase70/generate_figures.py
PYTHONPATH=src ./.venv/bin/python -m pytest tests/eda/test_feature_matrix_builder.py -q
```

The matrix API is `quant.eda.features.matrix_builder.build_feature_matrix`. It verifies the snapshot by default and reads exactly one of the three dataset matrices per call.

Example: select the XAUUSD volatility family over a date interval, retaining the curated quality disposition filter:

```python
from quant.eda.features.matrix_builder import build_feature_matrix

xau_volatility = build_feature_matrix(
    dataset="market_prices",
    instruments="XAUUSD",
    feature_families="volatility",
    start_date="2020-01-01",
    end_date="2020-12-31",
)
```

The returned DataFrame keeps missing feature values as `NaN`; its metadata marks it historical descriptive only and does not grant PIT or model eligibility.
