# Phase 76 — Overlap Bias and Feature Innovation

**Status:** `MIXED_OR_INCONCLUSIVE`  
**Evidence class:** `HISTORICAL_DESCRIPTIVE_ONLY`  
**Feature engineering:** No new feature justified or registered  
**Predictive validation:** Not performed; no predictive eligibility established

## Research question and scope

Phase 76 asked how much temporal dependence in the existing feature library is mechanically compatible with overlapping windows, what dependence remains in offset-sampled disjoint-window outputs, and how first differences change descriptive dependence and redundancy. It does not estimate predictive value.

The analysis used the Phase 75 authorized feature artifacts for database snapshot `783:783:`. All eight registered 20-input rolling features were included: six market features and two macro features; COT dynamics are not 20-observation rolling windows. The 16 source inputs listed in the Phase 75 reproducibility manifest and the recorded analysis artifact hashes were checked before the work; all matched. The matrix CSV hashes were rechecked by each worker. No cross-source joins, targets, models, Airflow runs, or warehouse writes were made. One read-only current-source fingerprint query was run solely to check input continuity; its observations were excluded because they did not match the frozen snapshot.

A read-only check of current market source rows was used only to assess whether they could stand in for missing raw inputs. The current transaction was `787:787:` and its source fingerprint did not match the Phase 75 market fingerprint (`fa84bb…` vs `2c5421…`). Those current rows were excluded from analysis. The Phase 75 matrices retain engineered feature values and lineage hashes, but not raw OHLC values; therefore underlying return/range ACFs for snapshot 783 are unavailable. This leaves the mechanical-overlap versus underlying-input decomposition unresolved.

## Frozen protocol

The configuration is recorded in [hypothesis_registry.json](../research/quant/phase76/hypothesis_registry.json). Analyses preserve original source-row positions and missing values; correlations use only finite pairs at the exact registered row lag. Instrument and source series remain separate.

The registry’s `required_history` determines each raw source-window span and the full set of endpoint offsets. Range estimators use 20 OHLC rows; 20-return features require 21 close rows. For `realized_volatility_20`, 20 adjacent outputs share 19 of 20 return inputs and 20 of 21 close rows. Offset samples use a 21-row stride and all 21 alignments, yielding disjoint close-row windows. This changes elapsed horizon and sharply reduces coverage; it does not assert statistical independence. Overlapping ACFs are reported at source-row lags 1, 5, 20, 21, 40, and 42, including the stride-matched lag 21. First differences are calculated only for adjacent finite observations; relative changes mask denominators at or below `max(1e-12, 1e-8 × median(abs(level)))`.

The `(W-1)/W = 0.95` value is shown only as the theoretical adjacent correlation for an equal-weight rolling mean of IID finite-variance inputs. It is not used as a benchmark for nonlinear volatility estimators or dependent market inputs.

## Findings

### Overlapping and disjoint-window dependence

For `realized_volatility_20`, lag-1 ACFs ranged from **0.976 to 0.993** across five instruments. At the matched 21-row source span, overlapping ACF ranged from **0.109 to 0.602**. The median across instruments of the 21 offset-specific disjoint-close-window ACF medians was **0.533**, with instrument medians spanning **0.116 to 0.615**. Each offset yields about 117–121 ACF pairs, compared with 2,472–2,541 pairs at lag 21; alignments are not independent replications.

This is consistent with strong adjacent-window dependence and with remaining descriptive temporal association after disjoint-window sampling. It does not identify how much of either estimate is due to overlap, input persistence, regime changes, or other mechanisms. In particular, the difference from 0.95 has no interpretation as “true market persistence.” The underlying OHLC input series could not be recovered at the matching Phase 75 fingerprint, so input-level ACF comparison is explicitly unavailable.

The pattern varies by instrument: for `^VIX`, realized-volatility lag-21 ACF was about 0.109 and the disjoint-window offset median about 0.116, while other instruments had materially higher values. The 20-OHLC-row Parkinson and Garman–Klass estimators also had lag-1 ACFs above 0.985; at their matched 20-row span their ACFs ranged about 0.220–0.675 and 0.242–0.675, respectively. Directional-balance and path-efficiency features were less persistent at their 21-row source span (ranges about −0.025–0.041 and −0.137–0.043). Macro 20-change rolling features were analyzed separately by series and also showed heterogeneous matched-span and offset estimates; native frequencies were not pooled. Per-instrument and per-series results for all eight rolling features, source lags, offset coverage, missingness, formulas, and chronological halves are in [overlap_analysis.json](../research/quant/phase76/overlap_analysis.json).

### Feature levels and changes

The 20-row realized-volatility level lag-1 ACF ranged from **0.976 to 0.993** across the five market instruments, while first-difference lag-1 ACF ranged from about **0.044 to 0.218**. Macro 20-row change-volatility level ACF ranged from **0.948 to 0.993** across CPIAUCSL, DFF, and DFII10; the first-difference values ranged from **0.005 to 0.380**. GOLD net-position-share ACF was **0.964** at level and **0.148** for its first difference.

Differences and relative changes preserve distinct descriptive behavior and alter within-family rank redundancy, but reduced persistence does not prove greater independent information or predictive value. No transform was added to the production registry. Full per-series counts, missingness, level/change/relative-change ACF, and pairwise Spearman summaries are in [feature_innovation.json](../research/quant/phase76/feature_innovation.json).

### Dependence-aware uncertainty and sensitivity

The independent validation reports within-instrument ACFs, chronological halves, 1st/99th percentile winsorization sensitivity, rough truncated-Bartlett effective-sample-size heuristics, and 300-replicate circular moving-block bootstrap percentile intervals at block lengths 20, 40, and 80 for selected series. Bootstrap intervals changed with block length. They are conditional resampling sensitivity summaries, not IID intervals or significance tests; validity depends on approximate local stationarity/mixing and they do not remove overlap. Sparse macro/COT histories show especially wide or unstable intervals.

See [dependence_validation.json](../research/quant/phase76/dependence_validation.json) for the assumptions and per-series results. No p-values, retrospective thresholds, or pooled unrelated-instrument estimates are reported.

## Figures

All seven required figure families are in [figure_manifest.json](../reports/figures/phase76/figure_manifest.json). Each current export has PNG (300 DPI), SVG, and PDF files, SHA-256 hashes, source paths and hashes, scope, configuration, sample size where applicable, interpretation, limitations, and supersession links. Earlier exports were retained and versioned. The overlap diagram is explicitly marked as protocol-only and distinguishes return inputs from the 21 raw close rows. The ACF comparison includes pair counts and a lag-1 block-length interval envelope; remaining figure families use verified descriptive observations.

The exports were visually inspected for clipping, scale interpretation, and label overlap. The finding summary layout was corrected after inspection. The ACF comparison distinguishes row lags and labels the 21-row-spaced disjoint-close-window sequence; its conceptual 0.95 line is explicitly limited to the IID equal-weight moving-mean case.

## Reproducibility and implementation

Three worker scripts reproduce their separate analyses: `worker_overlap.py`, `worker_innovation.py`, and `worker_dependence.py`. `generate_figures.py` verifies Phase 75 source hashes before writing exports and preserves prior files by allocating a versioned basename. Shared row-preserving helpers for exact-lag ACF, offset alignment, first differences, relative changes, SHA-256 verification, and export versioning are in `src/quant/eda/features/temporal_diagnostics.py`.

The diagnostics have focused software tests in `tests/eda/test_temporal_diagnostics.py`. These tests use synthetic arrays only for software verification; no synthetic observations enter empirical findings. The focused Phase 76 and related regression set passed (64 tests in 4.11 seconds). The final full `tests/eda` run completed with 768 passed, 1 unrelated failure, 50 subtests passed, and 45 warnings in 60.57 seconds: `tests/eda/test_dataset_model.py::DatasetModelContractTests::test_export_hashes_and_demo_warning` expects feature-registry version 1.4.0 while current code returns 1.5.0. That registry/test mismatch predates Phase 76 and was not changed. Full commands, source/output hashes, and status are recorded in [reproducibility_manifest.json](../research/quant/phase76/reproducibility_manifest.json).

## Research decision and limitations

**Decision:** `MIXED_OR_INCONCLUSIVE` — overlapping windows plausibly contribute materially to the very high adjacent ACFs; offset-sampled disjoint outputs retain association, but missing same-snapshot raw inputs and dependence in the resulting sequences prevent unique attribution. This is not evidence of predictive alpha.

**Independent audit:** the first audit correctly identified a lookback-versus-raw-row alignment defect. The final analysis now uses `required_history` for each feature, includes all eight registered 20-input rolling market/macro features, and matches the lag to each raw source-row span. The final independent audit returned `PASS_WITH_LIMITATIONS` with no material correctness findings.

Unresolved limitations include: missing source OHLC at the exact frozen source fingerprint; provider terms not independently verified; historical PIT/first-availability unknown; irregular market row spacing; small and heterogeneous macro/COT histories; dependence-sensitive bootstrap assumptions; and no inferential correction across the exploratory feature/lags family.
