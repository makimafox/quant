# Phase 77 — Raw Dependence and Snapshot Evolution

**Decision:** `RAW_DEPENDENCE_ESTABLISHED`  
**Additional supported result:** `CONSTRUCTION_EFFECTS_SUPPORTED`  
**Research status:** `HISTORICAL_DESCRIPTIVE_ONLY`

## Research question

This phase measures serial dependence in raw OHLC-derived inputs and the persistence of existing rolling features. It asks how much feature persistence can be described by rolling construction and how much is associated with temporal structure in the inputs. It does not assign unique causal percentages or interpret dependence as predictive alpha.

## Data and snapshot boundaries

The Phase 76/75 frozen baseline is warehouse snapshot `783:783:`. Its verified source fingerprint is `2c542148781c1166988611a8ec85858ca7fe6910048c1c5c0afddca16680efc9`. The frozen artifact is an engineered feature matrix and does not contain its raw OHLC source rows. This phase records `FROZEN_RAW_SOURCE_UNAVAILABLE`; no approximation or current-row substitution was made.

The separate current cohort is `public.market_prices` at snapshot `787:787:`. Worker A and the empirical replay each used `REPEATABLE READ READ ONLY`, observed `transaction_read_only=on`, 12,706 rows across five instruments, and independently reproduced fingerprint `fa84bb9e1c77d22d0e0048f1cfc9e9c126df25f5e2e44c3a385a81186851089c` before calculating estimates. The cohort spans 2016-11-06 through 2026-11-05. It has no duplicate instrument/date keys, missing required/provenance fields, or computed OHLC-invalid rows. The raw rows were not persisted; snapshot identity, full-input fingerprint, ordered per-instrument row hashes, and coverage are recorded in the cohort manifest. The replay script refuses analysis unless the fresh read matches the cohort snapshot ID, row count, and fingerprint.

The verified frozen and current evidence have matching per-instrument row counts and date bounds, using the frozen feature-matrix index as an explicitly qualified coverage proxy. Their full-source fingerprints differ. The comparison granularity is `SOURCE_AGGREGATE`; without archived raw row sets, the evidence cannot identify exact additions, corrections, or removals. The Phase 76 live check and Phase 77 cohort both report snapshot `787:787:` and the same current fingerprint.

## Registered method

The frozen protocol is [research_protocol.json](../research/quant/phase77/research_protocol.json). All estimates are within instrument; there is no pooling or significance testing. Registered source-row lags are 1, 5, 20, 21, 40, and 42. Missing source positions are retained and missing values are not bridged. Raw transforms are close log return, absolute and squared log return, `log(high/low)`, and `(high-low)/close`. Existing feature builders produce realized volatility, Parkinson volatility, Garman–Klass volatility, log-range autocorrelation, price-path efficiency, and directional balance. Raw/feature comparisons use the same verified rows and endpoints.

Non-overlap sampling uses each feature's `required_history` (20 or 21 source rows), tests every offset, and retains exact source spacing. Dependence-aware uncertainty uses 300 circular moving-block resamples at block sizes 20, 40, and 80 when support thresholds are met. These are sensitivity intervals conditional on the observed sequence, not guaranteed coverage under nonstationarity. The raw-return extreme sensitivity winsorizes at the empirical 1st/99th percentiles and is reported as a changed estimand, not a correction.

## Findings

Across the five individual instruments, lag-one raw log-return ACF estimates ranged from `-0.144` to `0.016`. Absolute-return ACF ranged from `0.135` to `0.371`, squared-return ACF from `0.099` to `0.452`, and raw log-range ACF from `0.399` to `0.715`. These direct estimates establish descriptive raw temporal structure in volatility/range transforms, with substantial instrument variation. The return-level ACFs were small and included negative estimates.

The six existing rolling feature families had lag-one ACF estimates from `0.764` to `0.995`. Adjacent feature-change ACFs ranged from `-0.188` to `0.518`. Across required-history non-overlap offsets, adjacent sampled feature outputs ranged from `-0.286` to `0.767`; dependence remained positive in several instrument/feature combinations. This pattern supports mechanical construction effects while showing that removing shared source rows does not make sampled feature outputs independent. A nonlinear feature's observed ACF is not a measure of the share caused by overlap. Lower feature-change autocorrelation does not imply independent information.

Raw and feature estimates are comparisons of different mathematical transforms, even when endpoints and row lags match. First differences and non-overlapping samples were not treated as independent information. Chronological-half estimates and block-length sensitivity varied by series. No p-values, predictive targets, models, or profitability measures were computed.

## Registry compatibility

The exporter correctly reported feature registry version `1.5.0`, which includes the `close_location_value` catalog entry. One test still hard-coded `1.4.0` for a newly exported contract. The test now compares against `FEATURE_REGISTRY_VERSION` and retains checks that the manifest and contract versions and catalog hashes agree. Historical dataset contract versions `1.4.0` and `1.5.0` remain supported by the loader. This was an outdated test expectation, not an exporter downgrade or a missing migration.

## Decision and limits

Raw dependence is directly characterized and rolling overlap is supported as a construction effect. Their relative causal contributions, nonlinear transformation effects, volatility clustering, and regime contributions remain unidentified. The two warehouse snapshots cannot be reconciled at row level. Provider terms are owner-attested but not independently verified; observation labels do not prove historical publication or point-in-time availability.

No new feature is scientifically justified by this descriptive phase. Model research remains ineligible, and no predictive validity or historical PIT backtest is claimed.

## Reproduction and artifacts

Run the registered raw/feature analysis, which revalidates the cohort before calculating:

```bash
.venv/bin/python research/quant/phase77/analyze_raw_dependence.py
```

Generate figure exports from the verified summary artifacts:

```bash
.venv/bin/python research/quant/phase77/generate_figures.py
```

The figure manifest at [figure_manifest.json](../reports/figures/phase77/figure_manifest.json) records source/output hashes, figure type, sample scope, configuration, code revision, interpretation, and limitations for seven families in PNG, SVG, and PDF. The overlap figure is `PROTOCOL`; it contains no attribution percentages. PNG exports were checked at 300 DPI, all 21 output hashes matched the manifest, and rendered exports were visually inspected.

Focused Phase 77, dataset-contract, registry, and temporal-diagnostics tests pass (`63 passed, 4 subtests`). The full EDA suite passes (`777 passed, 50 subtests`, with 45 existing warnings). The independent review is recorded in [independent_audit.json](../research/quant/phase77/independent_audit.json).

Key artifacts: [raw source inventory](../research/quant/phase77/raw_source_inventory.json), [quality](../research/quant/phase77/raw_data_quality.json), [cohort manifest](../research/quant/phase77/raw_cohort_manifest.json), [snapshot evolution](../research/quant/phase77/snapshot_evolution.json), [raw dependence](../research/quant/phase77/raw_dependence_analysis.json), [raw/feature relationships](../research/quant/phase77/raw_feature_relationships.json), [uncertainty](../research/quant/phase77/statistical_uncertainty.json), [registry review](../research/quant/phase77/registry_compatibility_review.json), and [research decisions](../research/quant/phase77/research_decisions.json).

