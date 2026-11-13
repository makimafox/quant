# Phase 75 — Quantitative Research and Leakage-Aware Experimentation

**Generated:** 2026-11-13 UTC  
**Decision:** `PARTIALLY_BLOCKED`  
**Completed track:** Track A, descriptive quantitative research  
**Empirical predictive research:** blocked by existing operation-specific evidence

## Scope and evidence

Research used the existing feature matrix bundle for snapshot `783:783:` under `research/features/matrices/2026-11-13_snapshot_783/`. It did not query or modify the warehouse, join market/macro/COT sources, construct targets, or fit models. The current owner-attested authorization supports descriptive statistics and reproducibility analysis on the existing internal records. It does not independently verify provider terms. All matrices are marked `HISTORICAL_DESCRIPTIVE_ONLY`; historical first availability is unknown.

Analysis covered 12,706 market rows across five instruments (2016-11-06 to 2026-11-05), 6,380 macro rows across CPIAUCSL, DFF, and DFII10, and 522 weekly GOLD COT report rows (2016-11-08 to 2026-11-03). Features were already engineered in the frozen matrix. No observations or features were fabricated.

## Findings

### Market temporal structure

- The 20-row realized, Parkinson, and Garman–Klass volatility features have very high lag-one autocorrelation (roughly 0.986–0.992 across instrument medians). Their lag-20 values remain material. Each trailing window shares 19 of 20 rows with its neighbor, so this persistence is substantially compatible with mechanical overlap and is not evidence of independent regime duration.
- Path efficiency and directional balance also persist at lag one and weaken at longer lags. Single-row candle body, close-location, and open-to-prior-close features show little lag-one persistence.
- Same-row market volatility estimators are highly redundant (e.g. Pearson correlation of Parkinson and realized volatility about 0.976 in the pooled feature rows). OHLC bar summaries do not support true market microstructure claims.

The marginal market candle-body distributions are close to symmetric in the pooled snapshot: candle-body fraction 1st/99th percentiles are about -0.933/0.945, and close-location-value percentiles are about -0.990/0.991. These pooled quantiles do not rule out instrument-specific asymmetry.

### Macro and COT temporal structure

- Macro native-change behavior differs by source series: lag-one Spearman rho is about 0.487 for CPIAUCSL (n=115), -0.048 for DFF (n=3,652), and 0.007 for DFII10 (n=2,388). Frequencies, units, and usable histories differ, so the series are not directly comparable.
- Macro 20-row direction and volatility summaries show high lag-one rank correlation (about 0.891–0.985 where sufficient observations exist). The rolling windows overlap by 19 observations, making much of this persistence mechanical.
- COT net-position share and spread-composition share are persistent across weekly stored report rows (lag-one Spearman rho about 0.957 and 0.823). Net-position change is less persistent (rho about 0.183; nonzero sign agreement 0.546). Report dates do not identify publication times, so these results describe stored report sequences only.
- Existing pairwise diagnostics show distinct transforms as well as redundancy: COT level share and spread composition correlate moderately, while adjacent-report change is weakly associated with either. Market volatility estimators cluster strongly; candle body fraction and close-location value overlap strongly. These are descriptive associations, not proof of predictive complementarity.

### Conditional distributions

- In market rows, close-location-value median is about 0.076, 0.068, and 0.031 across low, middle, and high realized-volatility thirds, respectively, after forming tertiles within each market instrument and taking the median of instrument-specific medians (five instruments; pooled row counts 4,203, 4,201, and 4,202). These are descriptive distribution summaries, with substantial within-group spread.
- Macro directional-balance distributions are shown separately for CPIAUCSL (n=86), DFF (n=3,633), and DFII10 (n=719). Within each series, conditioning groups distinguish zero (when observed) from lower/higher nonzero change-volatility values split at that series’ median. CPI has 43 observations per nonzero group and no paired zero-volatility rows; DFF has many zero-volatility rows; DFII10 has 719 paired observations and no paired zero-volatility rows. This is descriptive and sensitive to the stored/held observation structure.
- COT net-position-share median is about 0.367, 0.407, and 0.403 in low, middle, and high adjacent-report net-position-change thirds (n=174, 173, 174). This does not establish a trading or forecasting relationship.

No p-values or confidence intervals are reported. Serial dependence, feature-window overlap, uneven histories, retrospective hypothesis selection, and multiple comparisons limit interpretation. No causal, alpha, or predictive conclusion follows.

## Hypotheses and feature decisions

The hypothesis registry records market temporal persistence and same-row volatility association, macro/COT within-source temporal structure, and complementarity questions drawn from existing redundancy/stability evidence. A within-instrument Spearman heatmap shows the market volatility-estimator cluster, close-location/body overlap, macro acceleration/native-change overlap, and less overlap among COT position level, change, and composition features; these remain descriptive relationships. Results are exploratory descriptive estimates; null interpretations and caveats are retained in the JSON artifacts. Existing evidence does not justify another engineered feature. No feature count target was used.

## Predictive eligibility decision

Predictive target construction, model training, model evaluation, and exploratory ML remain blocked. Phase 73 records target construction and model operations as unverified/blocked because the registered owner attestation only covers descriptive/feature/reproducibility operations, source/vendor rights are not independently verified, historical point-in-time timing is unknown, and existing historical test intervals are exposed. Phase 74 retains those operation-specific restrictions. No empirical target was constructed, no model was fit or scored, and no gate was weakened. Prospective validation was not initiated because the required future timing and rights evidence is not present.

## Figures and reproducibility

Temporal dependence, within-instrument/series conditional distributions, feature-complementarity heatmaps, and hypothesis outcome summaries are exported as PNG (300 DPI), SVG, and PDF under `reports/figures/phase75/`. The accepted v5 conditional distributions form volatility tertiles within each market instrument, keep CPIAUCSL, DFF, and DFII10 in separate panels, and condition within source-native series. Temporal-dependence outputs preserve source-row positions when computing lagged correlations. Earlier exploratory figure versions are retained and explicitly marked superseded in the figure manifest; they are not the accepted result. PNGs were visually inspected for clipping, overlap, legibility, and scale.

The latest feature-diversity heatmap is `2026-11-13_phase75_feature_complementarity_v2` and the hypothesis summary is `2026-11-13_phase75_research_hypothesis_outcome_summary_v2`. Machine-readable analyses, source hashes, code hashes, output hashes, configuration, and decisions are recorded in `research/quant/phase75/`. Re-run commands are in `reproducibility_manifest.json`; the market analysis implementation was copied from its successful temporary run into the phase directory. Figure generation uses the checked-in script `generate_figures.py` and the `.venv` Python environment with pandas and matplotlib.

## Verification

Relevant existing regression tests passed: **66 passed** across market/volatility/COT/macro feature formulas and windows, feature matrix contracts and diagnostics, Phase 73 evidence, Phase 74 governance/research-mode enforcement, and figure contracts. A separate integrity audit confirms figure-manifest output hashes and matrix input hashes against the frozen snapshot.

## Final outcome

`PARTIALLY_BLOCKED` — substantive descriptive analysis completed; predictive work correctly remains blocked. No new feature was justified. Strong rolling-feature persistence is observed, but overlap explains a substantial part of it. Distinct descriptive structure exists across sources, while predictive information gain remains untested and unauthorized under current evidence.
