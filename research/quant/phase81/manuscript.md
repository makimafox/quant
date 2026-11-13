# Descriptive Information and Readiness Limits in Heterogeneous Financial Time Series

## Abstract

This study asks what reproducible descriptive information can be extracted from heterogeneous financial time-series observations through systematic feature engineering, and what remains unresolved before those representations can support predictive modeling. We synthesize audited internal analyses of market OHLCV observations, macroeconomic indicators, and weekly Commitments of Traders (COT) positioning, preserving each analysis's source snapshot and frequency. In the Phase 80 read-only warehouse snapshot `787:787:`, market data comprise 12,706 rows across five instruments, macro data 6,380 rows across three series, and GOLD COT data 522 weekly reports. A 20-observation price directional-balance feature had Pearson correlations with path efficiency below the registered descriptive redundancy threshold of 0.90 for all five market instruments (range −0.137 to 0.421), indicating non-duplication under this screen, not statistical independence or predictive value. At exact shared date endpoints, XAUUSD and XAGUSD returns were strongly associated (r = 0.797; n = 1,989). Macro change dependence differed by series and cadence; COT spread share was persistent (lag-one r = 0.814; n = 521). Rolling-window overlap, source dependence, missingness, parameter sensitivity, uncertain historical availability, and incomplete source-use permissions constrain interpretation. The Phase 79 model pipeline was verified only on synthetic fixtures. No authorized empirical target was constructed and no empirical model was fitted or evaluated. The findings support an internally reproducible descriptive research submission with limitations; external sharing rights remain unverified.

## 1. Introduction

Financial feature engineering transforms observed prices, economic releases, and positioning reports into numerical representations for analysis. A feature can be computed correctly yet be redundant with another feature, sensitive to a lookback choice, persist because adjacent windows share inputs, or be unavailable at the time a historical prediction would have been made. These properties must be separated from predictive performance.

The research program reported here evaluated descriptive feature construction and evidence quality across market, macroeconomic, and COT data. The emphasis is on reproducible information in observed records: what the transformations measure, how their behavior depends on source structure, and why the current evidence does not yet establish predictive readiness. The work does not claim an investment effect, causal relationship, or forecasting advantage.

The final descriptive analysis was conducted against a repeatable-read, read-only warehouse snapshot. Earlier phases used distinct frozen snapshots and analytic scopes. Their results are cited only for the question they directly support; they are not pooled as though all phases shared one dataset. The principal Phase 80 cohort matches the registered Phase 77 market source fingerprint, while the catalog inventory fingerprints five relations in the same Phase 80 transaction [Phase 80 submission report](../phase80/submission_report.md); [snapshot manifest](../phase80/snapshot_manifest.json).

## 2. Research Questions

The study addresses four questions:

1. Do the registered market, macro, and COT transformations produce valid, interpretable descriptive summaries of their respective source observations?
2. How much distinct descriptive information does price directional balance contain relative to path efficiency and realized volatility, and how sensitive is this relationship to window length?
3. How do temporal dependence and missingness differ across raw market observations, overlapping market features, macro series at different native frequencies, and weekly COT reports?
4. Which evidence, data-availability controls, and permissions are still missing before empirical predictive evaluation is justified?

The Phase 80 market nonredundancy rule was specified as an absolute Pearson correlation below 0.90 between 20-row directional balance and path efficiency in at least four of five instruments. This is a screening threshold, not a hypothesis-test significance level. Window lengths 10 and 40 were sensitivity analyses. The XAUUSD/XAGUSD question concerns contemporaneous correlation at exact common date endpoints. Macro and COT questions are descriptive and series-specific. These analyses do not establish causality or prediction.

## 3. Related Work

This manuscript does not claim a complete literature review. The available project evidence consists of repository documentation, feature definitions, analysis protocols, data manifests, and audited result artifacts. No external scholarly bibliography was independently verified for this phase; accordingly, no external literature claims or citations are introduced here. The manuscript's methodological framing is limited to the documented study design: rolling transformations, correlation-based redundancy screening, chronological segmentation, and block-resampling sensitivity analyses. A journal- or conference-specific literature review remains necessary before external submission.

## 4. Dataset Description

### 4.1 Phase 80 warehouse cohort

The connected `quant_warehouse` catalog contained five research-relevant relations, inventoried in a single read-only repeatable-read transaction with snapshot identifier `787:787:`. Table 1 summarizes the relation-level coverage recorded in the Phase 80 report and coverage artifacts.

| Relation | Rows | Recorded coverage | Use in this study |
|---|---:|---|---|
| `public.market_prices` | 12,706 | 2016-11-06 to 2026-11-05; five date-indexed instruments | Descriptive OHLCV and market-return analyses |
| `public.macro_indicators` | 6,380 | 2016-11-05 to 2026-11-05; CPIAUCSL, DFF, DFII10 | Native-frequency descriptive changes |
| `public.cot_positioning` | 522 | 2016-11-08 to 2026-11-03; weekly GOLD reports | COT composition and temporal description |
| `public.quant_daily_features` | 2,068 | 2016-11-07 to 2026-11-05 | Inventoried; excluded from new feature/model analysis because of mixed-source lineage and permission/PIT gaps |
| `public.view_gold_eda_daily` | 2,068 | 2016-11-07 to 2026-11-05 | Inventoried; duplicate projection, not an independent dataset |

Market instrument row counts were DX-Y.NYB 2,514, XAGUSD 2,582, XAUUSD 2,582, ^GSPC 2,513, and ^VIX 2,515. Market source labels identify TradingView/OANDA for the two metals and yfinance for the other symbols; exact upstream provider identities for yfinance-labeled observations were not established. Macro observations are FRED-labeled and COT observations CFTC-labeled, but source/vendor terms and exact source program identity were not independently verified. The inventory covers the connected database only, not every potentially available data system.

The market feature analyses use date-indexed OHLCV records. Macro series have differing native frequencies: CPIAUCSL is monthly, while DFF and DFII10 are daily/date-indexed in the stored table. COT observations are weekly report rows. Their observation dates do not, by themselves, establish release time, publication time, or historical availability to a market participant. No macro-market or COT-market composite features were constructed.

### 4.2 Snapshot boundaries

Phase 80 market results use snapshot `787:787:` and 12,706 market rows. The market cohort fingerprint is `fa84bb9e1c77d22d0e0048f1cfc9e9c126df25f5e2e44c3a385a81186851089c`, matching the Phase 77 registered source fingerprint. Phase 80's five-relation inventory includes individual relation fingerprints, separately recorded in `warehouse_inventory.json`. Earlier Phase 75/76 analyses and feature matrices used an older snapshot (`783:783:`); their results are historical evidence and are not numerically merged with the Phase 80 cohort. Phase 77 analyses provide raw-dependence evidence for their explicitly recorded cohort, and Phase 80 repeats selected descriptive analyses using the fingerprint-matched current cohort. Snapshot IDs and fingerprints are not interchangeable with a guarantee that frozen row-level source data can be replayed: source rows were not persisted.

## 5. Feature Engineering Methodology

All transformations use native ordered observations within their own series or instrument. For a positive close series, the adjacent-native-row log return is

\[
r_t=\log(C_t/C_{t-1}).
\]

For a window of W returns, price directional balance is

\[
D_{t,W}=\frac{1}{W}\sum_{j=0}^{W-1}\operatorname{sign}(r_{t-j}),
\]

where zero returns contribute zero. A complete window is required; missing dependencies propagate to a missing feature value. Price path efficiency is

\[
E_{t,W}=\frac{|\log(C_t/C_{t-W})|}{\sum_{j=0}^{W-1}|r_{t-j}|},
\]

with a zero-length path undefined. The Phase 80 comparator for realized volatility is

\[
RV_{t,20}=\sqrt{\sum_{j=0}^{19}r_{t-j}^{2}}.
\]

The COT spread-composition share is

\[
S_t=\frac{\text{noncommercial spread}_t}{\text{noncommercial long}_t+\text{noncommercial short}_t+\text{noncommercial spread}_t}.
\]

For macro series, native changes are adjacent-observation differences for DFF and DFII10, and adjacent-month percentage changes for CPIAUCSL. Macro directional balance is a rolling mean of signs of native changes; macro volatility is the population standard deviation of native changes over the selected window. Windows 10, 20, and 40 denote native observations, not a common calendar duration. Therefore a 20-row macro window spans different elapsed times across series and cannot be interpreted as a synchronized market horizon.

Formula checks compared independent calculations with registered feature implementations. In Phase 80, direct rolling-sign calculations matched the market directional-balance implementation across five instruments and windows 10, 20, and 40 within tolerance (10^{-12}), with maximum absolute difference zero. Macro direct checks covered nine series/window combinations at the same tolerance with identical missing masks. The direct COT ratio check matched all 522 finite values exactly, with identical missingness. These checks establish implementation consistency on the analyzed records, classified as `SOFTWARE_VERIFICATION`; they do not establish historical availability or predictive validity [Phase 80 submission report](../phase80/submission_report.md); [Phase 80 readiness record](../phase80/submission_readiness.json).

## 6. Statistical Research Methodology

Pairwise associations are Pearson correlations computed on exact pairwise finite observations; each reported result includes the pair count. Market pair returns were formed from each instrument's own adjacent native rows, then matched at exact common `trade_date` endpoints. No forward filling, pooled instruments, or cross-snapshot joins were used.

For selected dependence-sensitive estimates, uncertainty was summarized with circular moving-block percentile resampling using 300 replicates. Phase 80 tested market block lengths of 20, 40, and 80 rows; macro blocks were scaled to native cadence (20/40/80 rows for daily series and 2/4/8 months for CPI); COT blocks were 4/8/16 weekly report rows. These intervals are conditional sensitivity summaries, not guaranteed confidence-interval coverage under nonstationarity. No p-values or formal significance decisions were used. Chronological halves are descriptive checks, not independent replications.

Rolling windows share underlying observations. Adjacent feature rows can therefore be dependent by construction even when raw inputs show weaker temporal dependence. Any interpretation of feature autocorrelation must consider both this mechanical overlap and dependence already present in source observations. The raw dependence analysis in Phase 77 directly examined raw returns, squared returns, ranges, and their transformations, while Phase 76 examined overlap and feature innovation under its recorded cohort [Phase 76 overlap analysis](../phase76/overlap_analysis.json); [Phase 77 raw dependence analysis](../phase77/raw_dependence_analysis.json); [Phase 77 uncertainty artifact](../phase77/statistical_uncertainty.json).

## 7. Results

### 7.1 Market feature validity, redundancy, and persistence

At window 20, the number of directional-balance/path-efficiency pairs ranged from 2,493 to 2,562, depending on instrument and missingness. The Phase 80 Pearson correlations were DX-Y.NYB 0.103 (n=2,494), XAGUSD 0.071 (n=2,562), XAUUSD 0.253 (n=2,562), ^GSPC 0.421 (n=2,493), and ^VIX −0.137 (n=2,495). All five absolute values are below the predeclared 0.90 screen, supporting descriptive nonredundancy under that rule. Balance/realized-volatility correlations were −0.084, 0.113, 0.031, −0.317, and 0.144 in the same instrument order. Thus the feature is not uniformly orthogonal to other price summaries; the largest absolute balance/RV association was for ^GSPC.

Directional balance lag-one autocorrelation at window 20 ranged from 0.931 to 0.948 across instruments. Similar first/second-half values and persistent adjacent feature rows are consistent with substantial shared-window input. Window sensitivity was instrument-dependent: balance/path-efficiency correlations at windows 10, 20, and 40 were (0.096, 0.103, 0.122) for DX-Y.NYB; (0.012, 0.071, 0.280) for XAGUSD; (0.153, 0.253, 0.353) for XAUUSD; (0.358, 0.421, 0.468) for ^GSPC; and (−0.141, −0.137, 0.009) for ^VIX. The descriptive distinction is therefore parameter-dependent, particularly for the two metals, even though every reported window-20 pair meets the specified screen.

Earlier complementarity analysis found a highly redundant descriptive cluster among realized, Parkinson, and Garman–Klass volatility estimators and strong overlap between candle-body fraction and close-location value. For example, the earlier XAUUSD diagnostics reported Pearson r = 0.995 between Parkinson and Garman–Klass volatility (n = 2,563) and r = 0.858 between body fraction and close-location value (n = 2,582). Those Phase 75 results belong to that phase's stated matrix and are evidence that different feature families can encode related geometry, not estimates to be combined with Phase 80 estimates [Phase 75 complementarity artifact](../phase75/feature_complementarity.json).

### 7.2 Same-date market co-movement

Among ten exact-date market return pairs, XAUUSD and XAGUSD had Pearson r = 0.797 (n = 1,989). The Phase 80 report gives block-resampling sensitivity envelopes of approximately [0.755, 0.834] across 20/40/80-row blocks. ^GSPC and ^VIX returns had r = −0.730 (n = 1,988), and an approximate block-sensitivity envelope [−0.798, −0.677]. Other instrument pairs were materially weaker. These are contemporaneous associations on common date labels; because historical bar completion and availability times are not established, they do not imply a synchronized information set, causal relation, or forecasting result [Phase 80 descriptive results](../phase80/descriptive_results_v3.json).

### 7.3 Macro native-frequency structure

Lag-one correlations of native changes differed across the three macro series: CPIAUCSL (r=0.513) (n=113), DFF (r=-0.011) (n=3,651), and DFII10 (r=0.048) (n=2,277). The series had 115, 3,652, and 2,388 native changes, respectively. Stored null values numbered one for CPIAUCSL, zero for DFF, and 110 for DFII10. At a 20-observation window, directional-balance coverage was 72.9% for CPIAUCSL, 99.5% for DFF, and 27.6% for DFII10. Coverage varied materially with window: at windows 10/20/40 it was 82.2/72.9/55.9% for CPIAUCSL, 99.7/99.5/98.9% for DFF, and 56.2/27.6/4.8% for DFII10.

The corresponding window-20 directional-balance lag-one ACFs were high, 0.944–0.967, and generally increased with window length. This persistence is compatible with overlapping rolling windows and differing observation cadence; it is not evidence of macro predictability. The native-change block sensitivity intervals included zero for DFF and DFII10 across the tested block sizes, while CPI estimates were more positive and intervals shifted with block size. No inferential claim is made from these resampling summaries.

### 7.4 COT descriptive structure

The GOLD COT series comprised 522 weekly rows with no missing required fields. Noncommercial spread share had mean 0.141, standard deviation 0.036, median 0.140, and 10th-to-90th percentile range 0.101–0.185. Its lag-one correlation was 0.814 (n=521). Native net-position change had mean −72.3 contracts, standard deviation 18,414.7, and lag-one correlation 0.162 (n=520). Same-row spread-share/net-position-change correlation was −0.032 (n=521); spread-share change versus net-position change correlation was −0.148. Spread-share moving-block sensitivity intervals were [0.547, 0.665], [0.646, 0.761], and [0.700, 0.813] for block lengths 4, 8, and 16 weeks. The shift with block length underscores uncertainty about dependence scale. These report aggregates do not identify participant-level concentration or historical report availability [Phase 80 macro/COT extended analysis](../phase80/macro_cot_extended_analysis.json).

### 7.5 Cross-domain feasibility

Although the three data families coexist in the warehouse, compatible historical feature availability was not demonstrated. Macro observation dates and COT report dates are not verified release or publication timestamps. Mixed-source derived daily features also lack sufficient lineage and point-in-time guarantees for new cross-family analysis. Consequently, no market-macro-COT joins or combined predictors were evaluated. This is a methodological finding about current evidence readiness, not evidence that cross-domain relationships do not exist [Phase 80 cross-dataset feasibility](../phase80/cross_dataset_feasibility.json).

## 8. Discussion

The principal descriptive result is that directional balance and path efficiency encode non-duplicate information under a deliberately broad correlation screen on the analyzed market matrices. Directional balance measures the average sign of recent returns; path efficiency measures net displacement relative to total path length. Their low-to-moderate correlations are consistent with these distinct constructions. This should not be read as statistical independence, incremental predictive information, or superiority: the criterion is a descriptive threshold and the associations vary with lookback and instrument.

Temporal structure reflects both source dynamics and transformation mechanics. Earlier raw-dependence analyses show that volatility proxies and squared returns may be persistent before feature windows are applied; overlapping rolling windows add further serial structure. ACFs of engineered series therefore cannot be attributed solely to an underlying market process. The same issue applies to macro windows, with the added complication that a fixed number of observations represents different calendar durations in monthly and daily series.

Heterogeneity across data families is substantive. Market bars are daily/date-indexed observations, macro series combine monthly and daily cadence with source missingness, and COT is weekly report data. Their nominal date labels do not make their information sets simultaneous. The study's refusal to combine them pending verified availability lineage preserves the distinction between an observed timestamp and when information could first have been used.

Finally, reproducible transformation and descriptive association are prerequisites for, but not substitutes for, predictive evaluation. A mathematically verified feature is not necessarily point-in-time valid. A stored row can be useful for descriptive analysis while remaining unusable as a historical predictor if publication or revision timing is unknown.

## 9. Limitations

1. **Snapshot and replay:** Phase 80 results are tied to `787:787:` and recorded relation fingerprints, but source rows were not persisted. Exact raw-row replay is not claimed. Older phase results refer to their own snapshots and scopes.
2. **Availability and point-in-time validity:** Market bar completion, macro release/vintage timing, COT publication timing, and historical first availability are not established by the available timestamps.
3. **Rights and external sharing:** Internal descriptive authorization does not verify provider terms or permission to distribute source-derived results. Public distribution requires a separate review of source-specific rights and intended outputs.
4. **Statistical scope:** Correlations are descriptive, p-values were not used, block-resampling intervals are conditional sensitivity summaries without guaranteed coverage under nonstationarity, and chronological halves are not independent replications.
5. **Feature dependence:** Overlapping windows induce dependence. Raw-input dependence and shared formula inputs complicate interpretation of redundancy and persistence.
6. **Parameter sensitivity:** Several market correlations change with window length; macro coverage and autocorrelation depend strongly on window and native cadence.
7. **Missingness and heterogeneous sampling:** DFII10 and monthly CPI missingness reduce usable windows; fixed row windows do not correspond to a common elapsed time.
8. **Limited domain scope:** Warehouse catalog discovery was limited to the connected database. The analyzed relations do not represent all potentially relevant instruments, providers, or data sources.
9. **Literature coverage:** No externally verified scholarly references were available in the reviewed artifacts. The related-work section is deliberately limited, and formal submission requires a verified literature review.

## 10. Reproducibility

The Phase 80 analyses were archived with query definitions, ordering keys, source and output hashes, snapshot identifiers, and figure-source/output hashes. The market cohort was re-extracted only within a read-only transaction and compared with the registered Phase 77 fingerprint before analysis. Formula checks were performed against the registered implementations. The Phase 80 figure manifest records six verified exports across the two figure families (PNG at 300 DPI, SVG, PDF); no predictive performance figure was generated.

Reproduction commands and required environment are recorded in the Phase 80 report. The analysis scripts require repository dependencies and an available `quant_warehouse` connection; a rerun against a different live warehouse state is not an exact replay unless the snapshot and content hashes match. The project artifacts preserve compact results and fingerprints, not the original raw source rows. Environment details, scripts, manifests, and per-artifact hashes are documented in the cited phase manifests and in the separate Phase 81 reproducibility appendix. The Phase 75/76/77 results must be reproduced from their own recorded input identities, not by silently substituting the Phase 80 cohort.

## 11. Predictive Model Research and Readiness

The existing model infrastructure supports training-mean, persistence, EWMA-volatility, and Ridge estimators; target horizons 1, 5, and 20 native observations; chronological rolling-origin evaluation; train-only imputation/scaling; purge and embargo tied to the maximum horizon; QLIKE, MAE, and RMSE metric contracts; and feature-family ablation on shared evaluation origins. The Phase 79 protocol specifies fixed EWMA and Ridge settings and avoids hyperparameter tuning in that protocol [Phase 79 experiment specification](../phase79/experiment_specification.json).

The runner was exercised and audited on synthetic fixtures. Its software checks cover deterministic replay, target alignment, future-information rejection, train-only preprocessing, fold boundaries, model adapters, metric calculations, ablation alignment, and rejection of unauthorized empirical execution. These checks are classified as `SOFTWARE_VERIFICATION` on synthetic data. They establish pipeline behavior under the tested fixtures only.

**No authorized empirical predictive model was trained or evaluated in the reported study.** No authorized empirical targets were constructed, predictions scored, empirical ablations performed, or empirical performance figures generated. Phase 78 eligibility was `NO_ELIGIBLE_DATASET`, and the Phase 79 protocol explicitly disables empirical execution. Historical point-in-time availability, operation authorization for ML, target-construction eligibility, and evaluation-interval integrity remain unresolved or failed under the existing gates. Synthetic scores, where present in software artifacts, are not market forecasting evidence. Empirical evaluation is future work conditional on source-specific rights, historical or prospective availability controls, and a sealed evaluation design.

## 12. Conclusion

Systematic feature construction yields interpretable descriptive summaries across market, macro, and COT observations, but their information content depends on source frequency, missingness, lookback, overlap, and data lineage. In the Phase 80 market cohort, 20-row directional balance passed the stated descriptive nonredundancy screen against path efficiency in all five instruments; metals showed strong exact-date return co-movement; macro behavior varied by series; and weekly COT spread share was persistent. These are cohort-specific descriptive findings.

The work establishes formula consistency and traceable descriptive analyses, not predictive success. Point-in-time availability, cross-source alignment, empirical model eligibility, and source-sharing permissions remain material prerequisites. The paper is therefore an internal submission candidate with limitations, not cleared for public distribution.

## 13. References

### Repository evidence cited

- Phase 75: `research/quant/phase75/feature_complementarity.json`, `market_temporal_analysis.json`, and `macro_cot_analysis.json`.
- Phase 76: `research/quant/phase76/overlap_analysis.json`, `feature_innovation.json`, `dependence_validation.json`, and `independent_audit.json`.
- Phase 77: `research/quant/phase77/raw_dependence_analysis.json`, `statistical_uncertainty.json`, `snapshot_evolution.json`, and `independent_audit.json`.
- Phase 78: `research/quant/phase78/dataset_eligibility.json`, `experiment_specification.json`, and `evaluation_audit.json`.
- Phase 79: `research/quant/phase79/experiment_specification.json`, `software_verification.json`, and `independent_audit.json`.
- Phase 80: `research/quant/phase80/submission_report.md`, `descriptive_results_v3.json`, `macro_cot_extended_analysis.json`, `snapshot_manifest.json`, and `submission_readiness.json`.

No external bibliographic entries are supplied because none were verified for this manuscript. A field-specific literature review and citation check are required before journal submission.

## 14. Appendix: Evidence Classification and Figure Captions

### A. Classification of central findings

| Finding | Classification | Scope |
|---|---|---|
| Market, macro, and COT sample sizes, coverage, and observed feature values | `DIRECT_EMPIRICAL_OBSERVATION` | Phase 80 snapshot `787:787:`; descriptive records only |
| The five Phase 80 window-20 balance/path-efficiency correlations meet the registered absolute Pearson-correlation < 0.90 screen | `METHODOLOGICAL_FINDING` based on `DIRECT_EMPIRICAL_OBSERVATION` | Screen supports descriptive nonredundancy under its rule; not independence or prediction |
| Moving-block sensitivity ranges and chronological-half comparisons | `STATISTICAL_INFERENCE` (conditional/descriptive) | No guaranteed coverage or significance interpretation |
| Direct formula recomputation agrees with registered feature code | `SOFTWARE_VERIFICATION` | Implementation consistency only |
| The existing model pipeline's synthetic fixture execution | `SOFTWARE_VERIFICATION` / `PROTOCOL_ONLY` | Synthetic behavior is not empirical market evidence |
| No authorized empirical model result exists; availability, rights, and mixed-source alignment gaps remain | `LIMITATION` | Applies to reported study and external distribution |

### B. Figure captions and archived exports

**Figure 1. Directional-balance descriptive diagnostics.** Phase 80 market cohort (`787:787:`). Panels compare balance/path-efficiency association, chronological persistence, and observed coverage over instruments and windows. Correlations are descriptive Pearson estimates; rolling-window overlap contributes to adjacent dependence. No target or model was used. [PNG](../../../reports/figures/phase81/2026-11-13_phase81_directional_balance_descriptive_v3.png) · [SVG](../../../reports/figures/phase81/2026-11-13_phase81_directional_balance_descriptive_v3.svg) · [PDF](../../../reports/figures/phase81/2026-11-13_phase81_directional_balance_descriptive_v3.pdf)

**Figure 2. Same-date market return co-movement.** Pairwise Pearson correlations for returns aligned at exact common date endpoints in Phase 80 cohort `787:787:`, with circular moving-block sensitivity envelopes. XAUUSD/XAGUSD uses n = 1,989; ^GSPC/^VIX uses n = 1,988. The graphic describes contemporaneous date-aligned association only; it does not establish common historical availability, causality, or predictive power. [PNG](../../../reports/figures/phase81/2026-11-13_phase81_market_market_return_comovement_v3.png) · [SVG](../../../reports/figures/phase81/2026-11-13_phase81_market_market_return_comovement_v3.svg) · [PDF](../../../reports/figures/phase81/2026-11-13_phase81_market_market_return_comovement_v3.pdf)

**Figure 3. Overlapping and offset-selected rolling-window dependence.** Phase 76 feature-matrix snapshot `783:783:`. The figure compares lag-one dependence among overlapping rolling-volatility windows with an offset-selected, non-overlapping sample and a matching source-row lag. Offset sampling has substantially lower coverage and does not imply independence. This earlier snapshot is not numerically pooled with Phase 80. [PNG](../../../reports/figures/phase81/2026-11-13_phase81_phase76_overlap_vs_nonoverlap_acf.png) · [SVG](../../../reports/figures/phase81/2026-11-13_phase81_phase76_overlap_vs_nonoverlap_acf.svg) · [PDF](../../../reports/figures/phase81/2026-11-13_phase81_phase76_overlap_vs_nonoverlap_acf.pdf)

**Figure 4. Dependence-interval sensitivity across block lengths.** Selected Phase 76 series from frozen feature-matrix snapshot `783:783:`. Point and interval changes across block lengths illustrate dependence on resampling scale; intervals are sensitivity summaries, not significance tests or guaranteed coverage. These estimates are separate from Phase 80. [PNG](../../../reports/figures/phase81/2026-11-13_phase81_phase76_dependence_uncertainty.png) · [SVG](../../../reports/figures/phase81/2026-11-13_phase81_phase76_dependence_uncertainty.svg) · [PDF](../../../reports/figures/phase81/2026-11-13_phase81_phase76_dependence_uncertainty.pdf)

**Figure 5. Raw-input and rolling-feature persistence.** Phase 77 market cohort `787:787:`. The panels compare selected raw-transform and rolling-feature lag-one dependence; feature persistence can combine raw temporal structure with shared-window construction. Raw source rows were not persisted, so this is an archived descriptive result identified by its source manifest and hashes. [PNG](../../../reports/figures/phase81/2026-11-13_phase81_phase77_raw_vs_feature_persistence.png) · [SVG](../../../reports/figures/phase81/2026-11-13_phase81_phase77_raw_vs_feature_persistence.svg) · [PDF](../../../reports/figures/phase81/2026-11-13_phase81_phase77_raw_vs_feature_persistence.pdf)

**Figure 6. Chronological variation and uncertainty.** Phase 77 market cohort `787:787:`. Markers show estimates by chronological half and full-cohort estimates; block envelopes are conditional sensitivity summaries without guaranteed coverage under nonstationarity. The halves are descriptive, not independent replications. [PNG](../../../reports/figures/phase81/2026-11-13_phase81_phase77_chronological_stability.png) · [SVG](../../../reports/figures/phase81/2026-11-13_phase81_phase77_chronological_stability.svg) · [PDF](../../../reports/figures/phase81/2026-11-13_phase81_phase77_chronological_stability.pdf)

## 15. Appendix: Scope and Submission Note

The manuscript is self-contained for the reported descriptive results, but numerical details and source identity remain auditable through the repository evidence paths listed above. The final submission package should accompany this paper with the Phase 81 evidence synthesis, claim-to-evidence matrix, figure provenance manifest, reproducibility appendix, submission checklist, and independent audit. Because provider terms and external sharing rights remain unverified, this document is an internal submission candidate only until a source-specific distribution review is completed.
