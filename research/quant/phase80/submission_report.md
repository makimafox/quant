# Phase 80 — Descriptive Feature Research Across the Quant Warehouse

**Research deliverable status:** `SUBMISSION_READY_WITH_LIMITATIONS`  
**Predictive evidence status:** `EMPIRICAL_ML_BLOCKED`  
**Evidence classification:** `EMPIRICAL_DESCRIPTIVE`; Phase 79 synthetic evidence is identified separately as `SYNTHETIC_SOFTWARE_TEST`.  
**Research snapshot:** `quant_warehouse`, PostgreSQL snapshot `787:787:`, read-only repeatable-read transaction, 2026-11-13 UTC.

## 1. Research problem and motivation

Quantitative feature pipelines often contain highly related summaries of the same return path. A feature can be mathematically correct yet add little distinct descriptive information, exhibit parameter sensitivity, or have temporal dependence induced by overlapping windows. A defensible feature screen should measure these properties on observed internal data before making any predictive claim.

This phase also addresses a coverage problem: prior frozen feature matrices do not represent every relation currently available in the warehouse. We catalogued all connected research-relevant relations, separately evaluated market, macro, and COT observations, and assessed cross-domain feasibility. We did not treat warehouse presence or academic intent as permission for predictive operations.

The work used three bounded research iterations: market OHLCV (two hypotheses), macro indicators (one), and COT positioning (one), within the three-iteration and two-hypotheses-per-iteration budget.

## 2. Research questions and hypotheses

The market feature hypothesis was that 20-row directional balance is descriptively distinct from 20-row path efficiency and realized volatility in at least four of five market instruments, using an absolute Pearson correlation below 0.90 as the predeclared descriptive redundancy threshold. The 10- and 40-row windows are parameter-sensitivity checks, not extra confirmatory tests.

A second market hypothesis was that XAUUSD and XAGUSD log returns at exactly shared `trade_date` endpoints have positive contemporaneous descriptive correlation. This concerns observed date labels only; it does not claim that either bar was historically available at that date.

Macro questions concerned whether native observation changes have series-specific temporal structure. The COT question concerned variation and persistence in the noncommercial spread composition share. These are descriptive hypotheses only. The subanalyses are secondary/post hoc relative to the already examined Phase 77 cohort; they are not represented as preregistered confirmatory tests.

## 3. Dataset description, coverage, and provenance limits

Catalog discovery against the connected `quant_warehouse` database found one application schema (`public`) and five research relations: four tables and one view. All five were enumerated and content-hashed in one Phase 80 `REPEATABLE READ READ ONLY` transaction. No source rows were persisted, external observations downloaded, or ingestion triggered. Full column definitions, missingness counts, date ranges, entity counts, frequency summaries, relation hashes, query keys, and dispositions are in [warehouse_inventory.json](warehouse_inventory.json) and [dataset_coverage_matrix.json](dataset_coverage_matrix.json).

This catalog scope covers only the connected `quant_warehouse` database; no other database instances or unattached data systems were scanned.

| Relation | Rows | Coverage | Research disposition |
|---|---:|---|---|
| `public.market_prices` | 12,706 | 2016-11-06–2026-11-05; five daily/date-indexed instruments | `FEATURE_ENGINEERED` and analyzed descriptively |
| `public.macro_indicators` | 6,380 | 2016-11-05–2026-11-05; CPI monthly, DFF and DFII10 daily/date-indexed | `FEATURE_ENGINEERED` and analyzed descriptively |
| `public.cot_positioning` | 522 | 2016-11-08–2026-11-03; weekly GOLD reports | `FEATURE_ENGINEERED` and analyzed descriptively |
| `public.quant_daily_features` | 2,068 | 2016-11-07–2026-11-05; derived daily table | `BLOCKED_WITH_REASON` for new feature/model analysis; inventoried |
| `public.view_gold_eda_daily` | 2,068 | 2016-11-07–2026-11-05; derived daily view | `NOT_APPLICABLE` as an independent dataset; inventoried as a duplicate projection |

Market coverage by instrument was 2,514 DX-Y.NYB, 2,582 XAGUSD, 2,582 XAUUSD, 2,513 ^GSPC, and 2,515 ^VIX rows. Market source labels identify TradingView/OANDA for the two metals and yfinance for the other symbols, but exact upstream provider identities for yfinance observations are absent. Macro rows are FRED-labeled; COT rows are CFTC-labeled, with exact source program identity not evidenced here. Source/vendor terms were not independently verified.

The market analysis cohort exactly matches Phase 77’s registered source fingerprint `fa84bb9e…` at snapshot `787:787:` (12,706 rows). The cross-table inventory separately fingerprints all five relations inside the Phase 80 read-only transaction. No Phase 75/76 matrix at `783:783:` was merged with this newer cohort. The derived feature table has mixed-source dependencies and incomplete availability lineage; its paired view is not an independent dataset. Those relations are excluded from direct feature/model analysis with explicit reasons, not silently omitted.

The owner-provided authorization evidence covers internal descriptive statistics, feature engineering, and reproducibility analysis for the named source datasets. It does not establish source/vendor terms and does not authorize predictive target construction, exploratory ML, model fitting/evaluation, or publication/export. Dates, source timestamps, and `ingested_at` labels do not prove historical publication, bar completion, release/vintage, or first availability.

This report is a local research artifact. External submission or sharing permission for source-derived results remains unverified and must be resolved before distribution.

## 4. Feature engineering methodology and mathematical definitions

For positive observed closes, the native-row log return is

\[
r_t=\log(C_t/C_{t-1}).
\]

For a trailing window of \(W\) returns, directional balance is

\[
D_{t,W}=\frac{1}{W}\sum_{j=0}^{W-1}\operatorname{sign}(r_{t-j}),
\]

where zero returns contribute zero and any missing/non-observed dependency leaves the full window missing. The registered path-efficiency comparator is

\[
E_{t,W}=\frac{|\log(C_t/C_{t-W})|}{\sum_{j=0}^{W-1}|r_{t-j}|},
\]

with zero path length undefined. The 20-row realized-volatility comparator is

\[
RV_{t,20}=\sqrt{\sum_{j=0}^{19}r_{t-j}^{2}}.
\]

The implementation reuses the registered `price_structure` and `volatility_features` modules. An independent direct recomputation of the rolling sign formula was compared with the registered implementation across all five instruments and windows 10, 20, and 40; every cell passed at tolerance `1e-12`, with maximum absolute error 0. These are stored-history features and are not PIT inputs.

For cross-market co-movement, each instrument’s log return was computed from its own adjacent native rows and then aligned only at exact shared `trade_date` endpoints. No forward filling or cross-snapshot join was used. Macro analysis used native adjacent observation changes and the existing registered macro dynamics features. COT analysis used the registered composition feature

\[
S_t=\frac{\text{noncomm\_spread}_t}{\text{noncomm\_long}_t+\text{noncomm\_short}_t+\text{noncomm\_spread}_t}.
\]

No macro, COT, or derived composite values were joined to market features.

For macro series, the native change is adjacent-observation difference for DFF and DFII10, and adjacent-month percentage change for CPIAUCSL. The registered macro direction statistic is the rolling mean of signs of native changes; its volatility statistic is the population standard deviation of those changes. Both were assessed at windows 10, 20, and 40. An independent implementation matched the registered macro direction and volatility outputs in all 9 series/window combinations at tolerance `1e-12` with identical missing masks. COT spread share is a same-report-row ratio with no lookback parameter; parameter sensitivity is therefore not applicable to that transform. An independent direct ratio implementation matched all 522 finite COT values exactly, with identical missingness.

## 5. Actual descriptive experimental results

### Market feature redundancy and distribution

Directional balance had 2,493–2,562 observed values per instrument at window 20, exactly 20 warm-up rows missing per instrument. The balance/path-efficiency Pearson correlations were:

| Instrument | Pairwise n | Balance vs path efficiency | Balance vs RV20 | Balance lag-one ACF |
|---|---:|---:|---:|---:|
| DX-Y.NYB | 2,494 | 0.103 | -0.084 | 0.941 |
| XAGUSD | 2,562 | 0.071 | 0.113 | 0.936 |
| XAUUSD | 2,562 | 0.253 | 0.031 | 0.936 |
| ^GSPC | 2,493 | 0.421 | -0.317 | 0.948 |
| ^VIX | 2,495 | -0.137 | 0.144 | 0.931 |

All five absolute balance/path-efficiency correlations are below the 0.90 redundancy threshold. The market hypothesis is therefore supported as a descriptive nonredundancy result under this rule. Same-date correlation with realized volatility was also modest in four series and larger in magnitude for ^GSPC (-0.317); balance is not a universal orthogonal construct.

Parameter sensitivity varied by instrument. Balance/path-efficiency correlations at windows 10, 20, and 40 were respectively DX-Y.NYB `(0.096, 0.103, 0.122)`, XAGUSD `(0.012, 0.071, 0.280)`, XAUUSD `(0.153, 0.253, 0.353)`, ^GSPC `(0.358, 0.421, 0.468)`, and ^VIX `(-0.141, -0.137, 0.009)`. Directional-balance lag-one ACFs across the first and second chronological halves were similar within each 20-row series (range 0.929–0.949). Rolling overlap contributes to this high adjacent persistence; it is not evidence of forecastability.

For the 20-row balance/path-efficiency correlations, circular moving-block percentile sensitivity intervals were computed with 300 replicates at block lengths 20, 40, and 80 rows. With block length 20, 95% intervals were DX-Y.NYB `[-0.079, 0.260]`, XAGUSD `[-0.073, 0.210]`, XAUUSD `[0.105, 0.394]`, ^GSPC `[0.297, 0.519]`, and ^VIX `[-0.265, 0.004]`. Intervals vary with block length and are conditional sensitivity summaries; they are not guaranteed confidence coverage under nonstationarity. No p-values or cross-instrument pooled estimate were used.

### Market × market co-movement

Ten pairwise correlations were calculated from exact common return dates (n=1,988–1,989). XAUUSD/XAGUSD returns correlated at `r=0.797`, with block sensitivity interval envelopes approximately `[0.755, 0.834]` across 20/40/80-row blocks. ^GSPC/^VIX returns correlated at `r=-0.730` (envelope approximately `[-0.798, -0.677]`). Other pairs were materially weaker. These characterize same-date observed returns in this internal cohort; they are neither causal results nor predictive tests.

### Macro and COT

Macro native changes were series-specific. Lag-one change correlations were CPIAUCSL `0.513` (n=113 pairs), DFF `-0.011` (n=3,651), and DFII10 `0.048` (n=2,277). Native change counts were 115, 3,652, and 2,388 respectively. DFII10 had 110 null source values among 2,609 rows; CPIAUCSL had one among 118; DFF had none among 3,653. At a 20-row window, macro directional-balance coverage was 72.9% for monthly CPI, 99.5% for DFF, and 27.6% for DFII10; its high lag-one ACFs (0.944–0.967) are influenced by overlapping windows and differing cadence, not evidence of macro predictability.

Window sensitivity was material for coverage and persistence. At windows 10/20/40, directional-balance coverage was CPIAUCSL `82.2% / 72.9% / 55.9%`, DFF `99.7% / 99.5% / 98.9%`, and DFII10 `56.2% / 27.6% / 4.8%`. Corresponding lag-one ACFs rose from `0.919 / 0.962 / 0.981` for CPI, `0.884 / 0.945 / 0.975` for DFF, and `0.903 / 0.945 / 0.964` for DFII10. At window 20, directional balance and volatility correlations were CPI `-0.155` (n=86), DFF `0.021` (n=3,633), and DFII10 `0.107` (n=719). Directional balance versus current native change correlations were `0.225`, `0.084`, and `0.167`, respectively. The results show window-induced persistence and incomplete cross-feature redundancy, especially for DFII10 at long windows.

For native-change lag-one dependence, the circular block interval at 20 rows was CPI `[0.077, 0.406]` using two-month blocks, DFF `[-0.027, 0.001]`, and DFII10 `[-0.019, 0.117]`. CPI intervals widened and shifted upward at four- and eight-month blocks; DFF and DFII10 intervals included zero across tested block sizes. These are conditional resampling sensitivities and are not used as significance tests.

The GOLD COT series contained 522 weekly rows with no missing required fields. Noncommercial spread share averaged 0.141 (SD 0.036, median 0.140; 10th–90th percentiles 0.101–0.185) and had lag-one correlation `0.814` (n=521). Native net-position change had mean -72.3 contracts (SD 18,414.7) and lag-one correlation `0.162` (n=520). The spread-share/net-position-change same-row correlation was `-0.032` (n=521), and spread-share change correlated `-0.148` with net-position change. Spread-share lag-one moving-block sensitivity intervals were `[0.547, 0.665]`, `[0.646, 0.761]`, and `[0.700, 0.813]` for block lengths 4, 8, and 16 weekly rows. These are aggregate report-composition descriptions; they do not establish participant-level concentration or when a report became available to a historical observer. Interval sensitivity to block size is material and not guaranteed inferential coverage.

Macro/COT detailed statistics and source-specific definitions are in [worker_macro_cot.json](worker_macro_cot.json); direct formula checks, window sensitivity, redundancy, and moving-block uncertainty are in [macro_cot_extended_analysis.json](macro_cot_extended_analysis.json).

## 6. Statistical analysis and uncertainty

All correlations are pairwise Pearson estimates with exact pairwise finite counts. Market feature redundancy uncertainty uses deterministic circular moving-block resampling with 300 replicates and three block lengths; market pair correlations use the same sensitivity approach. Chronological half estimates and 10/20/40 parameter sensitivity are reported directly. Macro and COT uncertainty uses 300-replicate circular moving-block sensitivity intervals with blocks scaled to native cadence (20/40/80 rows for daily series, 2/4/8 months for monthly CPI changes, and 4/8/16 weekly reports for COT). No series were pooled and no p-values were used. The finite samples are serially dependent; these procedures do not identify causal effects or guarantee confidence coverage under regime shifts.

## 7. Feature redundancy, stability, and decisions

The 20-row directional-balance feature is empirically nonredundant with path efficiency under the registered 0.90 threshold for all five series, with the strongest association in ^GSPC (`r=0.421`). Its correlations change with window length, most clearly for XAGUSD/XAUUSD, and adjacent persistence remains high and stable across chronological halves. Decision: retain the existing feature for descriptive research as a distinct construction, while flagging parameter-dependent correlation and overlap-driven persistence. No claim of a newly validated or predictive feature is made.

Macro dynamics are retained as native-frequency descriptive features only; their across-series differences, window sensitivity, and missingness prevent a uniform interpretation. COT spread share is retained as a descriptive report-composition transform only; it is weakly correlated with same-report net-position change in this cohort. Neither is promoted to a predictor. The multi-source `quant_daily_features` relation is blocked from new feature research pending explicit lineage, PIT, and operation permission evidence; its view is not counted as a separate dataset.

## 8. Model methodology and eligibility

The Phase 79 runner is the existing model pipeline. Its synthetic verification covers EWMA, persistence, ridge, and training-mean baselines at horizons 1, 5, and 20 with chronological folds, purge/embargo, ablations, and QLIKE checks. That evidence is classified solely as `SYNTHETIC_SOFTWARE_TEST`; it establishes runner behavior, not market performance. Phase 80 did not construct targets, fit models, score predictions, run empirical ablations, or generate performance figures.

Existing Phase 74/78 gates remain controlling: G3 historical PIT is `UNKNOWN`; G4 operation authorization for ML is `UNKNOWN`; G5 target-construction eligibility is `UNKNOWN`; G6 historical evaluation interval integrity is `FAIL`; and G7 model execution eligibility is `UNKNOWN/BLOCKED`. The exact missing requirements include reviewed source/provider rights scoped to training/testing/evaluation and target use, authenticated source publication/revision/availability clocks or prospective capture, and a sealed evaluation interval with complete exposure history. No permission was inferred, and no gate was changed.

## 9. Predictive results

No empirical predictive results exist for Phase 80. Predictive evidence status is `EMPIRICAL_ML_BLOCKED`. Phase 79’s synthetic results are not used as evidence of empirical skill. No unexecuted protocol is presented as completed model evidence.

## 10. Negative findings and unresolved limitations

- The market distinctness result is descriptive and post hoc; the 0.90 redundancy threshold is an explicit screen, not a significance threshold.
- Directional balance remains highly persistent at adjacent endpoints, partly because rolling windows overlap.
- Macro change structure differs by series; missing DFII10 and monthly CPI observations limit common-window comparison.
- COT spread-share persistence is descriptive; publication and revision timing are unknown.
- Market×Macro, Market×COT, and Macro×COT features were not constructed. Observation/report dates are not availability times, so timestamp alignment cannot be defended for historical predictive inputs.
- The derived mixed-source daily table and its view were catalogued but not merged with raw inputs; the table’s rights/lineage/PIT status is not independently established.
- Provider terms, exact source identities for yfinance-labeled series, historical PIT, and publication/export rights remain unresolved.
- No raw warehouse rows were persisted; reproducibility relies on read-only re-extraction, snapshot identity, exact content fingerprints, code, and summary artifacts.

## 11. Reproducibility

Run from the repository root with the configured `.venv` and an available `quant_warehouse` connection:

```bash
.venv/bin/python research/quant/phase80/inventory_warehouse.py
.venv/bin/python research/quant/phase80/analyze_directional_balance.py
.venv/bin/python research/quant/phase80/analyze_macro_cot_sensitivity.py
.venv/bin/python research/quant/phase80/build_coverage_artifacts.py
```

The descriptive script aborts before estimating if the current repeatable-read transaction is not read-only or its snapshot ID, row count, or fingerprint differs from the verified Phase 77 cohort. The warehouse inventory hashes every discovered relation in one read-only transaction. Macro/COT query ordering, hashes, feature definitions, results, and limitations are documented in [worker_macro_cot.json](worker_macro_cot.json). Output and source hashes are recorded in [figure_manifest_v3.json](../../../reports/figures/phase80/figure_manifest_v3.json); the full source snapshot and disposition records are [snapshot_manifest.json](snapshot_manifest.json) and [execution_coverage.json](execution_coverage.json).

## 12. Scientific figures

Both figure families are exported as PNG at 300 DPI and as vector SVG and PDF, with SHA-256 source/output hashes. The directional-balance figure compares cross-feature correlation, half-sample lag-one persistence, and observed coverage by instrument and window. The market co-movement figure shows ten exact-date return correlations with block-bootstrap sensitivity envelopes. The figures contain only empirical descriptive statistics; no predictive performance chart was generated.

- [Directional-balance descriptive figure (PNG)](../../../reports/figures/phase80/2026-11-13_phase80_directional_balance_descriptive_v3.png)
- [Market return co-movement figure (PNG)](../../../reports/figures/phase80/2026-11-13_phase80_market_market_return_comovement_v3.png)
- [Figure manifest](../../../reports/figures/phase80/figure_manifest_v3.json)

## 13. Conclusions

The Phase 80 market hypothesis is supported descriptively: 20-row directional balance is not near-duplicate of 20-row path efficiency under the stated threshold in all five instruments. XAUUSD and XAGUSD same-date daily returns also exhibit substantial positive descriptive co-movement. Macro and COT data show distinct native-frequency structures and coverage limitations. These findings justify retaining the current constructs for further descriptive study, not for predictive validation.

The current evidence supports a reproducible academic submission with explicit limits. It does not support any empirical trading or predictive claim.

## 14. Next steps

1. Obtain independently reviewed, source-specific rights evidence for target construction, ML training/testing/evaluation, and intended output use.
2. Establish source publication, revision/vintage, and first-availability timestamps, or begin a prospectively frozen capture with matured evaluation data.
3. Establish a sealed evaluation interval and complete exposure history; rerun Phase 74 gates without modifying them.
4. Only after all operation gates pass, use the Phase 79 pipeline for target construction, chronological baseline training, ablation, walk-forward evaluation, and uncertainty review.
5. Resolve lineage and rights status for `quant_daily_features` before considering its cross-source fields; do not align macro/COT observation dates to market dates as if they were release times.

## 15. Execution and audit status

Every required phase stage and every discovered warehouse dataset has an explicit status in [execution_coverage.json](execution_coverage.json). Cross-family feasibility and reasons for not constructing mixed-source features are in [cross_dataset_feasibility.json](cross_dataset_feasibility.json). The final independent audit is recorded in [worker_final_audit.json](worker_final_audit.json) with verdict `PASS_WITH_LIMITATIONS`; it verified the report’s numeric claims, five dataset dispositions, formula checks, figure/source hashes, and PNG resolution. The remaining limitations concern source rights, historical availability, and predictive eligibility rather than missing Phase 80 research stages.
