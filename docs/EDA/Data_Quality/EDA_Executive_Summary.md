# Data Quality executive summary

**UNVERIFIED provenance | TradingView XAUUSD (OANDA-configured) daily close**

Data Quality only. No forecasting model or final prediction target. Native-grain cleaned CSVs are primary; raw snapshots support timestamp validation. Source data, pipeline, warehouse and existing notebooks were not changed.

## Verified findings

- Gold native sample: 2,581 bars, 2016-11-02 through 2026-11-02.
- Existing wide table excludes 514 bars (19.91%): exactly all Sunday labels. Each audit reason is DFII10/no_source_row. This is systematic join selection, not proof of bad gold bars.
- 4,999/5,000 raw timestamps (99.98%) convert to exactly 17:00 America/New_York using daylight-saving-aware conversion. Friday and Saturday labels are absent. All source labels become the next date when displayed in Bangkok.
- The single exception is 2024-11-28 23:00 UTC = 18:00 New York. The adjacent gold and silver timestamps are provided in Timestamp_Exception_Neighbors.csv.
- Gold close: mean 2104.137, median 1814.965, sample SD 974.212, range 1128.164–5418.545; expected USD/troy oz, unit unverified. Quartiles 1339.678/2327.240; skewness 1.504; excess kurtosis 1.324. These are price-level summaries and do not establish return behavior or forecastability.
- Macro source-null values are preserved. Published-native and wide counts, denominators and percentages are in the quality report. No data were removed or imputed by this analysis.
- 28 dates are absent from a nominal Sunday–Thursday label grid. They are candidates for holiday/session review, not confirmed genuine missing bars.
- All nine raw input hashes match the cleaning manifest; protected input hashes were unchanged during execution.
- Independent audit correction: constant-series skewness and kurtosis are undefined (blank/NaN), not zero. CSV numeric inputs use round-trip parsing to avoid changing tied ranks through floating-point parsing.
- Under the accepted next-date 17:00 NY convention, the last raw gold and silver labels (2026-11-03) would close after their 2026-11-04 ingestion timestamps. They are conditionally unfinished at fetch; see Raw_Bars_Not_Closed_At_Ingestion.csv. The native gold analysis ends at source label 2026-11-02 and excludes these labels. No raw bars were deleted or changed.
- Live warehouse reconciliation: {'status': 'accessible read-only', 'all_tables_match': True}. Comparison uses native key sorting and numeric tolerance 1e-12; no warehouse mutation.

## Hypotheses and unresolved evidence

The opening-label hypothesis is strongly supported by the 17:00 New York agreement, DST behavior and Sunday–Thursday labels. Under this hypothesis, the Sunday label belongs to a session ending Monday; actual close time and historical availability remain unverified. No dates were shifted. A hypothetical next-calendar-date diagnostic is explicitly marked and never used to join or change data.

The 2024-11-28 exception coincides with US Thanksgiving. A holiday-specific feed boundary is plausible, but exact historical TradingView/OANDA session evidence is missing. Current OANDA metal trading hours differ from the 17:00 label convention, reinforcing that a daily aggregation label must not be equated with actual tradable opening time.

Global-level IQR flags are descriptive and can be driven by trends; do not delete them. Return-based extremes and volatility await Time Series. Distribution shifts across years make pooled level histograms a mixture of periods, not a stationary price distribution.

## Recommended review decision

Keep all native gold records. Resolve feed session definitions before cross-source predictive alignment. Approve Time Series separately; Time Series will analyze native returns, rolling behavior, ADF/KPSS, ACF/PACF, Ljung–Box and ARCH-LM. Relationships remains unexecuted.

## Evidence references

- Repository: src/quant/data/sources/tradingview_fetch.py and pipeline/clean_pipeline.py; clean_run_manifest.json and exclusion audit.
- TradingView time and overnight session semantics: https://www.tradingview.com/pine-script-docs/concepts/time/ and https://www.tradingview.com/pine-script-docs/concepts/sessions/ (general semantics, not authentication of this snapshot).
- Current OANDA Canada metals hours: https://www.oanda.com/ca-en/trading/hours-of-operation/ (current product hours; not historical daily-bar specification).
- OANDA TMS holiday notice: https://www.tmsbrokers.com/news/holidays-in-the-following-week-27 (2024-11-28 holiday context; different product/entity, not exact feed confirmation).
