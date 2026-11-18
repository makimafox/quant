# Gold yearly distribution and feature explanations

Executed exploratory analysis, client date 17 November 2026. Not a preregistered protocol, causal analysis, model training run, or independent audit.

Open [the standalone Thai report](Gold_Yearly_Distribution_Features_TH.html). It embeds 13 PNG figures, 54 feature explanations, and downloadable result CSVs. No server or external JavaScript library is needed. The Markdown version links to the separate figures. The ZIP contains the scripts and evidence tables as well.

## Method and units

1. Read the existing cleaned market, macro and COT files without changing them. Snapshot ends 24 September 2026.
2. Keep USD/troy-ounce prices separate from log returns multiplied by 100. Daily standard deviation and forward RMS risk are percent per Gold row, not annualised.
3. Summarise distributions by year, including tails and a fixed `abs(log return %) > 2` descriptive threshold. 2016 and 2026 are partial; full years are 2017–2025. Annual simple returns use the previous year's final close when available, unlike the earlier first-to-last-within-year report.
4. For daily relationships, intersect real observed labels per pair before differencing both variables. The two changes cover the same interval. Do not forward fill. Exclude intervals longer than four calendar days. Some matched intervals span more than one Gold row. Calendar-date agreement does not certify clock agreement.
5. Compute Pearson, Spearman and univariate slopes. Gold response is log %. Silver/DXY/SP500 inputs are log %, VIX changes are index points, DFII10/DFF changes are basis points (stored percent-per-annum differences multiplied by 100). Slopes are descriptive, not intervention effects.
6. Fit descriptive ordinary least squares to absolute same-day Gold changes using absolute factor changes and prior20 Gold volatility. Use identical complete-case rows for each full/reduced comparison. Report drop-one delta R². This measures unique linear association in this sample; it is not causal attribution, forecast accuracy, or trained model feature importance. Daily factor intervals must match adjacent Gold rows in this joint analysis. It excludes DFF, and does not mix monthly/weekly copies into daily independent observations.
7. Analyse COT at native report intervals, pairing Gold closes on or just before each reference date (max age four days). Analyse CPI against complete reference-month Gold returns. Reference-period relationships use information published later, so they are descriptive only. Missing October2025 CPI is retained; ratios spanning missing required months remain missing. Native annual correlations with fewer than eight pairs are suppressed; even twelve points are a small sample.
8. Forward screens reuse three saved timing-audit matrices with explicit unverified bar-clock/latency assumptions. Compute outcomes after1/5/20/60 stored Gold rows, excluding the current row. The daily RMS outcome is the square root of the mean squared daily log returns in the full future window, not aggregate-period volatility. Annual origins AND final target dates must be in the same calendar year. Pooled results can cross years. There is no forward252-row screen or annual predictive claim.
9. Compare calendar months and four illustrated windows. These are descriptive selections for communication. Overlapping future windows are dependent and multiple comparisons are exploratory; no significance discovery is claimed.
10. Map all54 old feature identities to plain Thai units, rationale, caveats and figure references. Keep concepts distinct from validated features. No runtime implementation is added to `src/quant/features/gold.py`.

The three-clock sensitivity table uses the intersection of valid rows for all three scenarios, including the outcome. Annual feature sign counts require at least100 daily pairs in a full year; expanded CPI/COT counts do not represent independent releases. Feature metadata selects fixed outcomes return20 and risk5 rather than searching for the highest observed correlation.

## Reproduce

From the repository root:

```sh
MPLCONFIGDIR=/private/tmp/quant_matplotlib .venv/bin/python -B reports/figures/2026-11-17_gold_yearly_distribution/analyze.py
.venv/bin/python -B reports/figures/2026-11-17_gold_yearly_distribution/build_report.py
.venv/bin/python -B reports/figures/2026-11-17_gold_yearly_distribution/verify.py
```

`manifest.json` records input hashes, environment, git identity and output hashes. Source CSVs and prior research bundles remain inputs. `verification.json` records actual local arithmetic and artifact checks; it is not an independent research review.

## Primary source documentation used for interpretation

- [FRED CPI units and frequency](https://fred.stlouisfed.org/series/CPIAUCSL)
- [FRED DFII10](https://fred.stlouisfed.org/series/DFII10)
- [FRED DFF](https://fred.stlouisfed.org/series/DFF)
- [Cboe VIX definitions](https://www.cboe.com/tradable_products/vix/faqs)
- [CFTC report definitions and reference/publication distinction](https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm)
- [World Gold Council, real yields and countervailing demand](https://www.gold.org/goldhub/gold-focus/2025/06/you-asked-we-answered-are-fiscal-concerns-driving-gold)
- [Federal Reserve, identifying monetary policy surprises](https://www.federalreserve.gov/econres/feds/files/2024011pap.pdf)

Web sources explain units and possible channels. All numerical sample results are calculated from the saved local snapshot, not copied from these pages. Market-bar timestamps, actual historical feed receipt and first-release macro values remain unresolved; no scenario is certified point-in-time data.
