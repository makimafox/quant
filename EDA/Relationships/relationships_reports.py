"""Relationships report rendering. UNVERIFIED provenance; descriptive analysis only."""
import json,html
import pandas as pd

def write_reports(here,root,flag,r,ledger,corr,sens,cpisens,clocks,audit):
    a=json.loads((root/'EDA/Data_Quality/Data_Quality_Results.json').read_text());b=json.loads((root/'EDA/Time_Series/Time_Series_Results.json').read_text())
    def table(df):return df.to_string(index=False,float_format=lambda x:f'{x:.5g}')
    slim=corr[['feature','frequency','n','pearson','spearman','carried_pair_count']]
    measured=corr.set_index('feature')
    findings=[]
    for row in corr.itertuples():
        findings.append(dict(finding=f'{row.feature}: descriptive change association',evidence=f'n={row.n}, Pearson={row.pearson:.5f}, Spearman={row.spearman:.5f}',
          chart='01_gold_association_heatmap.png; 02_daily_scatter.png or 03_native_frequency_scatter.png',
          why_it_matters='Direction/magnitude depends on clock assumptions, transformation and sample; not a price-level correlation',
          forecasting_implication='No predictive claim; validate publication timing and stability before any feature decision',
          next_step='Verify historical availability, then use training-only chronological feature assessment',status='measured coefficient under declared assumptions; provenance/timing UNVERIFIED'))
    findings.extend([
      dict(finding='Sunday-wide selection',evidence=f"Data Quality: {a['excluded_sundays']} of {a['gold_native_rows']} native bars excluded ({a['excluded_percent']:.2f}%)",chart='04_alignment_sensitivity.png',why_it_matters='Wide table removes the bars conventionally closing Monday',forecasting_implication='Wide-row shifts do not represent native gold horizons',next_step='Use native gold session sequence; reconstruct PIT features separately',status='verified exclusion arithmetic; accepted close convention'),
      dict(finding='Opening label versus closing session',evidence=f"Data Quality: {a['ny17_matches']}/{a['raw_gold_rows']} at 17:00 NY; Time Series explicit next-date close mapping",chart='../Time_Series/figures/08_session_intervals.png',why_it_matters='External same-label date can precede gold closing date',forecasting_implication='Date-only merging can change contemporaneous/lag relationships',next_step='Retain original labels and separate derived close/event availability columns',status='supported opening-label hypothesis; actual historical availability unverified'),
      dict(finding='Variance dependence and heavy tails',evidence=f"Time Series: return excess kurtosis {b['log_return_excess_kurtosis']:.3f}; squared-return Ljung–Box and ARCH-LM reject at 5/10/20",chart='../Time_Series/figures/05_rolling_return_volatility.png',why_it_matters='Mean-stationarity diagnostics do not imply constant risk',forecasting_implication='Classical iid uncertainty and one-regime evaluation are unreliable',next_step='Use dependence-aware uncertainty in future work; evaluate regimes chronologically',status='verified Time Series diagnostics; no forecasting model fitted'),
      dict(finding='CPI/COT historical availability missing',evidence='Monthly reference and weekly position dates are stored; per-record release timestamps/vintages absent',chart='03_native_frequency_scatter.png',why_it_matters='Reference-period association can use information published later',forecasting_implication='Lagging by one observation does not certify availability',next_step='Obtain actual release dates/vintages; do not publish these as leakage-safe predictors',status='verified metadata limitation'),
      dict(finding='Unknown-clock sensitivity',evidence='Clock_Proxy_Sensitivity.csv compares declared baseline and alternative clocks for DXY/DFII10/DFF',chart='08_clock_proxy_sensitivity.png',why_it_matters='Different plausible assumptions change which gold interval receives an observation',forecasting_implication='No clock proxy establishes a historical availability bound',next_step='Authenticate vendor and FRED timestamps before selecting a lag',status='assumption sensitivity; not validation of historical clocks')])
    f=pd.DataFrame(findings);f['provenance_status']=flag;f.to_csv(here/'Findings_And_Recommendations.csv',index=False)
    readiness=f'''# Forecasting readiness — Relationships

**{flag}**

## Assessment

| Area | Evidence | Status / required action |
|---|---|---|
| Working instrument | TradingView XAUUSD daily close, OANDA-configured; source unit expected USD/troy oz | Full historical feed, unit and quote basis remain UNVERIFIED |
| Price/return access | 2,581 native bars and 2,580 consecutive gold returns; CSV/SQL reconciled in A | Adequate for descriptive daily research |
| Session mapping | Label date +1 calendar day at 17:00 New York; derived UTC and Bangkok columns | Accepted analytical convention; actual holiday closes and historical dissemination unverified |
| Missing observations | 28 nominal gold-label grid gaps; 111 preserved macro nulls; wide excludes 514 Sunday labels | Verify calendars; preserve missingness, no blanket filling |
| External timings | Timing ledger distinguishes normal scheduled clocks from unknown vendor/release times | None of this snapshot is certified PIT; current schedule is not historical release evidence |
| Frequency mismatch | CPI stays monthly, COT stays weekly; daily changes aggregated only within declared clock windows | Do not count repeated monthly/weekly values as daily independent data |
| Correlations | Returns/changes only, n/carry metadata, native versus wide/shared-row sensitivity, lags 0–5 | Exploratory association; no causal or predictive validation |
| Macro/COT vintages | Per-record releases and revisions missing | Acquire historical vintages and releases before using predictors in a backtest |
| Variance/dependence | B: variance clustering and fat tails; C rolling relationships | Use dependence-aware uncertainty and multiple regimes |
| Clean evaluation | Full historical sample has already been inspected during EDA | Do not describe this whole history as an untouched blind test; reserve a genuinely unseen future sample if needed |

## Horizon discussion — no target selected

| Horizon | Maximum possible origins from 2,581 bars, before lookbacks/timing filters | Implications |
|---|---:|---|
| 1 native trading session | 2,580 | Sensitive to intraday closing differences, spread and exact forecast cutoff; only features released before origin qualify |
| 5 native sessions | 2,576 | Adjacent outcomes overlap; weekly COT timing matters; outcomes crossing validation boundaries must be purged |
| 20 native sessions | 2,561 | Strong overlap, fewer independent outcomes; approximately monthly scale does not make reference-month CPI contemporaneously available |

These counts are upper bounds, not independent sample sizes. A non-overlapping schedule would yield far fewer origins (roughly the usable history divided by the horizon). Do not finalize close, return, direction, loss function or horizon from the largest in-sample correlation. Agree the research objective and forecast-origin clock first. Native gold session count defines a horizon; five retained wide rows are not five native sessions.

## Required evaluation design

1. Use chronological expanding/rolling walk-forward training and validation, followed by a locked evaluation period. Never randomly split time-series rows.
2. At each origin require **actual historical availability timestamp <= origin cutoff**, including vendor delays and vintage status. The Relationships clock proxies are not substitutes for this gate.
3. Refit imputation/scaling, transformation selection, feature selection, lag selection and any tuning within training folds only. Fit no preprocessing on the full sample for evaluation.
4. Purge training outcomes whose measurement windows cross into validation. Set separation from label-window overlap, not an arbitrary fixed wide-row count. State the treatment of overlapping test outcomes and use dependence-aware error intervals.
5. Compare a prespecified simple baseline in future modeling; report results by regime and horizon, including forecast error magnitude and uncertainty. No such model or forward target was built here.
6. Treat choosing features after viewing all EDA charts as exploratory. The inspected sample cannot simultaneously serve as a pristine confirmatory test.

## Decision

Descriptive computations across A/B/C have been executed. **Independent audit clearance is qualified: the critical historical-availability check is NOT TESTABLE and forecasting use is BLOCKED. The EDA is not certified fully complete or leakage-free.** Required missing evidence: qualified historical feed/price specification; true close and dissemination times; DXY vendor close convention; historical rate releases/vintages; CPI and COT release dates; holiday/early-close calendars; agreed forecast origin, horizon and objective. No target or horizon is finalized and no forecasting model is trained.
'''
    (here/'Forecasting_Readiness_Report.md').write_text(readiness,encoding='utf-8')
    rules=f'''# Relationships alignment rules

**{flag}**

Gold uses Time Series's unchanged source labels plus a separate derived close on the following calendar day at 17:00 New York. All daily matching below uses UTC instants derived from declared clocks, not equality of label dates.

{table(ledger)}

## Native daily rule

Compute each market log return (silver/S&P/DXY, percent), VIX point change, and rate percentage-point change on its own native consecutive rows **before** alignment. Do not skip a macro null and silently difference across it. Assign each additive native change to the first gold cutoff at or after its declared event-clock proxy. Require the proxy in `(previous gold close, current gold close]`. Sum multiple fresh changes in the same gold interval; if any constituent change is missing, the interval feature is missing. If there is no fresh source event, the feature is missing, not zero or carried. Equal-cutoff silver values are contemporaneous descriptive, not known before that cutoff.

Rate changes and aggregated rate changes are rounded to 10 decimal percentage-point places, far below the source reporting precision, to eliminate binary floating-point noise in economically tied changes before Spearman ranking. Other transformations retain native numeric precision. Verification reads CSV floats with round-trip precision so serialization does not alter ranks.

Current normal close/release conventions support the proxy clocks, not historical Yahoo/FRED finalization. Every actual historical availability field is blank. DXY 23:59 is an explicit day-end stress assumption, **not** its asserted close or a proven conservative bound. The DFF next-weekday 09:00 proxy omits historical holiday calendars and does not authenticate FRED weekend-reference publication semantics. DFII10 H.15 16:15 is a scheduled publication proxy, not historical FRED release time. Alternative clocks are assumption sensitivities, not uncertainty bounds or certified information sets.

The external change's start is its prior native event clock; it may differ from the previous gold close (e.g. S&P 16:00 versus gold 17:00). Fresh-event aggregation improves clock placement but cannot create perfectly matched intraday return windows. Intraday data would be required for exact common start/end prices. Audit files retain event counts, constituent dates, external start clocks, last-event clock, and time to gold cutoff. Event-clock agreement alone does not prove publication availability.

## Existing wide comparison

Retain the existing source selection and exclusion pattern. Convert stored gold native return via the Time Series reference, not by differencing a Sunday-filtered price series. For each external source observation selected by the wide table, look up its **native** log return/change; on carried rows the selected native change is reused. Do not create a synthetic zero by differencing an unchanged wide level. Comparison therefore tests source-date selection, excluded rows, carries **and** fresh-event aggregation, not clock placement alone. Full-sample comparisons show all differences; shared-valid-gold-row comparisons control row membership, but interval coverage and source timing can still differ. Sample counts and carry counts accompany coefficients.

## CPI

One row per reference month. CPI monthly log changes use consecutive monthly values, preserving the source-null month and the next month's undefined change. Gold monthly returns use the last observed **derived NY close** in consecutive calendar months. Exclude the incomplete final gold month; the first available month has no return. CPI release dates are unavailable, so same-reference-month results are retrospective descriptive, not information available in that month. Monthly lags 0–5 are reference-month lags, never daily lags.

The wide CPI sensitivity is also **monthly**: choose each derived-close month's last retained wide row and compute monthly gold/CPI changes. Repeated CPI reference months, skipped-null flags and monthly sample size are saved. Its monthly carry flag is true if the original skipped-null flag is true, the CPI reference month repeats, or the selected reference month is older than the gold endpoint month. The original flag alone only means skipped-null-period and would undercount stale monthly selections. It is not a daily CPI correlation. COT has no existing-wide counterpart; report N/A rather than fabricate one.

## COT

One row per native report. Map the report **reference** endpoint to 17:00 New York and require an exact derived gold close at that endpoint; no backward/as-of price carry. Compare weekly net-position/open-interest changes with gold returns between these reference endpoints. Keep only report intervals of 6–8 calendar days; any absent gold endpoint makes the pair missing. The reference endpoint is a diagnostic convention, not the exact futures position-capture time. Tuesday positions are generally published later (Friday 15:30 ET); historical dates are missing. All results remain timing-unverified even when an earlier report-observation lag is used. Lags 0–5 count reports, not gold sessions or publication weeks.

## Correlation and lag conventions

All coefficients use returns/changes, never price levels. Pearson measures linear association; Spearman measures ranked monotonic association. No iid p-values, confidence bands or causal claim. No searched negative lags. The prespecified set is 0–5: correlate gold return at slot t with external change at t-k. Positive k does not guarantee availability for CPI/COT or unknown clocks. Keep missing slots on the gold/month/report grid **before** shifting; never compress valid pairs then lag them. No prediction target is constructed by this diagnostic.

Rolling Pearson: 252 gold slots/minimum 126 valid pairs for daily variables; 36 months/minimum 24 pairs for CPI; 52 reports/minimum 40 pairs for COT. Count valid pairs within each window; keep undefined constant-series correlations missing. No carrying or interpolation in rolling results. Optional bootstrap, structural-break and calendar-effect tests are not run.
'''
    (here/'Alignment_Methodology.md').write_text(rules,encoding='utf-8')
    summary=f'''# Relationships executive summary

**{flag}**

Relationships uses the accepted Time Series derived gold close and retains all {r['gold_native_bars']} native bars. Relationships are descriptive and timing-unverified. Historical availability is not authenticated for any complete pair; assumed event clocks are explicitly documented, not presented as actual release timestamps. **Independent audit: the critical availability gate remains NOT TESTABLE. No leakage-free forecasting clearance or unqualified EDA completion is claimed.** See Leakage_Eligibility.csv and ../Audit/Independent_EDA_Audit_Report.md.

## Main measured associations

{table(slim)}

These are returns/changes correlations. Daily native samples sum only fresh native changes inside declared gold cutoff intervals. CPI stays monthly and COT stays weekly. All native correlations exclude carried-forward values. The existing wide sensitivity deliberately includes its carried source selections where present; counts and shared-row results are separate.

Silver has a substantial contemporaneous association (Pearson {measured.loc['silver','pearson']:.3f}, Spearman {measured.loc['silver','spearman']:.3f}, n={int(measured.loc['silver','n'])}) under the shared session convention. This is co-movement at the same cutoff, not advance knowledge. Real-yield changes have a negative association under the scheduled-release proxy (Pearson {measured.loc['real_yield','pearson']:.3f}, n={int(measured.loc['real_yield','n'])}), but clock sensitivity limits a predictive interpretation. S&P, VIX, DFF and baseline-proxy DXY coefficients are smaller in magnitude in this sample; no hypothesis test establishes their predictive value.

COT net-position changes are positively associated with same-reference-week gold returns (Pearson {measured.loc['cot_net_change','pearson']:.3f}, Spearman {measured.loc['cot_net_change','spearman']:.3f}, n={int(measured.loc['cot_net_change','n'])}). Positions may respond to prices, prices may respond to flows, or both may share other drivers; the analysis does not identify causality. Later publication means this contemporaneous association is not an available Tuesday predictor. CPI's monthly coefficient (Pearson {measured.loc['cpi_mom','pearson']:.3f}, n={int(measured.loc['cpi_mom','n'])}) is a reference-period retrospective result, not a release-day surprise relationship.

## Alignment sensitivity

{table(sens[['feature','alignment','n','pearson','spearman','carried_pair_count']])}

Shared-row comparisons control sample membership but do not remove different endpoint windows or fresh-event aggregation. A material coefficient difference is evidence of sensitivity to preparation, not proof that one unknown historical clock is correct. Silver is a useful alignment control because it shares gold's accepted session convention; other instruments can be affected by one-day label-versus-close differences.

Monthly CPI comparison (not a daily expansion):

{table(cpisens[['alignment','n','pearson','spearman','carried_pair_count']])}

The wide monthly CPI series repeats its selected reference month {r['cpi_wide_repeated_reference_months']} times. The source-null month and delayed or skipped observations require release metadata; a zero change in repeated monthly wide values is not a new observed CPI release. COT is absent from the wide table, so there is no legitimate wide COT comparison.

## Timing-clock sensitivity

{table(clocks[['feature','clock_scenario','n','pearson','spearman']])}

These are alternative assumptions, not verified availability bounds. In particular, the exact historical Yahoo DXY close is unknown. The data cannot resolve before/after gold close solely from its midnight timestamp. Rate release schedules do not supply historical FRED vintages.

## Combined A/B/C findings

- A: target remains TradingView XAUUSD (OANDA-configured), with historical provenance, unit and quote basis unverified. {a['ny17_percent']:.2f}% of raw labels support 17:00 New York opening labels; the Thanksgiving exception is retained.
- A: {a['excluded_sundays']} Sunday-labeled bars ({a['excluded_percent']:.2f}%) are excluded by the wide table's real-yield rule. Native alignment retains the conventionally Monday-closing bars.
- B: price/log-price evidence argues against level/trend stationarity under tested specifications; log returns reject an ADF unit root and do not reject KPSS level stationarity. This is not strict-stationarity proof.
- B: heavy-tailed returns and variance clustering matter for inference and evaluation. Rolling-volatility peaks are not formal break-date estimates.
- C: effect sizes, rank agreement, rolling correlation and lag panels describe conditional associations. No claim of significance, causation, alpha or successful prediction is made.
- C: prespecified positive-lag results do not reproduce the strongest same-period associations. Silver Pearson falls from 0.783 at lag 0 to 0.015 at lag 1; real-yield change goes from about -0.355 to -0.036 under the baseline clock; COT net change goes from 0.516 to -0.013 at one report lag. These measured contrasts do not establish absence of nonlinear predictability or validate release timing. The complete 0–5 Pearson/Spearman table includes sample counts; no lag was selected as a forecasting feature.
- C: CPI reference-month and COT report-week values were not generally available at their reference endpoints. These coefficients cannot be used as leakage-safe predictive evidence.

## What remains unresolved

Historical qualified feed and quote basis; vendor completed-bar timing; exact DXY index close; actual FRED releases/vintages; CPI/COT release dates; historical holiday/early-close calendars; forecast origin, target definition and horizon. Forecasting is not point-in-time ready. See Forecasting_Readiness_Report.md for 1/5/20-session implications and chronological evaluation requirements. No horizon was chosen and no forecasting model was trained.

## Verification and next review

Native, monthly and weekly pair files retain alignment metadata and missing values. Per-pair n and carry status, rolling counts, lag sample counts and clock sensitivities are exported. Relationships notebook/report outputs are checked together, and earlier-stage/source hashes are preserved. Relationships descriptive computations have executed; critical leakage clearance remains unresolved. Optional block-bootstrap, structural-break and calendar-effect tests were not run. Independent audit corrections: numeric CSV inputs use round-trip precision; a per-feature leakage gate explicitly blocks predictive reuse of timing-unverified pairs. Contemporaneous CPI/COT cannot satisfy the same-reference-endpoint predictive availability requirement.

## Evidence sources for normal timing conventions

- NYSE normal cash session: https://www.nyse.com/trade/trading-information
- Cboe VIX calculation context: https://www.cboe.com/insights/posts/what-the-vix-and-vix-1-d-indices-attempt-to-measure-and-how-they-differ/
- ICE dollar-index identity (not Yahoo close certification): https://www.ice.com/fixed-income-data-services/index-solutions/currency-indices
- H.15 scheduled publication: https://www.federalreserve.gov/releases/h15/
- NY Fed EFFR publication convention: https://www.newyorkfed.org/markets/reference-rates/effr
- BLS reference-month/release distinction: https://www.bls.gov/news.release/cpi.htm
- CFTC usual Tuesday-reference/Friday-release schedule: https://www.cftc.gov/MarketReports/CommitmentsofTraders/ReleaseSchedule/index.htm

These current general sources do not supply per-record historical availability, vendor delays, holiday exceptions or vintages in this repository.
'''
    (here/'EDA_Executive_Summary.md').write_text(summary,encoding='utf-8')
    title='TradingView XAUUSD — Relationships relationship analysis and synthesis'
    sections=['<h1>'+title+'</h1><p><strong>'+html.escape(flag)+'</strong></p>']
    for heading,text in [('Executive summary',summary),('Alignment methodology and limitations',rules),('Forecasting readiness',readiness)]:sections.append('<h2>'+heading+'</h2><pre style="white-space:pre-wrap">'+html.escape(text)+'</pre>')
    for heading,df in [('Timing ledger',ledger),('Measured associations',slim),('Alignment sensitivity',sens),('CPI monthly sensitivity',cpisens),('Clock scenarios',clocks),('Findings and recommendations',f)]:sections.append('<h2>'+heading+'</h2>'+df.to_html(index=False,float_format=lambda v:f'{v:.6g}'))
    for fig in r['figures']:sections.append('<h2>'+html.escape(fig)+'</h2><img style="max-width:100%" src="figures/'+fig+'">')
    (here/'Gold_Relationships_Report.html').write_text('<!doctype html><html><head><meta charset="utf-8"><title>Relationships | UNVERIFIED provenance</title><style>body{font-family:Arial;max-width:1400px;margin:30px auto;padding:15px}table{border-collapse:collapse;display:block;overflow:auto}td,th{padding:5px;border:1px solid #ccc}pre{font-family:inherit}</style></head><body>'+''.join(sections)+'</body></html>',encoding='utf-8')
