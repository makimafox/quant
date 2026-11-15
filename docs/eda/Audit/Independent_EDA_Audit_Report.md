# Independent EDA audit — Data Quality, Time Series and Relationships

**UNVERIFIED provenance | TradingView XAUUSD (OANDA-configured) daily close**

**Overall clearance: NOT CLEARED.** Numerical/reproducibility checks pass after corrections, but one critical information-availability requirement remains **NOT TESTABLE**. The EDA is not certified fully complete or leakage-free for forecasting. No model has been trained and no final target/horizon selected.

## Audit approach

The auditor rebuilt sessions/returns from native cleaned source snapshots rather than importing any stage's calculation functions. Gold closes were reconstructed with Python `datetime`/`zoneinfo`; event allocation used `bisect_left`, independently of Relationships's merge-asof implementation. Descriptive moments used NumPy/SciPy, rolling values used explicit windows, ACF used direct covariance dot products, PACF used independent Toeplitz solves, Ljung–Box used its Q formula and ARCH-LM used an explicit auxiliary least-squares regression. ADF/KPSS were independently called with the reported settings using the same vetted statistical library; this checks implementation/results, not a second independent library implementation of those tests. Pearson used NumPy covariance and Spearman ranked arrays. All daily, monthly and weekly correlations, wide/shared-row comparisons, lags 0–5, and rolling correlations were recomputed from source arrays.

Original EDA deliverables are preserved in Original_Deliverables.zip. All three saved notebooks (not merely replacement scripts) were cleared and executed in separate fresh kernels from their own stage directories. Before/after source hashes protect 49 original data, pipeline, configuration and legacy-notebook files. Data Quality also performed read-only live warehouse reconciliation; there were no warehouse writes. No credentials were copied into the archive or audit outputs.

## Status summary

status           FAIL  NOT TESTABLE  PASS
category                                 
DXY                 0             0     2
integrity           0             0     1
leakage             1             2     2
quality             0             1     8
relationships       0             0    96
reproducibility     0             0     7
session             0             0     1
statistics          0             1    39
target              0             2     5
visualization       0             0     3

PASS means the specified test or disclosure passed; it does not grant global PIT certification. FAIL means the stated criterion is false (notably treating retrospective CPI/COT as available predictors). NOT TESTABLE means required evidence or an executed model/test is absent. Low-priority optional tests were not run by prior authorization. Individual priorities indicate consequence if failed; PASS rows are not defects.

## Target/data verification

The intended target is TradingView XAUUSD daily `close`, with code configured for OANDA. Historical qualified feed identity, bid/ask/mid basis and expected USD/troy-ounce specification remain unverified. It is not interchangeable with archived GC=F futures or COT contracts. Source gold has 5,000 raw bars, 2007-07-15–2026-11-03. The native published gold window has 2,581 bars (2016-11-02–2026-11-02), with derived close dates 2016-11-03–2026-11-03 and 2,580 native returns. Frequency is native daily-session observations, not equal elapsed calendar time. Source labels are unchanged.

The accepted close mapping is **label calendar date +1 day at 17:00 America/New_York**, localized before UTC conversion. It is used in daily gold cutoffs, CPI month-end grouping and exact COT reference endpoints. Existing-wide joins intentionally retain the old label/source-selection method solely as a sensitivity comparator, not as the corrected native join. Original timestamps agree with 17:00 NY on 4,999/5,000 rows. The 2024-11-28 18:00 NY exception is kept, not repaired. Historical early-close authentication remains NOT TESTABLE.

## DXY — independently reproduced

      clock_assumption                 sample    n   pearson  spearman
reference day 23:59 NY   full scenario sample 2513  0.031243  0.056588
reference day 23:59 NY shared valid gold rows 2445  0.034971  0.061465
reference day 17:00 NY   full scenario sample 2512 -0.440883 -0.467977
reference day 17:00 NY shared valid gold rows 2445 -0.443048 -0.471729

At **23:59 reference-date New York**, the event occurs after that calendar day's gold 17:00 cutoff and is allocated to the next eligible gold close. At **17:00 on the reference date**, it can enter the same-date cutoff (equality allowed). The source label is never changed; the event proxy changes. The opposite signs remain on 2,445 shared valid gold rows, so sample membership alone does not explain the effect. Neither scenario establishes the true Yahoo index close or availability; no futures settlement time was substituted. Independent_Event_Assignments.csv exposes the full allocations.

## Data-quality and statistical findings

- Missingness, duplicate keys, invalid/domain values, source-null counts, Sunday exclusions, IQR counts and reported percentages were checked against native records. Metadata and historical-calendar assertions were reviewed separately where a numeric count cannot resolve their meaning. Quality categories overlap and must not be summed as unique affected records.
- Macro nulls remain 111 (110 DFII10, one CPI); no blanket imputation or deletion. All 514 Sunday labels are excluded by the existing wide real-yield rule, 19.9148% of native gold observations. This is systematic alignment selection, not proof that the bars are erroneous.
- The 28 nominal-grid absences are not certified genuine missing bars; holidays/early closes remain unresolved. Zero index volume is not automatically bad data or traded volume.
- The final raw gold/silver label (2026-11-03) maps to a close after its fetch under the accepted convention, so it is conditionally unfinished at ingestion. It is outside the native analysis window. A new Data Quality diagnostic and quality flags record this; no source observations were changed or dropped.
- Constant zero-volume series now have undefined skewness/kurtosis. Tiny VIX Spearman differences caused by numeric CSV parsing are corrected using round-trip source parsing; no price correction or invented observations were made.
- Simple/log returns and elapsed time, all 20/60/252 rolling means/SD, ADF/KPSS statistics/p-values/critical values/lags, ACF/PACF, Ljung–Box, ARCH-LM and Holm corrections agree with independent recomputation. Price/log-price nonstationarity interpretation is supported under the stated specifications; log-return tests do not prove strict stationarity or constant variance. ADF price lag selection reaches the candidate cap; finite-sample and specification uncertainty remain.
- Squared-return persistence, ARCH diagnostics and rolling volatility support variance dependence; no formal break date or calendar effect was established. Heavy tails and heteroskedasticity limit classical p-values. No level correlations are used as predictive evidence. COT same-week co-movement may reflect prices affecting positions or shared drivers; causality is unidentified.
- Nonstationary-level ACF/PACF shading was removed. Return bands remain explicitly nominal and non-robust. Scatter/heatmap counts, missing-slot rolling grids and native monthly/weekly units agree with source-first computations. The visualization log and contact sheets record the review scope; true economic units and historical availability are not established by chart labels.

## Leakage and validation verdict

**The requested confirmation that every external value was already available at gold close cannot be made.** Proxy times within a cutoff are not publication evidence. DXY close time is unknown; FRED releases/vintages are missing; next-weekday DFF assumptions do not encode historical release holidays. Silver equality at close is contemporaneous, not knowledge before the close. Historical Yahoo finalization/revisions are not retained.

CPI reference-month and COT Tuesday-reference correlations are explicitly retrospective/timing-unverified. Published schedules indicate these quantities generally become public later; they **FAIL** a same-reference-endpoint predictive-availability gate. This does not invalidate retrospective EDA, and no such model is trained. Earlier-reference lags alone cannot authenticate the actual release or vintage available at a forecast origin. All nine feature types are blocked from certified predictive reuse in Relationships/Leakage_Eligibility.csv.

Chronological walk-forward splitting, training-only preprocessing and label-overlap purging are documented: **PASS as a design**. Actual chronological predictive validation is **NOT TESTABLE**, because no model/split/target has been executed. Random splitting was not used in these stage notebooks. The already-viewed historical sample is not an untouched confirmatory test. The 1/5/20-native-session discussions are design alternatives, not targets that were constructed.

## Corrections and remaining issues

 id severity       status                                                                                      issue                                                                                                                                                         correction_made                                                                                                                remaining_limitations
I01 Critical NOT TESTABLE                        Historical availability cannot be certified for the external values                           Added Relationships/Leakage_Eligibility.csv; all predictive use BLOCKED; removed unqualified completion wording; retained descriptive results                           Requires external historical releases, vintages and verified vendor clocks; cannot repair within EDA alone
I02     High         FAIL CPI/COT same-reference-period coefficients are not available-at-reference-close predictors                                                       Explicitly blocked predictive reuse; preserved timing-unverified/reference-period analysis and no daily expansion         Retrospective correlations remain valid descriptions; gate still fails if repurposed as contemporaneous forecasting features
I03   Medium         PASS                                         Constant-series skewness/kurtosis reported as zero                                Data Quality now exports NaN/blank skewness and excess kurtosis for constant series; explanatory note added; notebook/report regenerated                                                  Zero-volume economic meaning remains source-specific; no volume deletion/imputation
I04   Medium         PASS                                       CSV parsing changed tiny VIX ties and Spearman ranks                                                 Round-trip numeric CSV parsing in all three analysis modules; all coefficients independently recomputed and regenerated                                     Results are numerical snapshot descriptions, not statistical significance or predictive evidence
I05   Medium         PASS                Nominal ACF/PACF bands on nonstationary levels can invite invalid inference        Removed level-panel shading; retained function-generated CSV limits with explicit non-inferential label; return bands remain nominal/heteroskedasticity-unrobust                                                           No robust/bootstrap inference performed; level ACF/PACF remain descriptive
I06   Medium         PASS                       B/C notebook cwd assumptions made direct directory execution fragile               B/C generator and saved notebook source now discover repository ancestors; all three saved notebooks executed from their own directories in fresh kernels                                              Execution still requires the repository data and current project dependency environment
I07     High NOT TESTABLE        Qualified feed, unit, quote basis and actual historical close specification missing                                                             UNVERIFIED flag retained; audit distinguishes accepted mapping from actual bar-close/dissemination evidence                                                     No row-by-row historical vendor authentication or unit/quote-basis specification
I08   Medium NOT TESTABLE                                   Historical holiday/early-close classification incomplete                                                                    Kept holiday/unclassified descriptions and original observations; no fabricated fills or date shifts                                              Cannot certify 17:00 as true close on every holiday or call every grid gap missing data
I09   Medium NOT TESTABLE                                  Actual chronological out-of-sample performance not tested                                                         Retained chronological walk-forward/purge requirements and warning that viewed history is not an untouched test                                        Predictive performance cannot be certified; no random split or target construction introduced
I10     High         PASS                         DXY sign sensitivity could be misread as evidence for a true clock                           Published independent event assignments and full/shared-sample scenarios; neither clock certified; no coefficient chosen as predictive result                                                     Unknown actual Yahoo DXY index close; no substitution of futures settlement time
I11      Low         PASS                 Low-frequency rolling date labels crowded; lag panels had unequal y ranges                             Relationships low-frequency rolling plots use two-year ticks; all lag panels fixed to [-1,1]; corrected notebook/figures/report regenerated                                                 These are descriptive point estimates without dependence-robust confidence intervals
I12   Medium         PASS                          Latest raw gold/silver bars conditionally unfinished at ingestion Added Data Quality raw-bar completion diagnostic and quality rows; no raw deletion or shift; independently verified all native gold bars precede fetch under convention Condition relies on accepted mapping; true vendor close unverified; future raw-history reuse must enforce completed-bar availability

All edits and regenerated artifacts are confined to EDA/. Correction_File_Manifest.csv lists every changed pre-audit deliverable with old/new hashes; the original versions remain in the archive and earlier stage files were not deleted. The directory-portability correction was tested from each notebook's own folder. Numerical corrections update the notebooks, CSVs and reports consistently. Existing stage-local verification JSON files are historical execution records; this audit's fresh-kernel and independent numerical records are authoritative for the audited revision.

## Consolidated deliverables

- Consolidated_EDA_Report.html: audit verdict plus corrected A/B/C HTML bodies and all 24 linked figures.
- Consolidated_Data_Dictionary.csv and Consolidated_Data_Quality_Report.csv: native and derived fields/quality issues; issue rows overlap.
- Audit_Checks.csv: every check marked PASS, FAIL or NOT TESTABLE.
- Audit_Issues_And_Corrections.csv and Correction_File_Manifest.csv: issues, severity, evidence, fixes, limitations and exact changed files.
- DXY_Independent_Recomputation.csv, Independent_Event_Assignments.csv and Independent_Stationarity_Results.csv: independent numerical evidence.
- Notebook_Reproducibility.json, Pre_Audit_Source_Hashes.json, Deliverable_Inventory.csv and Original_Deliverables.zip: reproducibility and preservation evidence.

## Required closure before forecasting clearance

Obtain authenticated historical instrument/unit/quote metadata, actual vendor bar-close/finalization times, original release timestamps and vintages for FRED/CPI/COT, and historical gold/release calendars. Rebuild a separately named PIT feature set with availability <= each forecast origin. Agree the origin/target/horizon and execute chronological evaluation. Until that evidence exists, the critical availability issue remains unresolved; **no unqualified completion or leakage-free claim is approved**.

## Primary method/timing references

- [ADF documentation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html): unit-root null under selected deterministic specification.
- [KPSS documentation](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.kpss.html): stationarity null and bounded table p-values.
- [NY Fed EFFR](https://www.newyorkfed.org/markets/reference-rates/effr): prior-business-day publication convention, not this snapshot's historical availability record.
- [CFTC release schedule](https://www.cftc.gov/MarketReports/CommitmentsofTraders/ReleaseSchedule/index.htm): usual Tuesday references and later Friday publication, with holiday delays.

Current documentation is supporting context, not replacement historical per-record metadata.
