# Executive summary: audited TradingView XAUUSD EDA

**UNVERIFIED provenance | TradingView XAUUSD (OANDA-configured) daily close**

**Status: NOT CLEARED for forecasting.** Final documentation is generated, but historical availability remains NOT TESTABLE and the CPI/COT same-reference-period predictive gate remains FAIL. One critical availability issue is unresolved. The audit records 164 PASS, 6 NOT TESTABLE and 1 FAIL; these counts do not constitute global leakage clearance.

The native window contains 2,581 gold bars and 2,580 consecutive-observation returns. Original source labels are preserved; a separate analytical session close is the following calendar day at 17:00 New York. Historical actual holiday closes and vendor finalization are unverified. Native-grain tables are recommended; the wide table excludes all 514 Sunday labels (19.915%), conventionally bars closing Monday.

Gold level stationarity is unsupported under the reported ADF/KPSS specifications. Log returns reject a unit root and do not reject KPSS level stationarity, without proving strict stationarity or stable variance. Log-return sample SD is 1.0137% per native observation and excess kurtosis 6.0328. Squared-return/ARCH diagnostics and rolling volatility support variance dependence, not a selected volatility model.

Silver co-moves contemporaneously with gold (Pearson 0.7831, n=2,580); real-yield changes have Pearson -0.3554 (n=2,384) under a scheduled-release proxy. DXY demonstrates timing sensitivity: +0.0312425 at reference-date 23:59 New York (n=2,513), versus -0.4408829 at 17:00 (n=2,512). The sign difference persists on shared rows. Neither is a verified Yahoo close. No coefficient establishes causality or predictive power.

CPI is monthly (115 paired changes); COT is weekly (520 paired changes), without daily expansion. Their reference-period associations are retrospective and timing-unverified, not available-at-reference-close predictors. The final raw gold/silver bars are conditionally unfinished at fetch under the accepted mapping and are outside the native analysis window.

Recommendations are to authenticate the instrument/unit/quote basis, vendor close/availability clocks, macro/COT release dates and vintages, and historical calendars; then construct a separately named point-in-time feature set. The team must approve target form, forecast origin and the unselected 1/5/20-native-session horizon. Chronological validation, training-only preprocessing, overlap purging and a genuinely unseen evaluation period are required before predictive claims. No model, final target or horizon was created.

See Gold_EDA_Final_Report.html/.pdf, Forecasting_Handover.md, Independent_EDA_Audit_Report.md, Figure_Manifest.csv and Final_Verification.json. All 24 figures come from current corrected stages, not the archive.
