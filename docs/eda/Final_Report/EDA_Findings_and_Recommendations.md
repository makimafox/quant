# Findings and recommendations

**UNVERIFIED provenance | TradingView XAUUSD (OANDA-configured) daily close**

**NOT CLEARED. Critical availability NOT TESTABLE; CPI/COT predictive-availability FAIL remains visible.**

## 1. Target definition remains qualified

Evidence: TradingView XAUUSD; OANDA configured; 99.98% labels at 17:00 NY. Visualization: Figures 1, 3. Recommended implication: Authenticate unit, quote basis and historical feed. These are descriptive findings or acknowledged limitations; no causal or predictive claim is made.

## 2. Wide selection is systematic

Evidence: 514 Sunday labels excluded; 19.915% of native gold bars. Visualization: Figures 2, 20. Recommended implication: Use native sessions; do not define horizons by wide rows. These are descriptive findings or acknowledged limitations; no causal or predictive claim is made.

## 3. Level stationarity is unsupported

Evidence: ADF non-rejection; KPSS rejection in c and ct specifications. Visualization: Figures 9, 14; stationarity tables. Recommended implication: No automatic level correlation or differencing decision. These are descriptive findings or acknowledged limitations; no causal or predictive claim is made.

## 4. Returns are heavy-tailed and risk varies

Evidence: Log-return excess kurtosis 6.0328; ARCH/squared-return rejection. Visualization: Figures 11, 13, 14. Recommended implication: Dependence/regime-aware future evaluation. These are descriptive findings or acknowledged limitations; no causal or predictive claim is made.

## 5. Strong co-movement is not advance prediction

Evidence: Silver contemporaneous Pearson 0.7831; lag 1 0.0153. Visualization: Figures 17, 18, 23. Recommended implication: Separate descriptive and predictive questions. These are descriptive findings or acknowledged limitations; no causal or predictive claim is made.

## 6. DXY interpretation depends on timing

Evidence: +0.031 at 23:59 versus -0.441 at 17:00 NY. Visualization: Figures 20, 24. Recommended implication: Verify clock before any feature claim. These are descriptive findings or acknowledged limitations; no causal or predictive claim is made.

## 7. CPI/COT are retrospective at reference endpoints

Evidence: 115 monthly / 520 weekly pairs; later publication. Visualization: Figures 19, 22, 23. Recommended implication: Predictive-availability criterion FAIL. These are descriptive findings or acknowledged limitations; no causal or predictive claim is made.

## 8. Availability clearance remains open

Evidence: Six NOT TESTABLE checks; one unresolved critical gate. Visualization: Audit disposition and timing ledger. Recommended implication: Do not claim leakage-free or forecasting-ready. These are descriptive findings or acknowledged limitations; no causal or predictive claim is made.

## Unresolved decisions

Instrument/unit/quote authentication; actual availability and revisions; calendar and completed-bar policy; target form; forecast-origin clock; 1/5/20-session horizon; feature eligibility; causal missingness treatment; chronological validation and unseen evaluation period. No decision is made on the team's behalf.