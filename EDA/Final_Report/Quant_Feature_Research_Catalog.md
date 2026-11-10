# Quant feature research catalog

**Status: research hypotheses only. Forecasting remains NOT CLEARED.** This catalog turns the audited EDA into candidate feature families for analyst review. It does not approve a target, horizon, feature set, or model. Every candidate remains blocked for prediction use until historical availability and leakage checks pass.

## Evidence base and rules

Use this catalog with the [Complete EDA Compendium](../../output/pdf/Complete_EDA_Compendium.pdf), the [forecasting handover](Forecasting_Handover.md), the [final findings](EDA_Findings_and_Recommendations.md), [financial EDA knowledge](../../docs/01_EDA_AND_STATISTICS.md), [model and trading knowledge](../../docs/02_MODELS_AND_TRADING.md), and the active source/schema documents in `src/quant/data/docs/`.

The primary descriptive series is native `market_prices` XAUUSD `close` by `trade_date` (2,581 bars, 2,580 native-observation returns). The instrument's unit/quote basis and historical feed identity remain unverified. `quant_daily_features` is an exploratory alignment table: it drops 514 Sunday gold labels and must not define the gold sample or horizon. Macro and COT features must remain at their native observation frequencies; repeated values in a daily join are not new observations.

Known EDA evidence supports asking questions, not asserting forecasting value: native gold log returns have 1.0137% standard deviation and 6.0328 excess kurtosis; squared-return diagnostics indicate volatility dependence. Contemporaneous silver co-movement (Pearson 0.7831) largely disappears at one gold-session lag (0.0153). DXY correlation changes sign under 17:00 versus 23:59 New York timing proxies. Real-yield and COT same-reference-date relationships weaken substantially at lag one. CPI/COT same-reference-period predictive use is explicitly FAIL. Historical availability is NOT TESTABLE.

## Candidate inventory

| Candidate family | Proposed definition (native grid) | Source and grain | EDA motivation | Availability / leakage gate | Research status |
| --- | --- | --- | --- | --- | --- |
| Gold return history | Log return `log(close_t / close_{t-1})`; candidate lags and trailing summaries over 20, 60, or 252 **native observations** | XAUUSD market bars, one symbol/session | Returns are more appropriate than nonstationary levels for initial relationship questions; weak linear return autocorrelation remains a hypothesis to measure | Authenticate completed-bar time and forecast-origin cutoff. Build lag/window values from observations available before the origin; retain elapsed hours across weekends and holidays | Candidate; prediction use blocked |
| Gold risk state | Trailing standard deviation of native returns; optionally trailing absolute/squared-return summaries | XAUUSD market bars, one symbol/session | Heavy tails and squared-return dependence motivate volatility-state research | Define window and warm-up rules before evaluation; calculate causally from past returns only. Do not treat 252 observations as 252 calendar days | Candidate; prediction use blocked |
| Cross-market returns | Native-session silver and S&P log returns; define alignment and return interval explicitly | XAGUSD and `^GSPC`, each native market sessions | Silver's contemporaneous correlation is high but its lag-one correlation is near zero, showing timing sensitivity | Verify historical availability/finalization and product calendars. Align by actual interval and availability, not same date label alone. Do not synthesize closed-day returns | Candidate; prediction use blocked |
| Index / volatility changes | DXY close-to-close return; VIX point change (and, separately, any justified percentage transform) | `DX-Y.NYB`, `^VIX`, native source sessions | DXY result changes sign with the chosen New York cutoff; VIX is an index and its volume is not meaningful traded volume | Historical close clocks/finalization are unknown. Resolve clocks and missing sessions before use; never choose a clock by desired association | Candidate; prediction use blocked |
| Rates | DFII10 and DFF first differences in percentage points, with observation date and age retained | FRED macro observations; DFII10 weekdays, DFF calendar days | Real-yield change has a descriptive contemporaneous relationship that weakens at lag one | Obtain historical release times/vintages and source availability. Keep source null distinct from absent rows. Any carry rule must be explicitly bounded and point-in-time | Candidate; prediction use blocked |
| CPI | Potential inflation/change transforms on CPI's monthly observation grid | CPIAUCSL, monthly | Monthly CPI association is weak and reference month is not its publication date | Exact historical releases and vintages required. Same-reference-period prediction use FAIL; never replicate a monthly value as independent daily information | Blocked pending release/vintage evidence |
| COT positioning | Net speculative position, changes, or a denominator-based normalization defined on report dates | Gold CFTC COT, weekly reports | Same-reference-week correlation is descriptive and substantially different at a report lag | Tuesday position reference is generally published Friday; actual historical release timestamps and revision policy required. Do not treat weekly repeats as daily samples | Blocked pending release evidence |

“Candidate” means a question worth evaluating, not an eligible production feature. All rows are currently BLOCKED for prediction use by the audited `Leakage_Eligibility.csv` gate. The available EDA does not show that any feature improves a forecast or a trading decision.

## Required analyst workflow before model research

1. Resolve instrument/feed, unit, quote basis, completed-bar and forecast-origin definitions. Keep the native XAUUSD session series as the analysis base.
2. For each candidate, record source key, native frequency, formula, units, missingness mechanism, source date, `available_at` evidence, transformation, age/carry policy, and any revision risk. Do not infer publication time from observation date.
3. Decide the prediction target and horizon explicitly with the project owner. None is selected here. Build outcomes from an attainable execution convention, not an assumed same-close fill.
4. Freeze a per-feature point-in-time eligibility rule. Exclude any feature whose historical availability cannot be demonstrated at each origin; a fixed one-row shift is not sufficient evidence.
5. Compare simple baselines in chronological walk-forward folds with training-only transforms, purge overlapping outcome windows where required, and keep an untouched or prospective period for confirmation. Report uncertainty, turnover and cost-adjusted results if a trading policy is later approved.

## Source pointers

- `output/pdf/Complete_EDA_Compendium.pdf` — consolidated analysis, audit, data dictionary, and predictive-eligibility evidence.
- `EDA/Final_Report/Forecasting_Handover.md` — target mapping, data caveats, feature proposals, availability gate, and unresolved decisions.
- `EDA/Final_Report/EDA_Findings_and_Recommendations.md` — key audited findings and restrained implications.
- `src/quant/data/docs/database_schema.md` and `src/quant/data/docs/data_sources.md` — active warehouse grain and source inventory.
- `docs/01_EDA_AND_STATISTICS.md` and `docs/02_MODELS_AND_TRADING.md` — project research workflow and time-aware modeling constraints.
