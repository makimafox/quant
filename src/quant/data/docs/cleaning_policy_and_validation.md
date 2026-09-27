# DE cleaning policy, validation, and implementation spec

> **Archive — not the current cleaning contract.** This document records the older 32-source
> design and historical validation. The current `re-ingestion` pipeline uses 9 raw sources,
> preserved macro source-null rows, bounded last-known features on gold sessions, a dynamic ten-year
> window, and 0 nulls in the gold-session wide/market/COT CSVs (macro `value` may be null). Use
> [current pre-clean analysis](../raw/raw_data_profiling/pre_clean_raw_data_analysis.md),
> [cleaning pipeline summary](cleaning_pipeline_summary.md), the code in
> `src/quant/data/pipeline/clean_pipeline.py`, and `cleaned/quality/clean_run_manifest.json`
> for the active rules and counts. Claims below about the 32-source dataset, complete-case
> market filtering or older 32-source counts do not describe the current implementation.

**Historical implementation status (earlier local snapshot): CLEAN and a four-table warehouse
migration were run and checked then; the current 2026-09-27 CSVs were re-cleaned. The local
PostgreSQL warehouse initially contained the older 32-source schema; it was backed up and its
four active tables were migrated to the current 9-source contract.** The first part retains measurements of the *previous*
pipeline as a historical baseline; §14–16 describe the implemented rules and verification.
Baseline counts must not be confused with current output counts or PIT-safe model results.

**Current `re-ingestion` branch note:** the active runtime contract consumes 9 core raw files
(5 market, 3 FRED and 1 CFTC). This document preserves the earlier 32-source audit as
historical context; use [`data_sources.md`](data_sources.md), [`database_schema.md`](database_schema.md)
and `quality/clean_run_manifest.json` for the current branch's source allowlist and metrics.

It covers the 32 local raw CSVs (10 yfinance market, 21 FRED, 1 CFTC). The deliverable is **three
source-clean long tables that preserve real source gaps, plus one complete-case daily EDA table**
with zero nulls in *every exported column* over at least ten calendar years. The EDA table is
anchored to `XAUUSD` (Spot Gold via TradingView OANDA feed), whose price remains USD per troy ounce. The longer-term research question is
the **next actual gold trading-session close price in USD/troy oz**, not direction or return, but
CLEAN does not create its target, select a model, or certify a
point-in-time backtest. A separate fifth model matrix is **not** part of this rebuild. One
non-warehouse exclusion audit file records dates omitted from the EDA table.

The zero-null guarantee applies to the **fourth table only**. The three source-clean tables must
retain authentic nulls, including 7,204 FRED cells in the saved snapshot. Removing that evidence
or assigning a synthetic numeric value would make the result less trustworthy. CLEAN handles
missingness by selecting a supported feature set, bounded carry where justified, and documented
row exclusions, not by making all 32 raw series appear complete.

Saved-snapshot counts come from
[`raw_data_quality_profile.ipynb`](../raw/raw_data_profiling/raw_data_quality_profile.ipynb) or
read-only measurements of the local raw/cleaned files; external FRED/CFTC pages are cited beside
the **frequency/release** claims they support. None of those citations adds a new data series to
the 32-source pipeline. [README](../../../../README.md) gives the current run commands.

---

## 0. Stage, scope, and the four questions this answers

The production pipeline is three stages: `INGEST` → `CLEAN` → `LOAD`, defined in
`src/quant/data/pipeline/run_pipeline.py`. Here **DE means Data Engineering**. The raw audit and
pre-clean exploration inform the CLEAN contract; the new complete-case daily table then supports
post-clean EDA. Neither a clean value nor a zero-null table proves predictive value.

The purpose of DE is to answer, before any production code is touched:

> Given the raw data as it actually exists, what is a defensible cleaning policy, what is the
> evidence that it is correct rather than convenient, and what exact code change implements it?

Four sub-questions, each settled below:

1. **What kind of missing data is this?** Gaps have different mechanisms and one rule cannot serve
   all of them (§3, §4, §6).
2. **Is the raw data trustworthy?** Zeros, volume, timestamps, units (§5, §9).
3. **Can the policy be reconciled exactly?** The §7 arithmetic explains a *previous candidate*
   on the saved snapshot. The final audit must recompute from the actual new outputs, including
   exclusions and all exported metadata.
4. **What code change implements it?** Exact functions, parameters, pseudocode and acceptance
   tests (§14, §15).

What DE explicitly does **not** establish: whether the data is predictive or historically
available at the intended decision time. `src/quant/models/` is an empty stub. See §8 and §17.

### 0.1 Previous code state, retained as a comparison baseline

| Constant / function | Location | Current value |
| :--- | :--- | :--- |
| `MONTHLY_MAX_AGE_DAYS` | `src/quant/data/pipeline/clean_pipeline.py:46` | `35` |
| `WEEKLY_MAX_AGE_DAYS` | `src/quant/data/pipeline/clean_pipeline.py:47` | `14` |
| `DAILY_FRED` | `clean_pipeline.py:36-40` | 7 series joined by plain same-date `merge` |
| `LOW_FREQUENCY` | `clean_pipeline.py:41-45` | 5 series joined by `_align_observation` |
| `_align_observation()` | `clean_pipeline.py:160-177` | as-of backward join; line 176 nulls on age > cap |
| COT join | `clean_pipeline.py:206-211` | aligned on `report_date` |
| `CFTCSource.start_year` | `src/quant/data/sources/cftc_fetch.py:46` | `2015` |
| FRED endpoint | `src/quant/data/sources/fred_fetch.py:60` | `?id=<ID>` only, no date parameters |

**A structural fact that drives much of §14:** the 7 series in `DAILY_FRED` are joined by a plain
same-date `merge` (`clean_pipeline.py:195-198`). They therefore get **no** age column and **no**
freshness cap. The 5 series in `LOW_FREQUENCY` go through `_align_observation` and do get
`<feature>_obs_date` and `<feature>_age_days`. Verified against the saved master, `*_age_days`
exists for exactly six features:

```
financial_stress_index_age_days   cpi_age_days          pce_price_index_age_days
unemployment_rate_age_days         m2_money_supply_age_days   gold_cot_age_days
```

The three credit spreads have no age column at all, and the three Treasury series have no
`is_carried` column. Both are gaps to close, not existing behaviour to rely on.

---

## 1. Source-level policy

This layer governs the 32 long-table series. It is the "preserve source meaning" layer.

| Grain | Clean rule | Reason / audit evidence |
| :--- | :--- | :--- |
| Market daily, 10 files | Parse date and numeric fields; keep original OHLCV, including negative WTI and source-reported zero volume. Flag `price_status`, `ohlc_valid`, `volume_status`; never silently correct high/low or make missing volume zero. | A previous clean deleted the negative WTI close and rewrote 600 highs / 532 lows. An OHLC inconsistency needs review, not an unrecorded price change. |
| FRED native daily/weekly/monthly, 21 files | Keep every valid-date observation, including null `value`; use `value_status = source_missing`. No source-level forward-fill, interpolation, mean or seasonal calculation. | The raw snapshot has 7,204 missing FRED cells. `DGS20` has a 1,761-row 1987-1993 structural gap; `CPIAUCSL` and `UNRATE` have null values at 2025-10-01. One imputation rule cannot explain these mechanisms (§3). |
| Gold COT weekly, 1 file | Keep source position/open-interest counts as nullable integers; compute net speculative = noncommercial long − short. Do not turn null into zero. | All 455 current rows have no missing; clean values match raw and the reconstructed legacy output exactly. Negative net is valid. Quantities are futures contracts, not USD or ounces. |

### 1.0 Exact 32-file route, with native frequency and units

`market_prices`, `macro_indicators` and `cot_positioning` below are the **three source-clean
tables**. "Core" means a value is also eligible for the selected 18-measurement EDA table under
§14.4; "long only" means the source is still cleaned, stored and available for separate EDA.
Symbols are kept distinct and no price, yield, index or contract-count column is pooled by value.

| # | Raw file / source | Native frequency and unit family | Source-clean rule | EDA route |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `XAUUSD_raw.csv` / `XAUUSD` | daily spot gold (OANDA feed), USD/troy oz; tick volume | market OHLCV + date/time/status | gold calendar and `gold_close` core |
| 2 | `GSPC_raw.csv` / `^GSPC` | daily equity index points | market OHLCV; index-volume status | `sp500_close` core, exact date |
| 3 | `ES_F_raw.csv` / `ES=F` | daily futures index points; volume contracts | market OHLCV + status | long only; not merged as a substitute for `^GSPC` |
| 2 | `XAGUSD_raw.csv` / `XAGUSD` | daily spot silver (OANDA feed), USD/troy oz | market OHLCV + status | `silver_close` core, exact date |
| 5 | `HG_F_raw.csv` / `HG=F` | daily copper futures, USD/lb | market OHLCV + status | `copper_close` core, exact date |
| 6 | `CL_F_raw.csv` / `CL=F` | daily WTI futures, USD/barrel | market OHLCV; preserve negative close | `crude_oil_close` core, exact date |
| 7 | `BZ_F_raw.csv` / `BZ=F` | daily Brent futures, USD/barrel | market OHLCV + status | `brent_oil_close` core, exact date |
| 8 | `NG_F_raw.csv` / `NG=F` | daily gas futures, USD/MMBtu | market OHLCV + status | `natgas_close` core, exact date |
| 9 | `VIX_raw.csv` / `^VIX` | daily volatility index points | market OHLCV; zero volume not traded-contract count | `vix_close` core, exact date |
| 10 | `DX-Y_NYB_raw.csv` / `DX-Y.NYB` | daily dollar index points | market OHLCV; zero volume not traded-contract count | `dxy_close` core, exact date |
| 11 | `DFF_raw.csv` / `DFF` | daily, percent rate | macro `value` + source-null status | `fed_funds_rate` core, exact date |
| 12 | `DFEDTARU_raw.csv` / `DFEDTARU` | daily, percent target upper | macro value/status; keep valid zeros | long only |
| 13 | `DFEDTARL_raw.csv` / `DFEDTARL` | daily, percent target lower | macro value/status; keep 3,287 saved-snapshot zeros | long only |
| 14 | `DGS2_raw.csv` / `DGS2` | daily, percent yield | macro value/status; keep explicit null | `treasury_2y` core, bounded gap rule |
| 15 | `DGS10_raw.csv` / `DGS10` | daily, percent yield | macro value/status; keep explicit null | `treasury_10y` core, bounded gap rule |
| 16 | `DFII10_raw.csv` / `DFII10` | daily real TIPS yield, percent | macro value/status; keep valid zero | `real_yield_10y` core, bounded gap rule |
| 17 | `DGS1MO_raw.csv` / `DGS1MO` | daily 1-month yield, percent | macro value/status; keep valid zero | long only |
| 18 | `DGS3MO_raw.csv` / `DGS3MO` | daily 3-month yield, percent | macro value/status; keep valid zero | long only |
| 19 | `DGS6MO_raw.csv` / `DGS6MO` | daily 6-month yield, percent | macro value/status | long only |
| 20 | `DGS1_raw.csv` / `DGS1` | daily 1-year yield, percent | macro value/status | long only |
| 21 | `DGS5_raw.csv` / `DGS5` | daily 5-year yield, percent | macro value/status | long only |
| 22 | `DGS20_raw.csv` / `DGS20` | daily 20-year yield, percent | macro value/status; preserve 1987–1993 gap | long only; no 6.7-year carry |
| 23 | `DGS30_raw.csv` / `DGS30` | daily 30-year yield, percent | macro value/status | long only |
| 24 | `CPIAUCSL_raw.csv` / `CPIAUCSL` | monthly CPI index | macro value/status; retain 2025-10 null | `cpi` core, bounded last-valid observation |
| 25 | `PCEPI_raw.csv` / `PCEPI` | monthly PCE price index | macro value/status; preserve index basis | `pce_price_index` core, bounded last-valid observation |
| 26 | `UNRATE_raw.csv` / `UNRATE` | monthly unemployment rate, percent | macro value/status; retain 2025-10 null | `unemployment_rate` core, bounded last-valid observation |
| 27 | `M2SL_raw.csv` / `M2SL` | monthly money stock, billions USD | macro value/status; no invented month | `m2_money_supply` core, bounded last-valid observation |
| 28 | `STLFSI4_raw.csv` / `STLFSI4` | weekly financial-stress index | macro value/status | `financial_stress_index` core, bounded last-valid observation |
| 29 | `BAMLC0A0CM_raw.csv` / `BAMLC0A0CM` | **daily** credit spread, percent | macro value/status; retain local coverage start | long only; no ten-year backward fill |
| 30 | `BAMLH0A0HYM2_raw.csv` / `BAMLH0A0HYM2` | **daily** high-yield spread, percent | macro value/status; retain local coverage start | long only; no weekly carry |
| 31 | `BAMLC0A4CBBB_raw.csv` / `BAMLC0A4CBBB` | **daily** BBB spread, percent | macro value/status; retain local coverage start | long only; no weekly carry |
| 32 | `GOLD_COT_raw.csv` / `GOLD_COT` | weekly report, contract counts | COT nullable counts + net position | long only; report date is not release time |

The raw file's column names and provider metadata remain authoritative for any further unit
conversion. Unit/frequency references for this dictionary include
[CME gold](https://www.cmegroup.com/articles/files/2023/a-golden-opportunity-revisiting-gold-futures-and-options-webinar-slides.pdf),
[CME copper](https://www.cmegroup.com/trading/metals/files/copper-futures-and-options.pdf),
[FRED CPI](https://fred.stlouisfed.org/series/CPIAUCSL),
[FRED PCE](https://fred.stlouisfed.org/series/PCEPI),
[FRED M2](https://fred.stlouisfed.org/series/M2SL), and the
[FRED credit series](https://fred.stlouisfed.org/series/BAMLC0A0CM).
In particular `PCEPI` and `CPIAUCSL` are different index bases, yields and credit
spreads are rates/percentage points, and source contract counts are not ounces. Never sum or
average values across these unlike unit families. The wide table's selected columns retain their
original unit labels in the data dictionary and are not standardized in CLEAN.

All 32 raw series are retained in the three source-clean long tables. The wide table selects a
stable subset; `ES=F`, COT, credit spreads, the Fed target bands and several Treasury maturities
remain in the long tables. Keeping them out of this ten-year complete-case EDA table is an
explicit coverage decision, not a claim that they were not cleaned.
Missing files, absent columns, invalid dates or duplicate date keys must fail the run rather than
be silently skipped (`_require`, `_validate_source`, `clean_pipeline.py:58-72`).

### 1.1 Feature-level action map

This maps previous promoted groups to the implemented treatment. The "current state" column
is a historical measurement of the *previous* master, not the regenerated CSV.

| Feature | Mechanism | Current state in master | Change |
| :--- | :--- | :--- | :--- |
| `gold_close`, `copper_close`, `natgas_close`, `brent_oil_close` | none — market series, observed sessions only | 0 nulls in window | none |
| `sp500_close`, `dxy_close`, `vix_close`, `silver_close`, `crude_oil_close` | none — market series | 10 nulls, all on sessions when that market was closed | none; **exclude the row**, never carry |
| `fed_funds_rate` | daily source, edge can be absent | 1 null, 2026-09-18 | require an observed same-date value; otherwise exclude and log |
| `treasury_2y`, `treasury_10y`, `real_yield_10y` | explicit null on some common closure-like dates | 19 nulls each, no carry flag | carry one missing gold session only if previous non-null is ≤5 calendar days old; record *actual source date*, age and reason; otherwise exclude |
| `cpi`, `unemployment_rate` | monthly observation and one null source period | 32 nulls each | use last **non-null** observation, allowing at most two calendar-month indices of observation age; flag a skipped null period and exclude older values |
| `pce_price_index`, `m2_money_supply` | monthly with publication lag | 31 nulls each | same EDA-only two-month observation-age rule; do not call a July observation stale merely because September is 79 days later |
| `financial_stress_index` | weekly | 0 nulls in window | last non-null observation, maximum 14 calendar days; no unsupported 21-day increase |
| `gold_cot_net_spec`, `gold_cot_open_interest` | weekly report; current join on report date is premature | 334 nulls in window, all pre-2018 | keep in source-clean table, **do not promote** into this zero-null wide table; optional history extension is separate INGEST work |
| `corp_bond_spread`, `high_yield_spread`, `bbb_corp_spread` | **daily**, but only about 3 years are in this snapshot | 5,314 nulls in window | keep in source-clean table, **do not promote** or fill backward; no weekly 21-day rule |
| Market volume | a source measurement with meaningful zero/NA distinction | zero and NA patterns differ by instrument | preserve numeric volume in the market long table; export non-null `gold_volume_status` to the wide table, not numeric volume |
| `crude_oil_close` negative WTI price | exceptional but possible price | 1 negative close in market long table | retain with flag; do not mislabel it `brent_oil_close` or coerce to null |

Three properties this table makes explicit, all of which §14 must preserve:

- **No interpolation, smoothing, or averaging anywhere.** Bounded carry/as-of reuse an actual
  earlier source measurement and record that fact; neither replaces the raw observation.
- **Provenance remains visible.** Existing low-frequency `*_age_days` and `*_obs_date` are not
  sufficient; the wide table needs non-null used-source dates, actual ages, carry flags, and a
  non-null availability-status label. Do not invent an `available_at` timestamp to satisfy 0 null.
- **Rows are excluded rather than filled** where a fill would fabricate a market event. That is why
  `treasury_10y` and `sp500_close` get different treatments for superficially identical problems.

---

## 2. What the pipeline does today, and what is wrong with it

**Historical baseline, not the new output.** Measured on the saved master in the selected window
`2016-08-31` → `2026-09-18`
(2,526 gold sessions × 18 core features = 45,468 cells):

**194 cells are empty.** All 194 trace to one of exactly three mechanisms, and the mechanisms are
mutually exclusive:

| Mechanism | Cells | Why | Correct treatment |
| :--- | ---: | :--- | :--- |
| **A. Required same-day value absent** | 11 | `^GSPC`/`^VIX`/`DX-Y.NYB`/silver/crude absent on some gold sessions; `fed_funds_rate` absent at the snapshot edge | **Exclude and log** the row. DFF's missing edge is not proof of a market holiday. |
| **B. Treasury null or absent on gold date** | 57 | Three Treasury series have no numeric value on 19 shared dates; some raw rows explicitly contain null, and the last day is a snapshot edge | **Bounded carry** only after checking the local pattern and prior value; otherwise exclude |
| **C. Low-frequency series** | 126 | Monthly series with no release within the freshness window, or with a null release | Split by age — see §7.1 |

11 + 57 + 126 = **194**. This is an accounting of *empty cells under the previous code*, not an
endorsement of its age caps or same-day availability. The market rows can be checked against the
symbol-specific long table. Treasury raw files include explicit null rows on dates such as
2023-11-23 and 2025-07-04; a rule that only looks for an absent source row would miss them.

---

## 3. Gap taxonomy

Before choosing a fill rule, every in-history gap in the raw snapshot was classified (§19 of the
notebook). Four classes, computed rather than assumed:

| Class | Files | Shape | Rule that follows |
| :--- | ---: | :--- | :--- |
| `holiday_single` | 12 | Runs of 1-2 rows around closure-like dates (for example `DGS10` 1971-02-12→15, `BAMLC*` 2024-12-24→25) | **Do not** blanket-fill the long table; the selected Treasury features may use a one-gold-session, ≤5-day carry in the EDA view |
| `monthly_source_null` | 2 | A single null observation (`CPIAUCSL`, `UNRATE`, both 2025-10-01) | Retain the raw null; in the EDA join, reuse the previous valid value only within the explicit monthly limit and flag that a null period was skipped |
| `structural_unavailable` | 1 | `DGS20`, 1,761 consecutive rows 1987-01-01→1993-09-30, when the security was not issued | Keep null permanently; exclude from the feature set |
| `no_missing` | 6 | No gap at all (`DFF`, `DFEDTARL`, `DFEDTARU`, `PCEPI`, `M2SL`, `STLFSI4`) | No action |

The audit found no medium-length random FRED gap in this snapshot. That supports a narrow carry for
specific promoted features, **not** a generic fill of all 21 series or a guarantee for future
snapshots. The cause of the October 2025 monthly nulls remains unverified from raw CSV alone; do
not call them confirmed missing releases or manufacture an October observation.

---

## 4. Why the fill rule is a carry and not an average

Section 23 of the notebook tests each candidate by withholding real observations and scoring the
error in the series' own units. Candidates: carry the previous observation, mean of the previous
three, median of the previous five, and the same month a year earlier.

| Series | Carry | Mean of 3 | Median of 5 | Same month last year | Winner |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `DGS2` (pp) | **0.0355** | 0.0434 | 0.0525 | – | carry |
| `DGS10` (pp) | **0.0400** | 0.0492 | 0.0596 | – | carry |
| `DFII10` (pp) | **0.0345** | 0.0430 | 0.0518 | – | carry |
| `BAMLC0A0CM` (pp) | **0.0088** | 0.0137 | 0.0177 | – | carry |
| `CPIAUCSL` (index) | **0.8958** | 1.6921 | 2.5050 | 9.6074 | carry |
| `UNRATE` (pp) | **0.2649** | 0.3792 | 0.5202 | 1.3458 | carry |
| `STLFSI4` (index) | **0.1645** | 0.1925 | 0.2165 | – | carry |

Carry wins 7 of 7 in this withholding experiment, by at least 14.5% against the mean of three.
That supports reusing the last actual level for a **short, explained gap**. It does not prove that
an old observation is available at the same-day decision time, that long missing stretches are
safe to carry, or that all future gaps share this mechanism. A mean smears changing level series;
the same month a year earlier performs especially badly for CPI in this test.

Interpolation is rejected on separate evidence in §6.

---

## 5. Zero is an observation, not a gap

Section 19.1 counts zeros in the raw FRED files. The decisive case is `DFEDTARL`, the lower bound
of the federal funds target range: **3,287 zero cells in 2 blocks, the longest 2,556 consecutive
observations from 2008-12-16 to 2015-12-15** — the entire zero lower bound through the 2015-2018
hiking cycle, last zero on 2022-03-16. A generic `zero → null` rule would delete the whole pre-2015
target range and make the hiking cycle unmodellable. The other zero series are `DGS1MO` (100 cells,
longest block 18 days), `DGS3MO` (21 cells) and `DFII10` (15 cells, zero real yields). All are
policy or market observations.

**Rule: zeros are never converted to null, in either direction.** `value.eq(0)` is an observation;
only `isna()` is a gap.

---

## 6. `DGS20`: why interpolation is rejected

The 20-year Treasury has a 1,761-row structural gap from 1987-01-01 to 1993-09-30 — 6.7 years —
because the security was not issued. Section 25 measures the alternatives on the 8,245 post-gap
observations that have a complete curve:

| Candidate | Mean absolute error | Max absolute error |
| :--- | ---: | ---: |
| Linear interpolation from the `DGS10`/`DGS30` midpoint | 0.233 pp | 0.675 pp |
| Carry the previous observed `DGS20` | **0.041 pp** | 0.350 pp |
| Typical daily move of `DGS20` (reference scale) | 0.041 pp | 0.350 pp |

Interpolation is rejected twice over. Its error is 5.7x the carry error and 5.7x a typical daily
move, so it would inject a fabricated level into the feature set; and it consumes *future*
observations of two other series, which is a lookahead by construction. Carry is more accurate but
still unusable across 6.7 years, because it would become a fabricated constant. The gap is not data
loss — it is a period in which the instrument did not exist. Keep the nulls; keep the series out of
the feature set.

---

## 7. Snapshot accounting: EDA screen versus PIT result

This section deliberately separates three different quantities. Mixing them was the source of the
earlier `2,511` acceptance error.

### 7.1 Measured baseline from the saved files

The saved wide master covers `2016-08-31` → `2026-09-18`: 2,526 observed gold sessions and
2,526 × 18 = 45,468 core measurement cells. Under the **previous implementation** (35-day
monthly observation-age cap, 14-day weekly cap, same-date daily joins and no Treasury carry),
194 core cells are null. The unmodified master has 2,454 rows complete across those 18 core
measurements.

These are diagnostics of the previous code and snapshot. They are not a current output count and
do not establish historical publication timing.

### 7.2 Preliminary observation-date EDA screen

A separate read-only screen applied the proposed EDA rules to the same saved raw snapshot:

- exact-date required market closes and `DFF`;
- Treasury carry only within the stated co-missing and age bounds;
- weekly source-period age ≤14 calendar days;
- monthly observation-month lag 0, 1 or 2;
- no carry beyond the available raw snapshot edge.

It retained **2,522 dates** and rejected four dates:
`2023-11-23`, `2025-01-09`, `2025-07-04`, and `2026-09-18`. The result is useful as a
feasibility diagnostic: it shows the rules do not require dropping an entire historical block or
copying market prices across a market closure. The implemented run independently reproduced these
same four dates and 2,522 retained rows; this is still not a PIT measurement or a permanent
row-count contract.

The four-date result is a **frozen-snapshot diagnostic** only. A real run must recompute it from
the raw snapshot hash, policy version and exact schema allowlist. If a future raw fetch changes a
source row, the changed retained/excluded set is expected and must be explained by the exclusion
audit.

### 7.3 What cannot be measured from the current 32 raw files

The proposed `68 → 11 cells → 4 rows → 2,522 rows` PIT accounting must not be written as a fact
for this repository. None of the 32 raw headers contains `published_at`, `available_at`, a FRED
vintage, a CFTC release timestamp or a verified gold bar-end. `ingested_at` records when this
project fetched a file; it is not when the provider made each historical value available.

Consequently, the current evidence supports only:

```text
observation-date EDA screen: 2,526 candidates → 2,522 retained, 4 excluded
PIT/model result: unknown until an availability/vintage registry exists
```

If an external or newly ingested availability dataset produces a different cell/row accounting,
it must be committed as a versioned input with a reproducible join and test fixture before its
numbers enter this document. Do not replace one hard-coded artifact (`2,511`) with another
unsupported artifact (`2,522` or `68 → 11`).

### 7.4 Reporting rule for future runs

Every CLEAN report must show the snapshot identity, candidate gold sessions, retained EDA rows,
excluded dates, null counts in all four outputs, carry/skipped-period counts, and the exact reason
for each exclusion. The acceptance condition is reconciliation and zero nulls in the selected EDA
table, not a fixed row count. A frozen fixture may assert the four dates and 2,522 rows as a
diagnostic, but the production quality gate remains dynamic.

---

## 8. Availability lag: EDA completeness is not point-in-time validity

A one-day model may only use values available before its decision time. The 32 local raw files
have neither verified historical `published_at`/`available_at` timestamps nor a verified `XAUUSD`
daily bar-end timestamp. Their date fields have different meanings:

- a market `date` is a **session label**;
- a FRED `date` is an **observation-period date**;
- a CFTC `date` is a **position report date**;
- `ingested_at` is the time this project downloaded the file, not the historical availability
  time of each value.

None becomes a real publication or decision timestamp by adding midnight or converting timezones.
The fourth table can be complete for EDA while explicitly **not** being point-in-time-safe for
modelling.

### 8.1 Two separate alignment modes

The current CLEAN contract has an explicit EDA mode and a future PIT/model mode:

| Mode | Join key | What it can claim | What it must not claim |
| :--- | :--- | :--- | :--- |
| Observation-date EDA | source `obs_date`/`trade_date` plus bounded as-of rules | Complete exploratory table with used source date, observation age and non-PIT status | That the value was published before a trading decision or that a backtest is leakage-free |
| PIT/model | `available_at` and the correct historical vintage, filtered by `decision_at` | Only values whose availability and vintage are evidenced before the cutoff | A PIT result when availability/vintage fields are absent or based only on calendar assumptions |

The EDA rule is not intrinsically wrong; it is wrong only if it is presented as PIT. Do not change
the EDA join to a guessed `published_at` column. Instead, add a separately versioned availability
registry before implementing a PIT view.

At minimum, the registry needs `source_id`, `obs_date`, the value's `vintage_date` or
`realtime_start`, `available_at_utc`, source/evidence metadata, timezone and a policy version.
For a revised FRED series, `published_at` alone is insufficient: the join must select the latest
vintage whose availability is no later than the decision cutoff. For a market bar, the provider's
actual bar end and first-available time are required. For COT, the report's release time and any
holiday delay must be represented or explicitly left unverified.

**CFTC positioning.** The 455 reports are 450 Tuesday reports and 5 Monday reports (2018-12-24,
2018-12-31, 2020-12-21, 2023-07-03, 2025-11-10), the last being holiday-shifted. The current
pipeline joins on `report_date` itself, which is an availability-risk demonstration, not a valid
historical release join. Aligning on an *assumed* next-Friday date changes the value in use on
**1,342 of the 2,189 sessions the two experimental rules share (61%)**. This measures timing
sensitivity, not an exact historical leak count. Under that assumed rule the joined value has
median age 2 gold sessions and maximum 4; it does not prove the actual release time on each date.
The `+3 calendar days` shortcut is also rejected: on the 5 Monday reports it dates availability one
day *earlier* than the next-Friday rule, i.e. still before publication.

**Release series.** Joining on the observation date instead of the assumed publication date changes
the value in use on 1,524 to 6,167 gold sessions depending on the series:

| Series | Assumed release rule | Median lag | Sessions with a different value |
| :--- | :--- | ---: | ---: |
| `CPIAUCSL` | 15th of month M+1 | 45 d | 5,366 |
| `UNRATE` | first Friday of month M+1 | 34 d | 3,638 |
| `PCEPI` | last business day of month M+1 | 60 d | 6,167 |
| `M2SL` | 15th of month M+1 | 45 d | 5,445 |
| `STLFSI4` | following Monday | 3 d | 1,524 |

The table of CPI/UNRATE/PCE/M2/STLFSI4 lags above uses **calendar assumptions**, not a release
history or real-time vintage. It measures potential exposure, not exact historical publication.
The chosen EDA table keeps `feature_status = exploratory_observation_date_aligned_not_pit` and a
non-null per-feature `*_availability_status = unverified_release_time` for aligned FRED values. It
does **not** export fabricated `*_available_at` timestamps. Bar-end, publication, data-provider
first-seen and vintage rules must be verified before the table is used for forecasting or backtests.
Today's downloaded FRED history may include later revisions; see the
[FRED real-time-period documentation](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html).

### 8.2 Decision-time rule for the future one-session target

The intended research target is the next actual gold trading-session close. The safest declared
model rule is therefore:

```text
decision_rule = after_current_gold_session_close_before_next_gold_session
```

This means features for gold session `t` must be available by the verified end of the `XAUUSD`
session used as the information cutoff, and the target is the close of the next actual gold
session. It is a rule, not a timestamp that can be fabricated from the current raw files. Until
the provider bar-end is verified, the model-stage status remains `bar_end_unverified`.

When the availability registry exists, the PIT join is:

```text
use value v for session t only when v.available_at_utc <= decision_at(t)
and v.vintage is the latest valid vintage available at decision_at(t)
```

Store and test `age_since_obs` separately from `age_since_available`; the former describes how old
the economic period is, while the latter describes how long the information has been available.
Do not put either field into the EDA table as a made-up timestamp. A later PIT table may contain
them once their source evidence is present.

The CFTC says the report is *usually* released Friday at **15:30 Eastern**, with federal holidays
able to delay it one or two days. A generic `pd.offsets.BDay` does not implement this schedule.
COT therefore stays out of the zero-null EDA table. If added later, it needs a verified release
timestamp in UTC and an explicit gold decision cutoff.
[CFTC release schedule](https://www.cftc.gov/MarketReports/CommitmentsofTraders/ReleaseSchedule/index.htm).

---

## 9. Volume, timestamps and units

- **Volume remains numeric in the market long table, but is not a selected numeric EDA feature.**
  On `XAUUSD` (Spot Gold via TradingView), volume is reported as tick volume contracts without zero gaps, unlike legacy `GC=F` (where 418 of 6,538 sessions had zero volume,
  falling to 1.4% over the last ten years), and 98.1% of those sessions still moved in price.
  Treating zero mechanically as no trade or as missing would be unjustified; this may reflect
  vendor reporting. Legacy `SI=F` had 743 such sessions, `^GSPC` 5,497. The EDA wide table uses
  `gold_volume_status` and does not force numeric volume into its complete-case contract.
- **`^VIX` and `DX-Y.NYB` volume is not applicable, not inactive.** 9,248 of 9,248 `^VIX` sessions
  and 14,144 of 14,146 `DX-Y.NYB` sessions report zero volume while the index still moves. These are
  index series with no traded volume; the flag means "not applicable".
- **`source_timestamp_th` is a converted session label, not a bar-end time.** All ten yfinance files
  are 100% local midnight, so the Thai clock column takes only two values, 11:00 and 12:00, fully
  explained by the daylight-saving offset. It encodes the DST calendar, not the trading session. A
  real bar-end/availability time must be established for the specific vendor bars and venue before
  any modelling cutoff is claimed; neither exists in this snapshot. Convert an actual UTC instant
  to `Asia/Bangkok` with a timezone-aware operation, preserving the source instant. Do **not**
  relabel `trade_date` to the converted Thai calendar date; that would shift the session key.
  FRED `obs_date` and COT `report_date` are date-only and must **not** be localized as a midnight
  instant. If a real publication timestamp is acquired later, store UTC as the comparison key and
  derive Thai display time separately, allowing for US daylight saving.
- **Keep source units.** `XAUUSD` is USD per troy ounce, COT/market volume are contract counts,
  Treasury and federal-funds rates are percent, and `DGS10 − DGS2` is in **percentage points**,
  not USD or percent return. CPI/PCE have different index bases, M2 is a monetary amount, spreads
  are percent/percentage-point levels, and equity/DXY/VIX levels are index points. Do not average
  unlike units, standardize them in CLEAN, or reinterpret futures prices as Thai retail baht per
  weight. No THB conversion follows from these 32 files alone; a future THB target needs an FX
  series and explicit Thai gold-unit/premium policy. Store full precision; round only for display.

| Field | Parse/store rule | Meaning; do **not** infer |
| :--- | :--- | :--- |
| Raw market `date` → `trade_date` | ISO `YYYY-MM-DD`, one key per symbol; keep its source US session date | It is not the calendar date obtained by converting midnight to Thailand. |
| Raw `timestamp_utc` → `source_timestamp_th` | Parse as timezone-aware UTC; convert the same instant to `Asia/Bangkok` and render with `+0700` | The observed 11:00/12:00 Thai values are session-label conversions, **not** gold settlement/forecast cutoff. Never relocalize a UTC instant as if it were naive local time. |
| FRED `date` → `obs_date` | ISO date-only; one key per `series_id` | Monthly `2026-07-01` labels the July observation period, not the day/time it was released. |
| COT `date` → `report_date` | ISO date-only; one key per commodity | It describes positions as of the report date, not 15:30 Eastern publication. |
| Wide `trade_date` and FRED `<feature>_obs_date` | Keep as `DATE` in CSV/DB; compute non-negative age from the actual used observation | Comparing them is an **EDA observation-date** operation, not a point-in-time timestamp join. |

Timezone conversion preserves an instant; translating a date-only economic period into another
timezone would **invent** an instant. This is why the wide table can show Thai source labels for
market audit without shifting its US-session primary key or asserting a Thai market close.
For example, the raw gold row labelled `2007-07-30` has `timestamp_utc =
2007-07-30 04:00:00+00:00`; converting that instant yields
`2007-07-30T11:00:00+0700`. This does **not** say the gold market closed at 11:00 Thai time.

---

## 10. Outliers: reviewed, flagged, never dropped by a threshold

The audit applies three complementary detectors — robust z-score on **first differences**,
volatility-scaled return `r/σ20`, and rolling IQR — plus a cross-market check on the gold/silver
ratio, then compares every hit against the raw OHLCV. The method matters: a z-score on *levels* was
discarded because it flagged the COVID unemployment spike, a real observation, on the strength of a
level shift alone.

43 days exceed |z| > 6 and 137 exceed |z| > 4 across 6,536 returns. The large ones:

| Date | Move | Ratio z | Verdict |
| :--- | ---: | ---: | :--- |
| 2011-09-23 | gold −10.1% | 8.5 | **retained, internally supported.** Raw low/volume corroborate a large move; external price verification is separate. |
| 2020-03-16 | gold −4.1% | 6.9 | **retained, plausible shock.** Do not delete solely on magnitude. |
| 2026-01-26 | silver +14.0% | −11.6 | **unresolved.** |
| 2026-01-30 | gold −10.8%, silver −31.4% | 27.6 | **unresolved.** |

### 10.1 Why 2026-01-30 is not resolved

An initial read of the cross-market ratio — the strongest single signal in the dataset, with
|robust z| = 27.6 — suggested a bad print. The OHLCV evidence does not support that conclusion on
its own:

| | Gold (`XAUUSD`) | Silver (`XAGUSD`) |
| :--- | ---: | ---: |
| Open | 5,410 | 116.865 |
| High | 5,480.2 | 117.79 |
| Low | 4,700.4 | 76.025 |
| Close | 4,745.1 | 78.29 |
| Volume | 508,003 | 841 |
| Median volume, Jan–Feb | 246,155 (2.1x) | 537 (1.6x) |
| Price vs. 6 days earlier | still −6.4% | still −24% |

The candle is internally consistent — the close sits inside the high/low range, so a simple OHLC
rule cannot reject it. Volume ran at 1.6-2.1x the two-month median, which supports an active
market reading but does **not** independently prove this provider's price is correct. Gold is still
6.4% below 2026-01-29 a week later, silver 24% below 2026-01-23.

That is a genuinely mixed signal. Extreme magnitude favours a data problem; sustained high volume
and a non-recovering price favour a real market event. The DE stage has no external evidence to
settle it, so the row is **flagged `unresolved` and retained**.

**Rule: an outlier is never dropped by a threshold.** Both unresolved dates fall inside the research
window, so excluding either changes the §7 accounting — the decision is explicitly coupled to that
recomputation. Resolution requires an independent spot-gold reference or a provider cross-check,
neither of which exists in this repo.

---

## 11. Current raw snapshot and clean output

| CSV / active table | Rows | Null cells |
| :--- | ---: | ---: |
| `cleaned_market_prices.csv` / `market_prices` | 92,227 | 0 |
| `cleaned_macro_indicators.csv` / `macro_indicators` | 176,810 | 7,204 |
| `cleaned_cot_positioning.csv` / `cot_positioning` | 455 | 0 |
| `quant_daily_features.csv` / `quant_daily_features` | 6,538 | 37,452 (all columns) / 33,106 (numeric only) |

These are the **current, pre-rebuild** files. The future source-clean macro table will still
contain real nulls; the rebuilt `quant_daily_features.csv` must contain **zero nulls across every
exported column**. Recalculate counts on each ingestion; never copy them as new results.

### 11.1 Reconciling the missing-data figures

The 37,452 and 33,106 figures are the same table counted on two bases. The difference is fully
explained, and is recorded here because both numbers have been quoted.

| Figure | Basis | Nulls |
| :--- | :--- | ---: |
| All columns | **47** columns × 6,538 rows, including `gold_cot_obs_date` | 37,452 |
| Numeric only | 37 columns × 6,538 rows = 241,906 cells | 33,106 |
| Non-numeric difference | `gold_cot_obs_date` alone among non-numeric columns | 4,346 |
| Numeric measurements, excluding six `*_age_days` metadata fields | 31 numeric measurement columns | **28,760** |
| Missing numeric age metadata | `gold_cot_age_days` only | **4,346** |

`gold_cot_obs_date` is a date string, not a measurement. Its 4,346 nulls fall on the same rows as
the COT gap. `gold_cot_age_days` is numeric **metadata**, not a measured COT value. Thus 33,106 is
the count across all numeric columns, while **28,760** counts numeric measurement columns; neither
alone is "the numeric truth." The 7,204 macro figure belongs to another table and cannot be added
directly to the wide-table total.

The same correction applies to the COT group within the wide table:

| Grouping | Nulls |
| :--- | ---: |
| COT, 2 measurements + numeric age metadata | 13,038 |
| COT, 3 numeric + `gold_cot_obs_date` | 17,384 |
| Credit spreads, 3 columns | 17,350 |
| COT + credit, numeric only | 30,388 (91.8% of all numeric nulls) |
| Everything else, numeric | 2,718 |

---

## 12. COT and credit spreads: two different situations

These two optional blocks look similar in the wide table — both are mostly null — but the causes are
opposite and the policy differs accordingly.

### 12.1 COT: archive coverage and current implementation

`GOLD_COT_raw.csv` currently holds 612 rows, `2015-01-06` to `2026-09-22`. The active source
default is now 2015 and the ingestion catalog passes the configurable `--cot-start-year` value:

```python
# src/quant/data/sources/cftc_fetch.py:46
start_year: int = 2015
```

The CFTC publishes annual archives much further back and they are reachable:

```
https://www.cftc.gov/files/dea/history/deacot{year}.zip
```

The 2015 archive and subsequent annual archives are reachable and parse into the existing Gold
contract fields. The current ten-year clean window contains 522 COT reports (`2016-09-27` to
`2026-09-22`), with no null cells. Historical coverage is therefore sufficient for the selected
window, but report dates are not publication timestamps. COT stays in its weekly source-clean
table and out of the zero-null daily EDA wide table until a verified release/available-time rule
is available.

### 12.2 Credit spreads: the source will not go back, so the data must be optional

The three `BAMLC*` series start 2023-09-19 in this snapshot and are non-null on 754 of the 2,526
window rows (29.8%). This is **not** a code defect, and the cause was verified directly rather than inferred:

- `fred_fetch.py:60` requests `https://fred.stlouisfed.org/graph/fredgraph.csv?id=<ID>` with no
  `cosd`/`coed` parameters, so the CSV is not filtered locally.
- An explicit test with `cosd=1996-01-01&coed=2010-01-01` still returns 795 rows beginning
  2023-09-26. The server ignores the range for this series.
- `DGS10` over the same endpoint returns 16,889 rows from 1962, so the URL and the code are fine.

The [FRED series page](https://fred.stlouisfed.org/series/BAMLC0A0CM) calls this series
**Daily, Close** and says that from April 2026 it retains about three years of observations. It
can even have month-end weekend observations; neither "weekly" nor a weekly 21-day carry describes
it. The 2023-09-19 date is the **start of coverage in the local snapshot**, not a publication
timestamp for all its values. The three spreads remain in the macro long table, are excluded from
the ten-year zero-null wide table, and are never backfilled before coverage starts. A future
shorter-period analysis needs a separate per-series availability policy. Making these three
mandatory now would cut the ten-year research window to about 2.95 years.

---

## 13. Final decisions and explicit boundary

| # | Final CLEAN decision | Reason / observable consequence |
| :--- | :--- | :--- |
| 1 | Keep four warehouse datasets, not a fifth model matrix. | Three source-clean tables preserve all 32 series; one selected daily table is 0-null for EDA. The exclusion audit is not a warehouse dataset. |
| 2 | Preserve authentic nulls in source-clean; zero nulls only in every column exported by `quant_daily_features`. | A source gap, especially `DGS20`, must not be disguised by a synthetic number. |
| 3 | Use 18 explicitly listed core measurements over ≥10 years; exclude COT and credit spreads from the wide table. | Optional history is too short in the current snapshot; optional null columns would violate the whole-file 0-null contract. |
| 4 | Keep market closes observed-only; short, evidenced Treasury carry and last-valid low-frequency level may be used with provenance. | No fabricated OHLC, volume, price return, mean, interpolation or backfill before first valid observation. |
| 5 | For EDA, monthly eligibility is at most two calendar-month indices after the used observation month; weekly is at most 14 calendar days; Treasury is at most one missing gold session and five days. | This is an explicit observational alignment policy, not a claim about actual publication. Reject anything older or unexplained rather than stretching a cap to force 0 null. |
| 6 | Keep US-session `trade_date`, true UTC instants and Thai display timestamps semantically separate. | A timezone conversion must not turn a US date-only observation into an invented Thai release time. |
| 7 | Flag zero volume, invalid OHLC and outliers; retain raw values. | A diagnostic is not a license to overwrite or threshold-delete an observation. |
| 8 | Calculate returns and the next-gold-session calendar **before** dropping incomplete wide rows. | The selected EDA rows may skip a gold session; later `shift(-1)` must not silently redefine one-day horizon. No target is created in CLEAN. |
| 9 | Warehouse and CSV contracts must match exactly after migration; only the four data tables load. | A leftover nullable COT/credit/volume column in PostgreSQL would contradict the 0-null wide-table promise. |
| 10 | `feature_status` remains explicitly EDA/not-PIT. | A complete table can still contain observation-date lookahead and later FRED revisions. |

**What remains outside this CLEAN gate:** verified gold bar-end and vendor availability time,
historical FRED vintages, exact CFTC publication timestamps, external price verification for the
two unresolved 2026 anomalies, optional COT backfill, and model target construction. These are
recorded as prerequisites for a later model/backtest, not reasons to fill nulls with invented
values now. The pre-clean raw profiling notebook and three source-clean tables remain the place to
study missingness after the complete-case wide table has excluded it.

---

## 14. Implementation spec

This is the implemented observation-date EDA contract for `clean_pipeline.py`, its loader and
tests. Historical release availability remains unverified; implementation does not imply PIT
safety.

### 14.1 Target artifacts

The rebuild produces **four data CSVs / four warehouse tables**. It also writes one audit CSV under
`src/quant/data/cleaned/quality/`, which is not loaded as a fifth dataset:

| File | Grain | Change from today |
| :--- | :--- | :--- |
| `cleaned_market_prices.csv` | `(symbol, trade_date)` | All 10 market series, original numeric OHLCV/units, `source_timestamp_th`, price/OHLC/volume status; source-validating only |
| `cleaned_macro_indicators.csv` | `(series_id, obs_date)` | All 21 FRED series, including authentic null `value` and `value_status`; no source-level fill |
| `cleaned_cot_positioning.csv` | `(commodity, report_date)` | Gold report counts, nullable integer conversion, `net_speculative_position`; no guessed `published_at` |
| `quant_daily_features.csv` | one retained gold session per `trade_date` | Selected 18 measurement columns, derived returns/curve and **non-null** provenance/status fields; zero null in **every** exported field; EDA-only |

`quality/quant_daily_features_exclusions.csv` records every gold date rejected from the candidate
EDA window, including the failed column(s), source condition and used rule. It may have only a
header when there are no exclusions. `quality/clean_run_manifest.json` records the policy version,
hash of each raw file, output/null counts and carry/skipped-period totals. The loader does not
ingest either quality artifact. Remove or archive only the
known stale derived `gold_model_ready.csv` from the previous workflow; do not delete raw inputs,
unrecognized files, or user changes. No `gold_model_matrix_1d.csv` is generated.

The wide table is a **selected analysis projection**, not a replica of all 32 sources. It cannot
contain optional all-history-null columns or a nullable `available_at` merely for bookkeeping:
doing so would make "zero null across the file" false. Publish a non-null categorical
`*_availability_status` such as `unverified_release_time` instead. A real timestamp column can be
added in a later, independently validated PIT table, not filled with the source's date at 00:00.

### 14.2 Input validation and source-clean transformations

1. Require the exact 32 expected raw files. Check schema, parseable unique date key per series,
   non-empty file, sorted dates after parsing, numeric convertibility, and source identity before
   promoting the batch. Invalid date/key/schema or a missing required source fails CLEAN with the
   filename and row count; **do not silently deduplicate by keeping the first/last row**. Preserve
   intentional numeric null observations with `source_missing`; distinguish them from a conversion
   failure of non-empty invalid text, which must be reported or fail the contract.
2. Market: retain `trade_date` as the source session date, parse actual `timestamp_utc` as a UTC
   instant, convert to `source_timestamp_th` with `Asia/Bangkok`, preserve OHLC/adjusted close and
   volume. `close` must be finite and positive except the known WTI (`CL=F`) negative-price
   possibility. Validate `high ≥ max(open, low, close)` and `low ≤ min(open, high, close)` where
   values exist; flag violations rather than rewriting extremes. A source volume of zero remains
   zero, not missing; missing and negative volume get distinct statuses. Prices/volumes keep their
   native unit and precision. Distinguish `^VIX` and `DX-Y.NYB` index-volume zero as
   `not_applicable`, and a `^GSPC` index zero as `index_volume_unreported`; a `XAUUSD`/`XAGUSD`
   futures zero is `zero_reported`, not automatically a true zero-trade day. Preserve the numeric
   raw volume in all cases and test the status by symbol, not by `volume == 0` alone.
3. FRED: retain 21 series at native grain in one long table, including explicit null `value` and
   `value_status=source_missing`; never interpolate, backward-fill, average, seasonally replace, or
   zero-fill. Date-only `obs_date` stays a date, not Thai/US midnight. A repeated source period is
   a duplicate-key failure, not a reason to average conflicting releases.
4. COT: retain weekly reports with their `report_date`, all nullable integer contract counts and
   `net_speculative_position = noncomm_long − noncomm_short`. Negative net is valid. Do **not** add
   a date-only `published_at` fabricated from Friday/`BDay`; §8 explains why. Keep COT source
   history as fetched; extending it to 2010 is optional, separately authorized INGEST work and
   requires checking every archive year's mapping and reporting continuity.
5. Source-clean outputs are idempotent and reconcile row/key counts to accepted raw records.
   Preserve the original 32 raw CSVs and an input-snapshot identity in the run/audit metadata;
   avoid mixing differently fetched vintages without recording their fetch timestamps.

### 14.3 Gold calendar, ten-year window, and exact EDA feature contract

Build candidate dates from **observed `XAUUSD` source sessions with valid gold close**, not a generic
weekday calendar. For the saved snapshot use the pre-declared floor `2016-08-31` and the last gold
raw date `2026-09-18` as the initial candidate window (2,526 dates). On future snapshots extend
the end to the latest gold session; do not silently change the start, shorten the history, or
manufacture rows on US/Thai weekends and holidays. Verify the **retained** minimum/maximum dates
still span at least ten calendar years. If not, fail with a coverage report rather than filling
more aggressively to satisfy the requirement.

The **18 required measurements** are: market closes `gold_close`, `sp500_close`, `silver_close`,
`copper_close`, `crude_oil_close`, `brent_oil_close`, `natgas_close`, `vix_close`, `dxy_close`;
same-date macro `fed_funds_rate`, `treasury_2y`, `treasury_10y`, `real_yield_10y`;
low-frequency `financial_stress_index`, `cpi`, `pce_price_index`, `unemployment_rate`,
`m2_money_supply`. Each has one native-unit value per retained row. `yield_curve_10y_2y`,
`gold_return_1d`, and `sp500_return_1d` are additional required derived EDA columns and must
also be non-null; count them separately from the 18. Keep `gold_volume_status`,
`gold_ohlc_valid`, `feature_status`, outlier-review status, and selected feature provenance/status
columns non-null. No numeric volume, COT, credit spreads, `ES=F`, other Treasury maturities or
Fed target bands are silently copied into this projection. They remain queryable in source-clean.

As a schema rule, publish only columns with an explicit definition, source, unit/type, and null
policy. Reject accidental extra columns and `inf`/`-inf`, not only pandas `NaN`. The exact column
allowlist and order must be shared by the CSV writer, tests and warehouse migration. Source
snapshot, policy version and any quality-run metadata belong in the audit manifest/log, not in
each daily row as a guessed market time.

### 14.4 Date alignment and missing-value decisions, in execution order

These rules apply **only to the selected daily EDA projection**. They never overwrite a source-clean
long-table value. They are based on dates and patterns present in the 32 local files, with the
external release references in §8 used only to explain why the result must not be called PIT-safe.
This is the observation-date EDA rule, not Rule B for a PIT/model join. A future PIT implementation
must use the availability registry and `available_at_utc <= decision_at`; it must not substitute a
guessed `published_at` for missing evidence. Until then, the EDA output keeps the explicit
`unverified_release_time` status.

| Group | Join / missing action | Bound and rejection | Why |
| :--- | :--- | :--- | :--- |
| Nine market closes | Exact source `trade_date` on gold date; require finite, valid `price_status`. | If that market has no valid same-date close, reject the gold row. No carry of market OHLC or close across market holidays, even if gold traded. | Repeating yesterday's price fabricates a flat market move. |
| `DFF` | Exact `obs_date = trade_date` and non-null value. | If source day is absent/null (e.g. 2026-09-18 snapshot edge), reject; no generic carry. | Effective rate is daily and an edge may be ingestion lag, not a closure. |
| `DGS2`, `DGS10`, `DFII10` | Exact non-null value first. If absent **or explicit source-null**, consider last non-null observation. | Carry only one consecutive missing **gold session**, ≤5 calendar days from the used observation, with closure-like co-missing evidence in at least two of these three Treasury series. Never carry beyond the source snapshot's last date, before first observation, or over a second missing gold session; otherwise reject. | The raw files actually contain null holiday rows; a no-row-only rule would fail. Co-missing plus a narrow bound is stronger than a generic forward-fill. |
| `STLFSI4` | Backward as-of to last **non-null** weekly observation date. | Use if source-period age is ≤14 calendar days and the source observation is not after the gold date. Record a skipped null weekly row if one exists; reject a longer gap. | Weekly levels describe the latest observed week, not a new daily measurement. No evidence supports automatically raising 14 to 21 days. |
| `CPIAUCSL`, `PCEPI`, `UNRATE`, `M2SL` | Backward as-of to the last **non-null** monthly observation. Explicit null source months stay null in the long table; the EDA row may reuse the previous valid observation. | `month_lag = 12×(gold_year − used_obs_year) + (gold_month − used_obs_month)` must be 0, 1 or 2, and `used_obs_date ≤ trade_date`; otherwise reject. Never backfill before series start or use a value from a later observation month. | The September 2026 snapshot can legitimately have July PCE as the latest known period. A fixed 62-day **observation-age** cap would misclassify it. The two-month bound covers the observed lag or one skipped month where supported; a third month is excluded rather than indefinitely carried. |

For the monthly rule, `2025-10-01` CPI/UNRATE source rows remain null. A gold row in October may
use the September source value with `*_skipped_null_period=True`; `*_obs_date` must say
`2025-09-01`, and `*_age_days` is measured from that **used** date, not from the skipped October
placeholder. A gold row on 2025-10-20 therefore records age 49 days, never 19. The status means
"last valid observation reused"; it does not invent an October CPI or unemployment release. If
the latest value is older than the two-month bound, reject the daily row. Recompute the number of
such rows from the actual snapshot; the old 46-cell experiment is not the new acceptance value.

Likewise a July 2026 PCE period can appear in a September 2026 **EDA** row because its
`month_lag=2`. On 2026-09-18, an August PCE observation was not yet in the source publication;
the EDA join must carry the July *observed* level with truthful provenance, not create an August
value or label the July observation "79-day-stale release." For model use, switch to verified
publication/first-seen times and vintages before claiming the July level was available at a
particular gold bar-end.

The algorithm must first classify source state (`observed`, `source_null`, `no_source_row`,
`outside_coverage`) before applying a rule. A failed numeric parse is not `source_null`. A
`source_null` may be skipped only by the explicitly named Treasury/weekly/monthly rule; it must
not silently disappear from the long table. Apply the same classification on each run so a
changed raw snapshot changes the audit transparently. A run with no qualifying prior observation
must reject the daily row, not use zero, a mean, the following release, or a related series as a
numeric surrogate.

### 14.5 Provenance, units, return calculations, and availability status

For each promoted FRED measurement, export non-null `<feature>_obs_date` (the **used, non-null**
source observation date), `<feature>_age_days` (gold `trade_date` minus that used date),
`<feature>_is_carried` (true only when a same-date missing/explicit-null Treasury cell is replaced,
or when a low-frequency source-null period has been skipped), and
`<feature>_availability_status = unverified_release_time`. Monthly and weekly values ordinarily
remain constant between observations; this normal as-of reuse is represented by `obs_date`/age,
not mislabeled as an imputed missing observation. Add `<feature>_skipped_null_period` for the five
low-frequency features, defaulting to false when no null source period was bypassed. These booleans
must be true/false, not null. For each of the four monthly features also export non-null
`<feature>_observation_month_lag` (0, 1 or 2), calculated from the **used** observation month;
this exposes the actual acceptance-boundary check to EDA and tests. `age_days` must be ≥0 and
computed from the value **actually used**.

For nine market close features, the exact-date source key is `trade_date` and the market-wide
availability status is `session_label_only_not_bar_end`. For `gold_close` retain
`gold_volume_status` and `gold_ohlc_valid` as non-null diagnostics. A separate non-null
`outlier_review_status` has values `not_flagged` or `unresolved` for the known candidates until
verified. Do not infer "confirmed real" from internal OHLC consistency alone. If a new outlier
detector flags a row, add an audit record and retain its price unless source validation proves it
unusable. The selected CSV contains **no** `available_at` timestamp while historical release/bar
times are unverified; status is not a substitute timestamp. It also contains no fabricated
`published_at` or `decision_at`; the decision rule in §8.2 belongs to the future PIT/model stage.

Compute `yield_curve_10y_2y = treasury_10y − treasury_2y` **after** the component rules and in
percentage points. Export `yield_curve_10y_2y_is_carried =
treasury_10y_is_carried OR treasury_2y_is_carried` and
`yield_curve_10y_2y_age_days = max(treasury_10y_age_days, treasury_2y_age_days)`; never add two
yield levels or reinterpret a percentage point as a percentage return. Compute
`gold_return_1d = gold_close / previous_valid_gold_session_close − 1` on the full validated gold
calendar **before** trimming/filtering the EDA table. Compute `sp500_return_1d` on the S&P 500's
own validated sessions **before** joining to gold dates. Then require both derived returns to be
finite on each retained row. A return is a dimensionless fraction (0.01 = 1%); do not multiply by
100 in storage. This prevents a removed EDA row from changing the interval of the next row's
return. No one-day-ahead target, future price, or `shift(-1)` output belongs in CLEAN.

The wide schema must not include optional `gold_cot_*` or `*_spread` columns with structural
nulls. Their native values and units remain in the COT/macro long tables; later EDA can inspect
their shorter overlap separately. `ES=F`, the unpromoted Treasury maturities and Fed target bands
remain equally accessible. **All 32 sources are cleaned/validated even though only a selected
subset is promoted.**

### 14.6 Complete-case row selection and exclusion audit

Keep one candidate record for **every gold session in the configured window** until all feature
and derived-value checks have run. Retain it in `quant_daily_features.csv` only when every column
in the published allowlist is non-null, every required numeric value is finite, and required
source/date/status checks pass. The 0-null claim covers measurement **and metadata** columns.
Remove a candidate row only from the wide table, never from its source-clean long tables. A
missing required market close, expired/unsupported carry, pre-coverage observation, invalid
required value, or source-snapshot edge must have a log entry; an unexplained omission fails.

Write `quality/quant_daily_features_exclusions.csv` with at least
`trade_date`, `failed_columns`, `mechanism`, `source_series`, `source_state`, `used_obs_date`,
`age_or_period_lag`, `rule_id`, `detail`. `mechanism` uses a controlled vocabulary:
`missing_market_session`, `invalid_market_value`, `missing_daily_macro`,
`unqualified_treasury_gap`, `expired_weekly`, `expired_monthly`, `outside_source_coverage`,
`missing_derived_return`, `snapshot_edge`. If several conditions fail on a date, record all of
them (one row per date/reason or a deterministic structured list); never report only the first
failure. Every excluded gold date must appear in the log, and no retained date may appear as
excluded. Reconcile `candidate_gold_sessions = retained_wide_rows + distinct_excluded_dates`.

Outlier flags **alone** do not exclude a date. Retaining a suspicious gold/silver row with
`outlier_review_status=unresolved` makes the concern visible to EDA. A later decision to exclude
one needs an evidence-backed policy version and fresh row-count reconciliation. Likewise, a
source-null CPI row stays in `cleaned_macro_indicators.csv` even if the wide EDA row uses an older
value. The audit should count source-null cells, bounded carries, skipped monthly periods,
observed values, and exclusions separately, by source and year.

The one-gold-trading-day **future horizon** must eventually be constructed from the unfiltered
gold-session calendar: `next_gold_trade_date(t)` is the next actual gold session, not the next
retained EDA row. Do not calculate it with `shift(-1)` after exclusion. CLEAN may verify this
calendar relation in tests, but does not export a future target yet.

### 14.7 Warehouse, atomic publication, and compatibility

`db_loader.py` currently creates/loads **four** tables and has fixed columns. The new wide CSV
cannot load correctly until `quant_daily_features` is migrated to the **exact new allowlist**.
The load policy has four mandatory obligations:

1. **Schema contract.** Drop/retire legacy nullable numeric volume, COT and credit-spread columns
   from the published wide table; add the selected provenance/status columns with explicit `DATE`,
   integer, boolean and text types; keep `trade_date` unique; and reject missing, extra or wrongly
   typed columns. The active table must not retain optional fields merely because an old consumer
   expects them.
2. **Staging and atomic publication.** Load into a staging/versioned table, validate there, and
   swap the published table only inside a transaction or equivalent atomic publication step. Keep
   the old table recoverable until the replacement passes. Never truncate the active table before
   validation.
3. **CSV↔database parity.** Compare row counts, sorted primary-key sets, column order/allowlist,
   database types, date ranges, numeric finiteness and per-column null counts. The four CSV tables
   and four active warehouse tables must represent the same raw snapshot and policy version. The
   exclusion log remains a non-warehouse audit artifact, not a fifth Postgres table or a fifth model
   dataset.
4. **Failure, compatibility and rerun.** A failed load leaves the previous published tables
   intact and reports the failed gate. Existing consumers of retired columns must be inventoried
   and migrated intentionally. A successful rerun on the same raw snapshot and policy must be
   idempotent, with the same keys, values and null counts.

Update `database_schema.md`, data-source documentation and loader tests when implementation occurs.

CLEAN should build all four CSVs and the audit in staging, validate them as one consistent source
snapshot, then publish atomically where practical. If any required raw file, schema gate, 10-year
coverage gate, zero-null gate or CSV↔warehouse reconciliation fails, leave the previous published
outputs intact and fail with a clear reason. Compare row counts and key sets on reruns; re-running
the same snapshot/policy must give the same rows and values. The negative WTI close, the 3,287
`DFEDTARL` zeros and the `DGS20` structural gap must remain untouched in source-clean. Do not
replace unavailable timestamps with midnight, null with zero, or source nulls with carried values
inside those long tables.

---

## 15. Implementation sequence and dependency gates

This sequence is for the **later code change**, not work performed by writing this document.
Implement it from the existing 32 raw CSVs first; neither a network re-fetch nor COT history
extension is required to establish the CLEAN rules. A later re-fetch must rerun the same gates and
produce a new audit, not inherit counts from the saved snapshot.

### Step 0 — Choose the declared output mode before joining

Publish the four-table result as **observation-date EDA mode** only. Record
`feature_status = exploratory_observation_date_aligned_not_pit` and do not add fabricated
`published_at`, `available_at` or `decision_at` values. If the requested deliverable is instead a
PIT/model table, stop at this gate until the versioned availability/vintage registry in §8.1 and
the verified gold bar-end in §8.2 exist. Do not silently upgrade an EDA join to PIT because its
row count is complete.

### Step 1 — Freeze and audit input contract

Record the 32-file inventory, row/key counts, date ranges, source-null counts, file snapshot IDs,
and the `2016-08-31` candidate-window floor. Compare with the saved baseline (§2, §11) but do
not make those snapshot counts permanent constants. Fail on absent file, invalid/duplicate key,
unparseable required field or unsupported source schema. This establishes which source version
all four outputs represent.

### Step 2 — Keep the three source-clean long tables trustworthy

Apply §14.2 independently to market, FRED and COT; test row/key reconciliation and source-unit
preservation. In particular verify the negative `CL=F` close, true target-rate zeros and the
`DGS20` structural null stretch are **retained**. Do not fetch 2010 COT as an implicit part of
cleaning. COT archive extension can be proposed as a separate, validated ingestion change later.

### Step 3 — Build and validate the complete-case EDA table

Start with all gold-session candidate dates, calculate each market's return on its own original
calendar, apply the 18-feature rules (§14.3–14.5), then compute the yield curve and statuses.
Generate the exclusion audit (§14.6) before publishing the filtered result. Assert all exported
columns are non-null/finite where numeric, keys are unique, provenance points to an existing
earlier-or-same source observation, flags match actions, and retained span is at least ten years.
Do **not** create a model matrix, release timestamp or future target. No historical simulation row
count is evidence of correctness; the new policy needs its own row and reason reconciliation.

### Step 4 — Bring PostgreSQL and documentation into the same contract

Stage and migrate the `quant_daily_features` schema as in §14.7, so it contains **only** selected
zero-null fields and does not retain legacy optional COT/credit/volume columns with nulls. Load
the four CSVs and compare CSV/DB row counts, date ranges, primary keys, column lists, types and
null counts; roll back on failure. Keep the audit CSV outside the loader's four-table list.
Update the related data-source/schema/run documentation to describe the new EDA view and its
non-PIT status. If a production database contains consumers of removed wide columns, inventory
them and migrate intentionally before retiring the old schema.

### Step 5 — Run reproducible QA and publish a fresh result summary

For the saved local raw snapshot, run CLEAN without INGEST, verify tests in §16, and record actual
retained/excluded rows, per-source nulls, all-column wide nulls, year coverage, carried/skipped
counts and outlier flags. Then run the four-table LOAD against a test warehouse and verify
reconciliation. A full INGEST→CLEAN→LOAD rerun is a **separate** check because it changes the raw
snapshot and may change numbers. The result summary must label which snapshot and policy version
produced it. Do not replace prior cleaned files or warehouse tables unless all gates succeed.

The two 2026 anomalies may remain `unresolved` and flagged while CLEAN passes. To call the result
model-ready later, obtain the vendor/venue gold bar-end, verified publication/first-seen times,
historical vintages, and the precise target/decision rule; that is a separate model-stage gate.

---

## 16. Acceptance tests and quality gates

Tests must inspect the generated CSV **and** loaded warehouse, not just a notebook simulation.
Numbers in §2, §7 and §11 are saved-snapshot diagnostics; except where a fixture explicitly uses
that snapshot, use dynamic reconciliations instead of hard-coded future counts.

| # | Gate / scenario | Required result |
| :--- | :--- | :--- |
| T1 | Raw inventory and keys | Exactly 10 market + 21 FRED + 1 COT file; required columns present; one valid, unique source key per file; unsupported schema fails by filename. |
| T2 | Source-clean rows | All accepted raw records represented once in the proper long table, with native value/unit and source-null status preserved. Non-empty bad numeric text is not silently converted into an ordinary missing observation. |
| T3 | Saved-snapshot source edge cases | `DFEDTARL` keeps its 3,287 zero values; `DGS20` keeps 1,761 nulls in the noted structural stretch; WTI retains its negative close. These are **fixture checks**, not claims for new fetches. |
| T4 | Whole-file EDA completeness | `quant_daily_features.csv` is nonempty, has exactly the published allowlist, unique sorted `trade_date`, **0 nulls across all columns**, and no non-finite required numeric value. No optional COT/credit/numeric-volume columns. |
| T5 | Temporal coverage and snapshot diagnostic | Retained minimum and maximum gold session dates span ≥10 calendar years. No generated weekend/holiday rows without an actual `XAUUSD` source session. The saved snapshot may be fixture-checked as 2,528 retained dates and 72 excluded dates, but that is a diagnostic, not a production row-count target. |
| T6 | Market closures and DFF | Required same-date market close or `DFF` missing/invalid causes an audited exclusion; none is replaced by a prior close or zero. On the saved fixture, the four diagnostic exclusions must reconcile to the dates in §7.2; a changed raw snapshot must be re-audited rather than forced to four. |
| T7 | Treasury explicit-null carry | A source-null holiday-like row and a no-row gap are both recognized; carry occurs only for one missing gold session, ≤5 days, with co-missing evidence, never beyond source snapshot edge. Value equals the actual prior observation; date/age/flag agree. Longer/unexplained gap is excluded. |
| T8 | Weekly and monthly boundaries | Weekly age 14 accepted, 15 rejected; monthly month-lag 2 accepted, 3 rejected; no as-of join selects a future observation or backfills before first valid record. |
| T9 | 2025-10 monthly source nulls | The two source-clean nulls remain; any retained October EDA cell uses the prior **valid** period with that period's true date/age and `skipped_null_period=True`. It is never represented as an observed October release. |
| T10 | 2026-09 monthly snapshot case | July PCE in a September EDA row is labelled observation-date aligned and month-lag 2; no August PCE is fabricated or promised by re-fetch. A future changed snapshot is re-audited. |
| T11 | Source/COT/credit boundaries | COT and daily credit spreads remain in their long tables, not the zero-null wide table; no guessed `published_at`, weekly credit cap, or pre-coverage spread fill. |
| T12 | Returns and derived curve | Returns use each asset's original valid session calendar before EDA exclusions; yield spread equals component subtraction in percentage points; removing an EDA row cannot change a neighboring return or future one-gold-session mapping. |
| T13 | Timezone and dates | A known UTC instant converts correctly to `Asia/Bangkok` across US standard/daylight time; US `trade_date` stays unchanged. FRED/COT date-only fields do not acquire a made-up 00:00 timestamp. |
| T14 | Volume/price/outliers | Source zero volume remains 0 with proper status; index not-applicable vs futures zero is distinguished; OHLC anomalies/2026 outliers are flagged, not auto-rewritten or threshold-deleted. |
| T15 | Exclusion reconciliation | Set of candidate gold dates = retained dates disjoint union distinct excluded dates; every rejection has all reasons/source states, no orphaned or duplicate accepted key. |
| T16 | Availability truth | Every exported availability status is non-null and says release/bar time unverified where appropriate; no fabricated `published_at`/`available_at`/`decision_at`, no `model_ready`, and no claim of PIT safety. |
| T17 | Database parity and rerun | Four active DB tables match four CSV contracts, row counts, types, keys and null policy after migration; no legacy nullable optional wide fields; failed load leaves old published table intact; same raw/policy rerun is deterministic. |
| T18 | PIT availability fixture (future model stage) | When an availability/vintage registry is supplied, every selected value satisfies `available_at_utc ≤ decision_at`, uses the latest eligible vintage, and reports separate `age_since_obs` and `age_since_available`. Without that registry, the test must fail closed to `not_pit` rather than infer publication from `obs_date`, `report_date`, `ingested_at` or a guessed calendar rule. |

The *previous* master had 2,526 candidate gold sessions, 194 nulls across 18 measurements and
2,454 already-complete rows in this window. The implemented run yielded 2,526 candidates,
2,522 retained rows and four excluded dates; the selected 74-column EDA CSV has 0 null cells.
`market_prices` has 92,227 rows/0 null cells, `macro_indicators` 176,810/7,204, and
`cot_positioning` 455/0. These are snapshot results, not fixed production pass/fail targets.

---

## 17. Post-clean EDA handoff and remaining research gates

The zero-null daily table is the **starting sample for post-clean EDA**, not the end of analysis.
EDA should report a data dictionary with units and examples; raw/source-clean missingness by
series/time; the number and calendar pattern of excluded gold dates; observed vs carried/skipped
feature counts; price, yield and macro distributions; outlier-review flags; calendar/seasonality
changes; and relationships to a **later-defined** next-gold-session target while preserving
temporal ordering. At least three concrete findings should connect a figure/table to a pipeline
or feature-design choice. Compare the retained EDA sample with the full gold calendar to detect
selection bias: zero null does not mean omitted days are unimportant.

Before model training/backtesting, separately define the decision instant relative to the
provider's `XAUUSD` daily bar, confirm availability/first-seen timestamps of other markets and
macro/COT releases, obtain vintage-aware historical macro values or declare a non-PIT limitation,
then build the next-gold-trading-day price target from the **unfiltered** gold calendar. Fit any
scaler/imputer/feature selector only inside temporal training folds. Do not reuse
`exploratory_observation_date_aligned_not_pit` as a model-ready status. The data cleaning rules
can be complete for EDA while these model-specific gates remain open.

Potential additions, **not required to finish CLEAN**, are verified historical COT coverage,
licensed longer credit-spread history, exact provider bar timestamps and revision vintages,
and—only if the objective changes to Thai gold prices—USD/THB plus a Thai quote/unit/premium
series. Each addition increases ingestion/schema/availability complexity and requires a new audit;
none should be silently inserted to make today's 32-source dataset look complete.

The new CLEAN outputs and four active warehouse tables have been checked for matching row counts,
primary keys, column order and null totals. `quant_daily_features` contains 2,522 rows and 0 null
cells; the excluded-date audit is outside the warehouse. A separate legacy `gold_model_ready`
table may still exist in a local warehouse but is not refreshed or used by this pipeline. The
availability/vintage gate for model training remains open (§8, §17).
