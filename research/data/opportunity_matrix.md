# Phase 46 — Database Opportunity Matrix

**Warehouse:** live Docker PostgreSQL `quant_warehouse`  
**Snapshot:** `783:783:`; `REPEATABLE READ, READ ONLY`; user `quant`  
**Scope:** aggregate/schema metadata only. No target, feature vector, model, or external/synthetic observation was created.

## Inventory mapped to research mechanisms

| Internal table / fields | Observed coverage | Possible mechanism | Prior-work and timing / integrity assessment |
| --- | --- | --- | --- |
| `market_prices.close` for XAUUSD/XAGUSD | 2,582 daily rows per symbol, 2016-11-06–2026-11-05; TradingView/OANDA, `1d`; no null close or invalid OHLC. | Own-series conditional variance; cross-metal price discovery. | Own-series return/volatility families are extensively tested. XAU/XAG date and raw timestamps match on all 2,582 paired dates, but neither first availability nor bar completion is authenticated. Silver's 2026-01-29 extreme remains unresolved. |
| `market_prices.volume` for XAUUSD/XAGUSD | All 2,582 rows marked `observed`; distinct values: XAU 2,570, XAG 2,521; ranges 4–2,759,675 and 3–907,179 respectively. | Reported activity/participation shock may precede conditional variance. | No volume-based candidate appears in the Phase23 dedup catalog reviewed here. However the internal data dictionary says economic interpretation is unverified; `volume` may not represent comparable trade volume. First-available/bar-close time is also unknown. Candidate is novel enough to screen, not eligible to fit. |
| `market_prices` `^GSPC`, `^VIX`, `DX-Y.NYB` OHLC | 2,513 / 2,515 / 2,514 daily rows through 2026-11-05; yfinance; interval, exchange, and raw provider timestamps are `not_supplied`. | Cross-market volatility spillover or equity risk-state features. | S&P own-variance and DXY own-variance were already modeled; VIX/cross-source signal families were screened. Missing source event/availability clocks block same-origin or lag claims. |
| `quant_daily_features` | 2,068 gold-session rows; all `exploratory_observation_date_aligned_not_pit` / `session_label_only_not_bar_end`; 93 unresolved outlier reviews. | Cross-asset or macro state features. | Not PIT-safe. Age/carry fields show stale values (e.g., CPI older on 2,003 rows), but observation date does not establish publication availability. Exclude for point-in-time validation. |
| `macro_indicators` (`CPIAUCSL`, `DFF`, `DFII10`) | 118 CPI rows (1 null), 3,653 DFF rows, 2,609 DFII10 rows (110 null), through 2026-11-05 for daily series; fields have observation/source-ingest dates only. | Inflation, policy-rate, or real-yield state may alter gold risk premia. | Macro/COT families were screened before; release/vintage/first-available times are absent. New rate surprises cannot be reconstructed safely. |
| `cot_positioning` GOLD | 522 weekly report-date rows, 2016-11-08–2026-11-03; fields include open interest and trader-group positions; only report/ingest dates. | Crowded speculative positioning may increase liquidation/variance risk. | COT-related features were previously screened; publication/availability time and vintage history are missing. Current positions cannot be assumed available on report date. |
| Intraday quote/event/MBP tables | None found among public database tables; `market_prices` intervals are `1d` or `not_supplied`. | Synchronized co-jump intensity or intraday lead-lag. | Required observations are absent; this direction is not constructible from daily OHLC. |

## Candidate hypotheses (maximum five; three screened)

### H46-1 — Reported-volume surprise and next-session gold variance

- **Mechanism:** unusually high reported activity can reflect participation/attention changes that precede uncertainty in the next native gold interval.
- **Required fields:** `market_prices(symbol='XAUUSD', trade_date, volume, volume_status, close)`.
- **Candidate feature:** `x_t = log(1 + volume_t) - median({log(1 + volume_{t-j}) : j = 1, ..., 20})`, exactly 20 prior native rows, only if all required volumes are positive and marked observed. This is a proposed definition; it was not computed.
- **Target/horizon:** next native XAUUSD squared close-log-return, `y_t = [log(close_{t+1}/close_t)]^2`, h=1.
- **Availability rule:** volume and close at t must be evidenced as available after the completed t bar and before the t+1 target interval begins; native date order alone is insufficient.
- **Prior-work comparison:** distinct from the Phase23 return/volatility catalog in the artifacts reviewed; no prior volume hypothesis was located. This is a novelty screen, not proof that no undocumented earlier experiment exists.
- **Falsification if eligible:** paired OOS QLIKE difference (candidate minus fixed EWMA(0.94)); claim improvement only if the upper endpoint of a two-sided 95% circular moving-block bootstrap interval is below zero (10,000 replicates, fixed block length 20 native observations). One horizon, one candidate comparison. No fitting is authorized by Phase46.
- **Screen:** internal values `PASS`; prior-work distinctness `PASS_WITH_LIMIT`; volume semantics/instrument comparability `UNVERIFIED`; prediction-time availability `UNVERIFIED`; fresh sealed evaluation interval/access history `FAIL`. **Not eligible for Phase46 experimentation.**

### H46-2 — Silver-to-gold lagged variance spillover

- **Mechanism:** silver price discovery may precede a change in gold risk when the two precious-metal markets transmit information at different rates.
- **Required fields:** daily XAGUSD and XAUUSD closes.
- **Candidate feature:** strict-prior relative return `x_t = log(XAG_{t-1}/XAG_{t-2}) - log(XAU_{t-1}/XAU_{t-2})`; target next native XAUUSD squared log-return; h=1.
- **Availability rule:** both t−1 source observations must have been available before the gold t origin. Matched date/timestamp fields do not prove first availability.
- **Prior-work comparison:** close to previously explored lagged cross-asset spreads and price relationships; no evidence yet that a materially distinct mechanism remains.
- **Falsification if eligible:** one fixed h=1 paired QLIKE comparison against EWMA; improvement requires the frozen two-sided 95% circular block-bootstrap upper endpoint below zero (10,000 replicates, 20-row blocks), with no feature search.
- **Screen:** source values `PASS`; distinctness `FAIL/UNVERIFIED`; timing `UNVERIFIED`; XAG integrity `UNVERIFIED` pending resolution of the source-unresolved 2026-01-29 move; fresh sealed evaluation interval/access history `FAIL`. **Not eligible.**

### H46-3 — COT speculative crowding and next-week gold variance

- **Mechanism:** a high net speculative position relative to open interest may increase liquidation risk.
- **Required fields:** GOLD `net_speculative_position`, `open_interest`, `report_date`, plus XAUUSD close history.
- **Candidate feature:** `positioning_t = net_speculative_position_t / open_interest_t`, only when `open_interest_t > 0`; target cumulative next-five-native-observation gold squared log-return; h=5.
- **Availability rule:** feature timestamp must be the first verified publication/receipt time, not the COT report date. The current database does not record this clock or vintage history.
- **Prior-work comparison:** COT and cross-source positioning signals have already been screened; this ratio may be a transformation of the same positioning mechanism, not a novel hypothesis.
- **Falsification if eligible:** one fixed h=5 paired QLIKE comparison to EWMA, using only reports whose release time and vintage can be proven; improvement requires the frozen two-sided 95% circular block-bootstrap upper endpoint below zero (10,000 replicates, 20-row blocks).
- **Screen:** internal fields `PASS`; distinctness `FAIL/UNVERIFIED`; data frequency `PASS`; release/availability `FAIL`; fresh sealed evaluation interval/access history `FAIL`. **Not eligible.**

## Integrity findings

- **XAG extreme:** remains unresolved; record is marked observed with valid OHLC, but those checks do not establish that the −0.3050537 log return on 2026-01-29 is a real market event rather than a source issue. Preserve the row and do not correct/delete it. See Phase23's event audit and Phase46 independent integrity review.
- **Cross-asset timing:** XAU/XAG have matching daily raw/derived timestamps across 2,582 matched dates; this is alignment evidence only, not proof of bar completion or first availability. yfinance provider timestamps are literally `not_supplied`.
- **Co-jump inputs:** absent from current database tables; no daily OHLC proxy is accepted as a substitute.
- **Macro/COT clocks:** observation/report and ingestion dates exist, publication/revision/first-available times do not.
- **Volume semantics:** reported volume values vary, but the internal data dictionary explicitly marks their economic meaning as unverified. Do not label them contracts, trades, or tick counts without evidence.

## Phase46 screening decision

No candidate passes every mandatory gate. H46-1 is the only materially novel lead identified, but its reported-volume meaning and availability clock are not established and no fresh evaluation period exists. H46-2 and H46-3 are duplicates or close variants of prior work and also fail integrity/timing gates. Co-jump remains unavailable.

**Final decision:** `BLOCKED_TEMPORAL_VALIDITY`. The independent reviewer returned `PASS_WITH_LIMITATIONS`; no candidate passes the frozen gates. No target construction, feature computation, model fit, score, or holdout access occurred. Exact read-only inventory SQL: [`phase46_queries.sql`](phase46_queries.sql); source snapshot: [`phase46_snapshot_manifest.json`](phase46_snapshot_manifest.json); reviewer record: [`../audits/phase46_independent_review.md`](../audits/phase46_independent_review.md).
