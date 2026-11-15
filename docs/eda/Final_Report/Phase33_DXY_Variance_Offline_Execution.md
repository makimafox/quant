# Phase 33 — DXY Frozen Offline Variance Execution

**Execution date:** 2026-11-09  
**Terminal decision:** `BOUNDED_OFFLINE_NEGATIVE_RESULT`  
**Classification:** Exploratory development-sample result; not PIT, independent holdout, prospective, or trading evidence.

## 1. Executive decision and scope

The Phase32 protocol passed Gate A, the live source passed Gate B in two independent read-only transactions, the exact causal panel/targets/folds passed independent Gate C, one 99-fit Ridge versus EWMA(0.94) run completed, and Gate F independently recomputed every saved row score and bootstrap upper bound. Ridge did not meet the frozen continuation rule at h=1, 5, or 20. The pooled Ridge-minus-EWMA QLIKE differences were positive at all three horizons, with positive upper bounds. The frozen comparison therefore rejects the preregistered Ridge-improvement claim for this explored sample. It does not establish statistically significant EWMA superiority or generalize to prospective use.

This was exactly one model execution: 99 Ridge fits (90 inner alpha fits plus 9 outer refits), 3,727 paired out-of-fold origin keys, and 7,454 row-level model scores. No alternatives, additional features, thresholds, retries, or horizon substitutions were run. A Gate C validator implementation defect was preserved and corrected before model execution; a post-fit statistics serializer defect was also preserved and repaired using already-saved outputs only. Neither event caused an additional fit or score pass. Details are in `gate_c_attempt_log.json` and `phase33_execution_attempt_log.json`.

## 2. Phase32 protocol identity and reviewer conditions

Frozen source artifacts are under `reports/figures/2026-11-09_15-36-00_phase32_dxy_offline_readiness/`; the Phase32 report is `EDA/Final_Report/Phase32_DXY_Offline_Research_Readiness.md`. The Phase32 protocol bundle digest is `06dc10aebe616b05de107130da9c3ded46e11d79f76598d958cc1adf1c4f38d2`. Phase33 rechecked all 22 protocol-manifest component hashes/sizes and all 24 deliverable-manifest entries; no mismatches. The exact Phase33 protocol lock hash is `7771f22463c1f0d4758ae62365ba3254f4cb624c8e3e9c156ea9f21aeed06903`.

- **Gate A:** `GATE_A_PASS`, independently reviewed by `p33_gate_a_protocol`; split review passed; statistical review reconciled bootstrap implementation details with Phase33 Gate F’s reproducibility clause. See `gate_a_protocol_review.json` and `protocol_lock.json`.
- Phase32’s model contract contains a nonexistent module path (`quant.eda.offline_volatility_training` / `src/quant/eda/offline_volatility_training.py`). Its own source-hash map pins `src/quant/models/offline_volatility_training.py` SHA-256 `91073fd32194d48ebf884fc0d74e9c2ddd6759ce0f9e77926321cd24ec440797`, which contains `select_and_fit_outer_fold`; the function identity was unambiguous and the discrepancy is recorded in the protocol lock without modifying Phase32.
- Phase32 froze bootstrap method, seed, replicate count, pooling, and quantile level but not RNG allocation/order or interpolation. Phase33 records its concrete implementation (one `default_rng(2701)` stream, h order 1/5/20, fold order 1/2/3, NumPy linear quantile). Gate F independently replayed that run exactly. This proves reproducibility of the recorded Phase33 realization, not a unique protocol-level bootstrap sequence across all conforming implementations.
- **Gate A reviewer condition:** exact live schema, provider labels, ordered key digest, and ordered close digest must match before derivation. Gate B met it.

## 3. Gate B — live PostgreSQL source fingerprint

Source: `quant_warehouse.public.market_prices`, exact `symbol='DX-Y.NYB'`. The Gate B producer query was in a PostgreSQL `REPEATABLE READ, READ ONLY` transaction, snapshot `777:777:`, from 2026-11-09 09:13:46.753544 UTC to 09:13:46.801203 UTC. Independent Gate B reviewer used a second read-only repeatable-read transaction on snapshot `777:777:` beginning 09:15:22.276267 UTC. Snapshot identity is recorded, but equality is established by data/schema hashes, not by snapshot identifier alone.

| Gate B value | Phase32 expected | Phase33 producer actual | Independent reviewer | Match |
|---|---|---|---|---|
| rows | 2,514 | 2,514 | 2,514 | yes |
| date range | 2016-11-07–2026-11-05 | same | same | yes |
| database | `quant_warehouse` | same | same | yes |
| schema SHA-256 | `98dc9a2245965bd0b2a8de0f746f959e0e156912a249a99cdaaf37ab35ffdff2` | same | same | yes |
| primary key | `(symbol, trade_date)` | same | same | yes |
| date-key SHA-256 | `23a35c2312b96c1e94e9e26b1cd548fb12cb53df7401c0140ba5cd971c93a152` | same | same | yes |
| ordered-close SHA-256 | `32cda574bf34af05026e2318e423acf863452672c39281c74d9013d13a20f482` | same | same | yes |
| duplicate / invalid close rows | 0 / 0 | 0 / 0 | 0 / 0 | yes |
| strict ascending keys | required | passed | passed | yes |
| labels | `source=yfinance`; provider symbol/exchange/interval `not_supplied` | exact match | exact match | yes |

The 18-column observed schema hash matches the frozen contract. No raw source rows were persisted. Provider instrument identity, venue, interval, session definition, close completion/availability, and point-in-time history remain unauthenticated. Exact Gate B expected/actual detail is `gate_b_source_fingerprint.json`; independent review is `gate_b_independent_review.json`.

## 4. Gate C — features, target and information cutoff

Feature formulas and stable IDs are the four reused Phase32 close-only features. Origin t uses data only through t−1; full panel warmup is source row 21 (22 closes), producing 2,493 complete feature rows. No source values, feature rows, or target values are written as a dataset.

| Feature ID | Exact formula | Prior information cutoff |
|---|---|---|
| `squared_return_lag1` | `r[t−1]^2`, `r[i]=ln(C[i]/C[i−1])` | t−1 |
| `realized_variance_5_lag1` | mean `r[i]^2` for i=t−5..t−1 | t−1 |
| `realized_variance_20_lag1` | mean `r[i]^2` for i=t−20..t−1 | t−1 |
| `volatility_of_variance_20_lag1` | population std (`ddof=0`) of `r[i]^2` for i=t−20..t−1 | t−1 |

For h∈(1, 5, 20), target is `RV[t,h]=Σ(j=1..h)(ln(C[t+j]/C[t+j−1]))²`; it is cumulative unannualized squared log return, ends at source row t+h, and is not square-rooted. Eligible target origins are source rows 21 through N−1−h. Counts are 2,492 / 2,488 / 2,473. h=1 has 27 exact zero targets; h=5 and h=20 have none. All targets were finite and nonnegative. Targets were constructed only after Gate A and independently passed Gate B.

Gate C feature-panel keyed hash: `16157cb3dd2821a2ee07ac355900427a6d3deb87983eecf127b31cf964b37d9d`. Target keyed hashes: h1 `834e8909eb4559deff95e073fe3df83ef97f3aeeebefd605c079c0baa70af307`; h5 `8caaa8aa6e5a86dc93d5a871c558715ad5e6f25de6721d55f23f56668f8360e6`; h20 `e91a3cedbfd78038ef4eefe49bff812e1c173dc83611b9053f46d345668b8fcf`. Phase32 did not have feature/target value hashes; these are Phase33 integrity identifiers, not historical comparisons.

Independent Gate C reviewer separately queried PostgreSQL read-only, rebuilt only the same four features and three targets in memory, and matched all hashes and exact membership, with no fit/score or raw data persistence. See `gate_c_causal_contract.json`, `gate_c_fold_membership.json`, and `gate_c_independent_review.json`.

## 5. Fold dates, support, purge and nesting

For each h, `N_h=N−21−h`; outer boundaries are floor of 50%, 67%, 84%, then N_h. Outer and inner train/purge/validation segments below list **origin-date labels** and inclusive target-end date ranges. Every purge is exactly h native origins; no extra calendar embargo is used. All training label windows end strictly before their corresponding validation origin. Inner folds are nested within the outer post-purge training portion; the second inner training window may use earlier inner validation history only after it is strictly historical and purged before its own validation block. Date labels are not authenticated market clocks.

| h | split | train origins / label ends | purged origins / label ends | validation origins / label ends |
|---:|---|---|---|---|
| 1 | fold 1 outer | 1245; origin 2016-12-08–2021-11-17; end 2016-12-09–2021-11-18 | 1; origin 2021-11-18–2021-11-18; end 2021-11-19–2021-11-19 | 423; origin 2021-11-19–2023-07-28; end 2021-11-22–2023-07-31 |
| 1 | fold 1 inner 1 | 746; origin 2016-12-08–2019-11-25; end 2016-12-09–2019-11-26 | 1; origin 2019-11-26–2019-11-26; end 2019-11-27–2019-11-27 | 249; origin 2019-11-27–2020-11-20; end 2019-11-29–2020-11-23 |
| 1 | fold 1 inner 2 | 995; origin 2016-12-08–2020-11-19; end 2016-12-09–2020-11-20 | 1; origin 2020-11-20–2020-11-20; end 2020-11-23–2020-11-23 | 249; origin 2020-11-23–2021-11-17; end 2020-11-24–2021-11-18 |
| 1 | fold 2 outer | 1668; origin 2016-12-08–2023-07-27; end 2016-12-09–2023-07-28 | 1; origin 2023-07-28–2023-07-28; end 2023-07-31–2023-07-31 | 424; origin 2023-07-31–2025-04-04; end 2023-08-01–2025-04-07 |
| 1 | fold 2 inner 1 | 999; origin 2016-12-08–2020-11-25; end 2016-12-09–2020-11-27 | 1; origin 2020-11-27–2020-11-27; end 2020-11-30–2020-11-30 | 334; origin 2020-11-30–2022-03-28; end 2020-12-01–2022-03-29 |
| 1 | fold 2 inner 2 | 1333; origin 2016-12-08–2022-03-25; end 2016-12-09–2022-03-28 | 1; origin 2022-03-28–2022-03-28; end 2022-03-29–2022-03-29 | 334; origin 2022-03-29–2023-07-27; end 2022-03-30–2023-07-28 |
| 1 | fold 3 outer | 2092; origin 2016-12-08–2025-04-03; end 2016-12-09–2025-04-04 | 1; origin 2025-04-04–2025-04-04; end 2025-04-07–2025-04-07 | 399; origin 2025-04-07–2026-11-04; end 2025-04-08–2026-11-05 |
| 1 | fold 3 inner 1 | 1254; origin 2016-12-08–2021-12-01; end 2016-12-09–2021-12-02 | 1; origin 2021-12-02–2021-12-02; end 2021-12-03–2021-12-03 | 418; origin 2021-12-03–2023-08-03; end 2021-12-06–2023-08-04 |
| 1 | fold 3 inner 2 | 1672; origin 2016-12-08–2023-08-02; end 2016-12-09–2023-08-03 | 1; origin 2023-08-03–2023-08-03; end 2023-08-04–2023-08-04 | 419; origin 2023-08-04–2025-04-03; end 2023-08-07–2025-04-04 |
| 5 | fold 1 outer | 1239; origin 2016-12-08–2021-11-09; end 2016-12-15–2021-11-16 | 5; origin 2021-11-10–2021-11-16; end 2021-11-17–2021-11-23 | 422; origin 2021-11-17–2023-07-25; end 2021-11-24–2023-08-01 |
| 5 | fold 1 inner 1 | 738; origin 2016-12-08–2019-11-13; end 2016-12-15–2019-11-20 | 5; origin 2019-11-14–2019-11-20; end 2019-11-21–2019-11-27 | 248; origin 2019-11-21–2020-11-13; end 2019-11-29–2020-11-20 |
| 5 | fold 1 inner 2 | 986; origin 2016-12-08–2020-11-06; end 2016-12-15–2020-11-13 | 5; origin 2020-11-09–2020-11-13; end 2020-11-16–2020-11-20 | 248; origin 2020-11-16–2021-11-09; end 2020-11-23–2021-11-16 |
| 5 | fold 2 outer | 1661; origin 2016-12-08–2023-07-18; end 2016-12-15–2023-07-25 | 5; origin 2023-07-19–2023-07-25; end 2023-07-26–2023-08-01 | 423; origin 2023-07-26–2025-03-31; end 2023-08-02–2025-04-07 |
| 5 | fold 2 inner 1 | 991; origin 2016-12-08–2020-11-13; end 2016-12-15–2020-11-20 | 5; origin 2020-11-16–2020-11-20; end 2020-11-23–2020-11-30 | 332; origin 2020-11-23–2022-03-18; end 2020-12-01–2022-03-25 |
| 5 | fold 2 inner 2 | 1323; origin 2016-12-08–2022-03-11; end 2016-12-15–2022-03-18 | 5; origin 2022-03-14–2022-03-18; end 2022-03-21–2022-03-25 | 333; origin 2022-03-21–2023-07-18; end 2022-03-28–2023-07-25 |
| 5 | fold 3 outer | 2084; origin 2016-12-08–2025-03-24; end 2016-12-15–2025-03-31 | 5; origin 2025-03-25–2025-03-31; end 2025-04-01–2025-04-07 | 399; origin 2025-04-01–2026-10-29; end 2025-04-08–2026-11-05 |
| 5 | fold 3 inner 1 | 1245; origin 2016-12-08–2021-11-17; end 2016-12-15–2021-11-24 | 5; origin 2021-11-18–2021-11-24; end 2021-11-26–2021-12-02 | 417; origin 2021-11-26–2023-07-26; end 2021-12-03–2023-08-02 |
| 5 | fold 3 inner 2 | 1662; origin 2016-12-08–2023-07-19; end 2016-12-15–2023-07-26 | 5; origin 2023-07-20–2023-07-26; end 2023-07-27–2023-08-02 | 417; origin 2023-07-27–2025-03-24; end 2023-08-03–2025-03-31 |
| 20 | fold 1 outer | 1216; origin 2016-12-08–2021-10-07; end 2017-01-09–2021-11-04 | 20; origin 2021-10-08–2021-11-04; end 2021-11-05–2021-12-03 | 420; origin 2021-11-05–2023-07-11; end 2021-12-06–2023-08-08 |
| 20 | fold 1 inner 1 | 709; origin 2016-12-08–2019-10-03; end 2017-01-09–2019-10-31 | 20; origin 2019-10-04–2019-10-31; end 2019-11-01–2019-11-29 | 243; origin 2019-11-01–2020-10-19; end 2019-12-02–2020-11-16 |
| 20 | fold 1 inner 2 | 952; origin 2016-12-08–2020-09-21; end 2017-01-09–2020-10-19 | 20; origin 2020-09-22–2020-10-19; end 2020-10-20–2020-11-16 | 244; origin 2020-10-20–2021-10-07; end 2020-11-17–2021-11-04 |
| 20 | fold 2 outer | 1636; origin 2016-12-08–2023-06-09; end 2017-01-09–2023-07-11 | 20; origin 2023-06-12–2023-07-11; end 2023-07-12–2023-08-08 | 421; origin 2023-07-12–2025-03-13; end 2023-08-09–2025-04-10 |
| 20 | fold 2 inner 1 | 961; origin 2016-12-08–2020-10-02; end 2017-01-09–2020-10-30 | 20; origin 2020-10-05–2020-10-30; end 2020-11-02–2020-11-30 | 327; origin 2020-11-02–2022-02-17; end 2020-12-01–2022-03-18 |
| 20 | fold 2 inner 2 | 1288; origin 2016-12-08–2022-01-20; end 2017-01-09–2022-02-17 | 20; origin 2022-01-21–2022-02-17; end 2022-02-18–2022-03-18 | 328; origin 2022-02-18–2023-06-09; end 2022-03-21–2023-07-11 |
| 20 | fold 3 outer | 2057; origin 2016-12-08–2025-02-12; end 2017-01-09–2025-03-13 | 20; origin 2025-02-13–2025-03-13; end 2025-03-14–2025-04-10 | 396; origin 2025-03-14–2026-10-08; end 2025-04-11–2026-11-05 |
| 20 | fold 3 inner 1 | 1214; origin 2016-12-08–2021-10-05; end 2017-01-09–2021-11-02 | 20; origin 2021-10-06–2021-11-02; end 2021-11-03–2021-12-01 | 411; origin 2021-11-03–2023-06-23; end 2021-12-02–2023-07-24 |
| 20 | fold 3 inner 2 | 1625; origin 2016-12-08–2023-05-24; end 2017-01-09–2023-06-23 | 20; origin 2023-05-25–2023-06-23; end 2023-06-26–2023-07-24 | 412; origin 2023-06-26–2025-02-12; end 2023-07-25–2025-03-13 |

Outer validation totals are h1=1,246 (423/424/399), h5=1,244 (422/423/399), h20=1,237 (420/421/396). The minimum support check is n≥max(100,10h) for train and validation; all passed. Smallest inner support at h20 was 709 train and 243 validation. Full row-level fold contract comparison had zero mismatches.

## 6. Models, configurations and fit counts

- **Candidate:** Ridge with target transform `log(max(y,1e−12))`; alpha grid `[0.01,0.1,1,10,100]`; choose pooled row QLIKE across the two inner folds in each outer fold/horizon, exact ties to smaller alpha; then one outer refit. Pipeline is median imputer → StandardScaler → Ridge; feature completeness was required, and all four features were finite, so the imputer had no missing values to replace. The pipeline fit imputer/scaler only on each training fold. Fold-specific fitted imputer stats, scaler means/scales, Ridge coefficients/intercepts, alpha, and inner scores are in `fold_metrics.csv`.
- **Baseline:** fixed EWMA(0.94), daily state begins with the first available prior squared return, recurs `s_i=.94*s_(i−1)+.06*r_i²`, then forecast `h*s` at each origin. Each history includes all observed return squares from the first available return through t−1; none from t or later. Other helper outputs are ignored.
- **Numerics:** float64; variance floor `1e−12`; Ridge fit target is log-floored variance; predicted log variance clipped to `[ln(1e−12),10]` and exponentiated. QLIKE row component is `ln(max(f,1e−12))+y/max(f,1e−12)`, with finite y≥0 and finite f>0. The target-only `−ln(y)−1` is omitted; it is undefined at zero and common for same-target paired comparisons.
- **Fit count:** 3 horizons × 3 outer folds × (5 alpha × 2 inner folds + 1 outer fit) = 99 Ridge fits. No EWMA fitting. No feature or model search.

## 7. Results and frozen research gate

Paired key is `(symbol,horizon,outer_fold,origin_trade_date,target_end_trade_date)`. The CSV contains one row per key with shared actual target, both forecasts, both QLIKE scores and their Ridge-minus-EWMA difference. Ridge-minus-EWMA <0 would favor Ridge.

| h | outer fold | n train / validation | alpha | Ridge QLIKE | EWMA QLIKE | Ridge−EWMA |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 1245 / 423 | 100 | -6.695150737066 | -9.510957534873 | +2.815806797807 |
| 1 | 2 | 1668 / 424 | 0.01 | -8.265613583023 | -10.012697409785 | +1.747083826762 |
| 1 | 3 | 2092 / 399 | 0.1 | -8.539791109317 | -10.181051006548 | +1.641259897231 |
| 5 | 1 | 1239 / 422 | 100 | -7.586099802131 | -7.897144749779 | +0.311044947648 |
| 5 | 2 | 1661 / 423 | 0.01 | -8.423867938328 | -8.426685728678 | +0.002817790349 |
| 5 | 3 | 2084 / 399 | 0.01 | -8.520520582420 | -8.527107345892 | +0.006586763472 |
| 20 | 1 | 1216 / 420 | 100 | -6.210554705507 | -6.492126839317 | +0.281572133810 |
| 20 | 2 | 1636 / 421 | 0.01 | -7.082244672432 | -7.057630709524 | -0.024613962907 |
| 20 | 3 | 2057 / 396 | 0.01 | -7.113343796873 | -7.077702147149 | -0.035641649723 |

| h | paired origins | pooled Ridge QLIKE | pooled EWMA QLIKE | mean paired difference | 98.3333% one-sided upper bound | frozen improvement gate |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 1,246 | -7.820261295022 | -9.896274551054 | +2.076013256031 | +2.505058181742 | FAIL |
| 5 | 1,244 | -8.170673606750 | -8.279259629139 | +0.108586022388 | +0.175194509041 | FAIL |
| 20 | 1,237 | -6.796234540799 | -6.872050001208 | +0.075815460409 | +0.150415066794 | FAIL |

The frozen continuation criterion requires **each** horizon’s mean paired difference <0 and one-sided Bonferroni upper bootstrap bound <0. It failed at all three horizons. Thus the terminal research decision is `BOUNDED_OFFLINE_NEGATIVE_RESULT`: the frozen Ridge improvement was not supported on this development sample. The positive means and bounds do not demonstrate EWMA’s statistically robust superiority; no alternate two-sided claim was preregistered. QLIKE component levels can be negative because the target-only constant is omitted; only matched within-horizon differences drive the gate.

## 8. Independent Gate F numerical certification

The skeptical reviewer used a separate `gate_f_replay.py` implementation reading only the saved CSV and metadata; it imported no project scorer, producer, database or model code, and did not refit. It checked all row keys, independently evaluated the formula for both models, recomputed all paired deltas, fold and pooled means, and the recorded circular block bootstrap.

- 3,727 rows; 3,727 unique keys; zero duplicates; 1,246 / 1,244 / 1,237 by h.
- 7,454 row scores: exact float64 equality 7,454/7,454 under independent NumPy float64 `np.log`; zero nonexact scores; maximum absolute and relative row-score errors both 0. Phase32 froze no numerical tolerance for row-score comparison; the reviewer separately labels its `1e−12` absolute + relative check as auditor-selected, not a protocol threshold.
- Fold and pooled summaries matched; largest absolute summary rounding difference was `1.7763568394002505e−15`, largest relative difference `1.5390813908046595e−15`.
- Bootstrap replay used the recorded Phase33 one-stream execution order and `method='linear'`; upper bounds matched exactly: h1 `2.505058181742007`, h5 `0.17519450904068326`, h20 `0.15041506679369546`. Exact replicate ordering is not protocol-level frozen because Phase32 omitted RNG stream allocation/order and quantile interpolation; reviewer certifies replay of the recorded realization only.
- Verdict: `GATE_F_PASS`; no mismatching row or key. See `gate_f_row_precision.json`, `gate_f_independent_review.json`, and executable `gate_f_replay.py`.

## 9. Source timing, sample and selection limits

The exact `DX-Y.NYB` source is a warehouse alias tagged `yfinance`; provider symbol, exchange and interval were `not_supplied`. The timestamp string field matched date labels but did not authenticate bar completion or historical availability; ingestion time is not a PIT clock. DXY history was already inspected in earlier phases and is development history, not an untouched holdout. Outer chronological folds provide time ordering within this sample but do not establish a prospective forecast log, source point-in-time identity, causal effect, independent validation, or trading economics. Targets overlap across adjacent origins; purging and a within-fold block bootstrap reduce leakage/uncertainty issues but do not make all observations independent.

## 10. Verification, artifacts and preservation

- Full repository tests: **572 passed, 18 skipped, 41 warnings in 54.12 s**, exit code 0. After the successful pytest exit, a Py4J destructor emitted a non-fatal logging `ValueError` to the closed output stream. The tested repository source was not modified by this phase.
- CLI help smoke: `python -m quant.eda.cli --help` and `python -m quant.models.cli --help` both exit 0. Phase33 Python scripts compile; Phase33 JSON artifacts parse; `git diff --check` passes.
- Phase21 ledger byte hash was checked without opening SQLite: `reports/figures/2026-11-08_18-42-00_xauusd_phase21_forward/forecast_ledger.sqlite`, 98,304 bytes, SHA-256 `657f679a5f9380b6643669a954674d9cc6937deb0a1e22585953b124cd509d72`, equal to saved anchor. This confirms bytes only, not logical SQLite integrity. No Phase24 SQLite file exists in the repository. No ledger was opened or written.
- No PostgreSQL writes, provider fetches, scheduler/Airflow calls, source-file edits, Phase32 artifact edits, SQLite opens/writes, or protected holdout access occurred. One Phase21 file was read only to hash bytes against its anchor; no SQLite contents were read. Paired forecasts include development outer-validation `actual_rv` values as authorized; these are not a separate protected holdout.
- Output folder: `reports/figures/2026-11-09_09-09-53_phase33_dxy_frozen_offline_execution/`. Key artifacts: `gate_a_protocol_review.json`, `protocol_lock.json`, Gate B/C reviews, `paired_forecasts.csv`, `fold_metrics.csv`, `model_results.json`, `gate_d_execution.json`, `gate_e_statistics.json`, independent Gate F source/replay, attempt logs, environment and final manifests. Full report is also included in the manifest.

## 11. Final research decision and smallest next step

**Decision:** `BOUNDED_OFFLINE_NEGATIVE_RESULT`. The saved Phase32 frozen comparison executed once; independent Gate F confirmed all 7,454 row QLIKE values and the recorded bootstrap bounds; Ridge failed the fixed improvement gate at h=1/5/20. Do not repeat this model family or alter the gate using this sample. The result remains exploratory, real-data, date-label research; instrument/PIT timing and prospective validity remain unverified.

**Smallest next step:** stop this candidate family. If further predictive research is desired, establish authenticated provider/session/availability history and a future untouched sample with an audited pre-outcome forecast-commit path, then propose a separate pre-registered protocol. Do not use this result to revise Phase28.2, Phase29, or any earlier conclusion.
