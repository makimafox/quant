# Phase 32 — DXY Offline Protocol Readiness

**Date:** 2026-11-09  
**Decision:** `DXY_OFFLINE_PROTOCOL_READY_FOR_SEPARATE_AUTHORIZED_EXPLORATORY_EXECUTION`  
**Scope:** Protocol readiness only. This is not a model result, an execution authorization, PIT certification, or prospective validation.

## Executive summary

A read-only PostgreSQL snapshot contains 2,514 rows for the observed alias `DX-Y.NYB`, from 2016-11-07 through 2026-11-05. Within the saved snapshot, keys and closes pass structural checks, and the four-feature strict-prior close panel, cumulative future-variance targets, exact purged folds, single Ridge/EWMA comparison, and 99-fit budget form an internally consistent exploratory protocol. A separate reviewer independently checked the byte manifest and protocol arithmetic and returned conditional PASS.

No Phase32 feature values, target values, forecasts, QLIKE outcomes, model fits, or protected holdout labels were produced/accessed. The protocol bundle remains `FROZEN_PROTOCOL_BUNDLE_NO_EXECUTION_AUTHORIZED`. DXY provider instrument, exchange, interval, session semantics, actual close time/availability, and PIT status are not authenticated; the DXY history had already been inspected in Phases 23 and 31, so it is not an untouched holdout. The result can support only a separately authorized date-label exploratory attempt if the live source fingerprint gate passes.

## 1. Data-source evidence

Canonical Gate A evidence is in `reports/figures/2026-11-09_15-36-00_phase32_dxy_offline_readiness/source_contract.json`, `source_fingerprint.json`, `source_quality_audit.json`, `preflight_queries.sql`, and `sql_query_log.json`.

- Database/table/filter: `quant_warehouse.public.market_prices`, exact `symbol='DX-Y.NYB'`.
- Read: PostgreSQL repeatable-read, read-only; snapshot `777:777:`; canonical full schema/metadata/price transaction began `2026-11-09T08:21:55.901845+00:00`, ended `08:21:55.936246+00:00` UTC; stable before/after. Metadata-only key/date revalidation at `08:23:20.950678+00:00` UTC reused the snapshot and verified the key digest.
- Rows/date labels: 2,514; 2016-11-07–2026-11-05. Key `(symbol, trade_date)` is the recorded primary key; no duplicate keys; strict ascending date order.
- Exact ordered schema (18 columns): `trade_date DATE`, `symbol varchar`, `open/high/low/close/adj_close double precision`, `volume bigint`, `price_status varchar`, `ohlc_valid boolean`, `volume_status/source/source_timestamp_th/ingested_at/provider_timestamp_raw/provider_symbol/source_exchange/source_interval varchar`. Every column is `NOT NULL` in the observed schema; all 18 observed null counts are zero.
- Labels: `source=yfinance`, `symbol=DX-Y.NYB`, `price_status=observed`, `ohlc_valid=true`, `volume_status=not_applicable`; `provider_symbol`, `source_exchange`, `source_interval`, `provider_timestamp_raw` are `not_supplied` for all 2,514 rows.
- Numeric checks: no nonfinite/nonpositive OHLC or adjusted-close values; no incoherent OHLC rows; no negative volumes. Stored `adj_close` equals `close` for 2,514/2,514 rows (max and mean absolute difference 0), which does not authenticate adjustment policy. Close range is 88.58999633789062–114.11000061035156. Adjacent stored-close simple returns range −0.0211669281111606 to +0.016524508239780338; these are source-quality descriptors, not model outcomes.
- `source_timestamp_th`: 2,514/2,514 parseable ISO-8601 strings, all `+0700`, all distinct, and date prefix matches `trade_date`; they do not authenticate bar close, completion, or availability. `ingested_at` is the same single value `2026-11-07T23:12:04.431432+00:00` in all rows and is not historical availability evidence. Date gaps are 1 day: 1,966; 2 days: 26; 3 days: 452; 4 days: 69. They are date-label gaps, not a missing-session diagnosis.
- Fingerprints, using the documented ordered key/close serialization: schema SHA-256 `98dc9a2245965bd0b2a8de0f746f959e0e156912a249a99cdaaf37ab35ffdff2`; ordered date-key SHA-256 `23a35c2312b96c1e94e9e26b1cd548fb12cb53df7401c0140ba5cd971c93a152`; ordered close SHA-256 `32cda574bf34af05026e2318e423acf863452672c39281c74d9013d13a20f482`. Close bytes are UTF-8 `ISO_DATE<TAB>{Python float .17g}<LF>`; key bytes are UTF-8 `ISO_DATE<LF>`; rows must already be strictly ordered and are not sorted after query.

The complete gate history is retained in `source_fingerprint.json`: initial inspection at 08:14 omitted some metadata and is explicitly not relied on; corrected inspection at 08:17 had no saved explicit fold dates; canonical complete Gate A at 08:21 and metadata-only key revalidation at 08:23 provide the reported contract. No raw price rows were persisted.

## 2. Target and feature contracts

Target source is `src/quant/eda/target_research.py:18-21,42-93`. Let stored close be `C[t]` in ascending observed date-label row order and `r[t]=ln(C[t]/C[t-1])`. For h∈{1,5,20}, target `RV[t,h]=Σ(j=1..h) r[t+j]²`, ends at row/date `t+h`, is cumulative and unannualized, and is dimensionless squared log-return variance. It is not filled; origins whose target end exceeds the last available row are ineligible. Zero is supported; negative or nonfinite target is a hard execution error. Phase32 constructed no targets.

The four fixed feature IDs and existing definitions are in `feature_panel_contract.json` and `feature_lineage.json`; producer evidence is `src/quant/eda/phase15_1_real_baseline.py:328-356,377-388`:

| Feature ID | Definition at origin t | Causal cutoff |
|---|---|---|
| `squared_return_lag1` | `r[t−1]²` | through row t−1 |
| `realized_variance_5_lag1` | mean of the last 5 prior squared returns | through row t−1 |
| `realized_variance_20_lag1` | mean of the last 20 prior squared returns | through row t−1 |
| `volatility_of_variance_20_lag1` | population std (`ddof=0`) of the last 20 prior squared returns | through row t−1 |

All four are previously inspected/reused own-close feature identities, not new feature discoveries. Strict-prior full-panel warmup needs 22 closes and first becomes complete at source row 21. The arithmetic full panel is 2,493 origins before horizon truncation. The matrix `feature_readiness_matrix.csv` lists 12 feature-by-horizon readiness rows, not 12 unique features. No feature values were constructed in Phase32.

## 3. Frozen split table

Exact saved boundaries and origin ranges are also recorded in `fold_contract.json`. Here each date is an observed `trade_date` label, not a verified session/availability clock. The protocol has no calendar embargo; it purges exactly h native row origins before every validation segment. Formula: `N_h=N−21−h`; boundaries `[floor(.50N_h), floor(.67N_h), floor(.84N_h), N_h]`; each outer train ends h origins before the boundary. Inner folds divide the outer post-purge training pool at 60% and 80%, with the same h-row purge.

| h | eligible origins | outer validation counts | outer validation total |
|---:|---:|---:|---:|
| 1 | 2,492 | 423 / 424 / 399 | 1,246 |
| 5 | 2,488 | 422 / 423 / 399 | 1,244 |
| 20 | 2,473 | 420 / 421 / 396 | 1,237 |

All outer and inner train/purge/validation counts and inclusive date ranges follow. The train/purge/validation date bounds are forecast-origin labels; target endpoints are deterministically `origin row + h` and are separately listed in `fold_contract.json`.

| h | split | train n and origin dates | purge n and origin dates | validation n and origin dates |
|---:|---|---|---|---|
| 1 | fold 1 outer | 1245: 2016-12-08–2021-11-17 | 1: 2021-11-18–2021-11-18 | 423: 2021-11-19–2023-07-28 |
| 1 | fold 1 inner 1 | 746: 2016-12-08–2019-11-25 | 1: 2019-11-26–2019-11-26 | 249: 2019-11-27–2020-11-20 |
| 1 | fold 1 inner 2 | 995: 2016-12-08–2020-11-19 | 1: 2020-11-20–2020-11-20 | 249: 2020-11-23–2021-11-17 |
| 1 | fold 2 outer | 1668: 2016-12-08–2023-07-27 | 1: 2023-07-28–2023-07-28 | 424: 2023-07-31–2025-04-04 |
| 1 | fold 2 inner 1 | 999: 2016-12-08–2020-11-25 | 1: 2020-11-27–2020-11-27 | 334: 2020-11-30–2022-03-28 |
| 1 | fold 2 inner 2 | 1333: 2016-12-08–2022-03-25 | 1: 2022-03-28–2022-03-28 | 334: 2022-03-29–2023-07-27 |
| 1 | fold 3 outer | 2092: 2016-12-08–2025-04-03 | 1: 2025-04-04–2025-04-04 | 399: 2025-04-07–2026-11-04 |
| 1 | fold 3 inner 1 | 1254: 2016-12-08–2021-12-01 | 1: 2021-12-02–2021-12-02 | 418: 2021-12-03–2023-08-03 |
| 1 | fold 3 inner 2 | 1672: 2016-12-08–2023-08-02 | 1: 2023-08-03–2023-08-03 | 419: 2023-08-04–2025-04-03 |
| 5 | fold 1 outer | 1239: 2016-12-08–2021-11-09 | 5: 2021-11-10–2021-11-16 | 422: 2021-11-17–2023-07-25 |
| 5 | fold 1 inner 1 | 738: 2016-12-08–2019-11-13 | 5: 2019-11-14–2019-11-20 | 248: 2019-11-21–2020-11-13 |
| 5 | fold 1 inner 2 | 986: 2016-12-08–2020-11-06 | 5: 2020-11-09–2020-11-13 | 248: 2020-11-16–2021-11-09 |
| 5 | fold 2 outer | 1661: 2016-12-08–2023-07-18 | 5: 2023-07-19–2023-07-25 | 423: 2023-07-26–2025-03-31 |
| 5 | fold 2 inner 1 | 991: 2016-12-08–2020-11-13 | 5: 2020-11-16–2020-11-20 | 332: 2020-11-23–2022-03-18 |
| 5 | fold 2 inner 2 | 1323: 2016-12-08–2022-03-11 | 5: 2022-03-14–2022-03-18 | 333: 2022-03-21–2023-07-18 |
| 5 | fold 3 outer | 2084: 2016-12-08–2025-03-24 | 5: 2025-03-25–2025-03-31 | 399: 2025-04-01–2026-10-29 |
| 5 | fold 3 inner 1 | 1245: 2016-12-08–2021-11-17 | 5: 2021-11-18–2021-11-24 | 417: 2021-11-26–2023-07-26 |
| 5 | fold 3 inner 2 | 1662: 2016-12-08–2023-07-19 | 5: 2023-07-20–2023-07-26 | 417: 2023-07-27–2025-03-24 |
| 20 | fold 1 outer | 1216: 2016-12-08–2021-10-07 | 20: 2021-10-08–2021-11-04 | 420: 2021-11-05–2023-07-11 |
| 20 | fold 1 inner 1 | 709: 2016-12-08–2019-10-03 | 20: 2019-10-04–2019-10-31 | 243: 2019-11-01–2020-10-19 |
| 20 | fold 1 inner 2 | 952: 2016-12-08–2020-09-21 | 20: 2020-09-22–2020-10-19 | 244: 2020-10-20–2021-10-07 |
| 20 | fold 2 outer | 1636: 2016-12-08–2023-06-09 | 20: 2023-06-12–2023-07-11 | 421: 2023-07-12–2025-03-13 |
| 20 | fold 2 inner 1 | 961: 2016-12-08–2020-10-02 | 20: 2020-10-05–2020-10-30 | 327: 2020-11-02–2022-02-17 |
| 20 | fold 2 inner 2 | 1288: 2016-12-08–2022-01-20 | 20: 2022-01-21–2022-02-17 | 328: 2022-02-18–2023-06-09 |
| 20 | fold 3 outer | 2057: 2016-12-08–2025-02-12 | 20: 2025-02-13–2025-03-13 | 396: 2025-03-14–2026-10-08 |
| 20 | fold 3 inner 1 | 1214: 2016-12-08–2021-10-05 | 20: 2021-10-06–2021-11-02 | 411: 2021-11-03–2023-06-23 |
| 20 | fold 3 inner 2 | 1625: 2016-12-08–2023-05-24 | 20: 2023-05-25–2023-06-23 | 412: 2023-06-26–2025-02-12 |


Static checks confirm contiguous index geometry, h-row purges, and validation support above the mechanical floor (`n>=max(100,10h)`). This is not a power, effective-sample-size, or independence guarantee. Independent reviewer checked fold/count/date mapping and found no internal contradiction. The later execution gate must still verify source fingerprints before any feature/target derivation.

## 4. Model comparison and numerical contract

Frozen details: `model_comparison_contract.json`; source implementation references: `src/quant/models/offline_volatility_training.py:20-31`, `src/quant/models/volatility_baseline.py`, and `src/quant/eda/offline_volatility_training.py` (the path is recorded in the contract; the repository copy’s exact producer source SHA is in the model contract/source manifest).

- Candidate: one Ridge family, feature panel above, target transform `log(max(y,1e-12))`, alpha grid `[0.01,0.1,1,10,100]`. Choose alpha by pooled row QLIKE over the two predeclared inner folds of each outer fold/horizon; exact ties select smaller alpha. Fold-local pipeline is median imputer, `StandardScaler`, Ridge, fit only on training rows. Preflight requires finite complete features, so imputation must not be invoked on missing data. Ridge log forecast is clipped to `[ln(1e-12),10]` then exponentiated.
- Comparator: one fixed EWMA variance forecast at decay 0.94; state initializes from first supplied prior squared return and updates `state_i=.94*state_(i−1)+.06*r_i²`; h-step forecast is `h*state`. Input history ends at t−1. It is fixed, not DXY-validated as optimal.
- Row score is the forecast-dependent component `L(y,f)=ln(max(f,1e−12))+y/max(f,1e−12)`, with float64 inputs/arithmetic and NumPy log; f must be finite and positive pre-floor; y must be finite and nonnegative; zero y is permitted. The omitted `−ln(y)−1` is target-only and undefined for y=0, so the protocol reports the forecast-dependent component, not full QLIKE at zero. Flooring is 1e−12; no NaN/inf repair or row imputation. Phase32 evaluated zero rows.
- Pairing key: `(symbol,horizon,outer_fold,origin_trade_date,target_end_trade_date)`. Require exactly one row per model and key; no missing, duplicate, extra, or reordered positional pairing. Delta is `QLIKE_Ridge−QLIKE_EWMA`; negative favors Ridge. Within each horizon, fold means are pooled with validation-row weights; no cross-horizon pooling.
- Uncertainty: paired-delta circular moving-block bootstrap independently within each outer fold; block length `min(n_fold,max(h,ceil(n_fold^(1/3)))`; resample `ceil(n/block)` blocks, circular wrap, trim to n; combine fold means weighted by validation n. 10,000 replicates per horizon, NumPy `default_rng`, seed 2701. One-sided Bonferroni upper percentile is `0.9833333333333333` across 3 co-primary horizons. Continue only if for every h the pooled mean delta `<0` and upper bound `<0`; otherwise stop without substitution/retry.
- Budget: 3 horizons × 3 outer folds × (5 alphas × 2 inner fits + 1 outer refit) = 99 Ridge fit calls; 3,727 maximum paired origins; 7,454 maximum row scores; 30,000 bootstrap replicate vectors. No additional model family, baseline variant, feature search, or repeat run.

## 5. Source and implementation provenance

Recorded Python is 3.13.9, NumPy 2.3.5, pandas 2.3.3, macOS 26.6.2 arm64 (`environment.json`). The protocol manifest records byte hashes for 22 source/artifact components, including the existing target builder, existing feature builder, training helper, baseline helper, guard module, tests, exact SQL and all frozen contracts. Its ordered bundle digest is `06dc10aebe616b05de107130da9c3ded46e11d79f76598d958cc1adf1c4f38d2`. The manifest documents HEAD `9e5454c07abad349c7e9669c8c08474fc9e5a970`; it does not establish that this HEAD was clean at historical experiment time. The starting tree was already dirty (448 status entries by reconstructed entry listing; status before report is 449); no original working-tree snapshot had been captured, so exact entry-state reconstruction is unavailable. No tracked source file was changed for Phase32; all new Phase32 artifacts are in the run bundle, and one test file is in the pre-existing untracked `tests/eda/` tree.

`fingerprint_verify.py` is a future gate only. It opens PostgreSQL read-only/repeatable-read, checks exact schema/PK/labels, nonempty strict ordered unique keys, exact source alias and positive finite closes, then recomputes keys/closes under the canonical serialization; mismatch aborts. In Phase32, the source fingerprints were computed from the canonical Gate A transaction; reviewer verified code statically and did not re-query the database.

## 6. Independent review

`independent_gate_a_review.json` records the separate read-only review against bundle digest `06dc10a…f38d2`. The reviewer recomputed all 22 manifest component byte sizes/hashes and bundle digest; checked source/feature/target arithmetic, fold boundaries/purges/date mapping, model/uncertainty/budget, fail-closed fingerprint design, and preservation scope; found no material internal arithmetic contradiction. Verdict: `PASS_CONDITIONAL` for a separately authorized exploratory execution, conditional on a live Gate A source fingerprint pass. It does not authenticate the source alias/clock or certify a model result. Reviewer did not access PostgreSQL, derive outcomes, or modify artifacts.

## 7. Test/guard evidence

The Phase32 pure contract test file has 11 passing tests; focused existing research regressions reported 23 passing; full repository suite reported 572 passed, 18 skipped, 41 warnings. These are software/synthetic checks only and say nothing about predictive performance. `py_compile` and JSON parse validation were run for protocol scripts/artifacts; `git diff --check` passed before the last report/checkpoint write. No empirical feature/model search, fit, target construction, QLIKE scoring, provider fetch, database write, or protected-label access occurred in Phase32.

## 8. Historical preservation and worktree limits

`historical_preservation_audit.json` verified existing manifest entries by SHA-256 and byte size only: Phase28.2 26/26, Phase29.2 15/15, Phase30 19/19, Phase31 10/10; saved Phase31 report and pre-Phase32 `EDA_MISSION.md` hashes match the recorded precheck. Hash agreement proves byte identity relative to those manifests, not empirical correctness. Phase21/Phase24 ledgers were not opened/read and no ledger hash is claimed. The worktree entry snapshot was not exactly preserved: a 448-line initial summary was reconstructed by subtracting the Phase32 folder from current status, not independently captured in full. Starting `HEAD` is recorded as `9e5454c07abad349c7e9669c8c08474fc9e5a970`; no source changes were made as part of this protocol work.

## 9. Missing evidence ranked by severity

1. **High for any PIT/market-clock/confirmatory claim:** authenticated provider instrument mapping, exchange/product, interval, native session calendar, actual close/completion time, availability/revision/access history. Existing source fields are `not_supplied`; `source_timestamp_th` is not authenticated.
2. **High for prospective evaluation:** a future, untouched evaluation period plus an audited pre-outcome forecast timestamp/commit path. DXY observations had been inspected in earlier phases, so these rows are development history.
3. **Execution gate still outstanding:** no Phase33 live fingerprint run has been performed after this protocol bundle. Matching current source schema/key/close hashes is required before deriving any targets/features; if changed, stop and re-scope rather than adapt frozen dates.
4. **Historical runtime provenance:** saved environment records Python, NumPy and pandas; it does not fully pin every dependency, OS image, repository dirty diff, or make the downloaded data source’s history authentic.
5. **Statistical limitations:** purged chronological folds and block bootstrap do not make overlapping forward-variance targets independent; sample floor is only mechanical feasibility, not power.

## 10. Recommended minimum next step

Keep this Phase32 bundle frozen. Only after a separate explicit execution authorization, run exactly one Phase33 attempt: execute `fingerprint_verify.py` in read-only repeatable-read mode; stop immediately unless every schema/label/key/close fingerprint matches; then follow the frozen target/feature/split/model/metric/budget contracts unchanged. Do not claim PIT or prospective validity; if the source fingerprint differs, preserve this bundle and create a separately reviewed replacement protocol before any modeling.

## 11. Evidence-backed decision

The data is sufficient for one bounded, exploratory, offline DXY variance comparison under the stated date-row assumptions. Independent review supports protocol arithmetic and reproducibility of the protocol bundle, not provider authenticity or predictive validity. Protocol readiness is conditional and does not permit execution by itself. No new feature family was discovered or selected.

## 12. Questions answered

- **Can this exploratory protocol run without authenticated PIT clocks?** Yes, as date-label research under explicit assumptions, with no PIT or market-clock claim; this bundle does not itself authorize running it.
- **What blocks prospective or independent validation claims?** The source/product/session/availability clock is unauthenticated, and the DXY sample has already been inspected; no untouched future evaluation or audited pre-outcome commitment is present.
- **What exact conditions apply to a later attempt?** Separate execution authorization, live exact source fingerprint pass before derivation, one run only, and strict adherence to the frozen feature, target, fold, Ridge/EWMA, QLIKE, bootstrap, and stop gate.
- **What is the decision?** `DXY_OFFLINE_PROTOCOL_READY_FOR_SEPARATE_AUTHORIZED_EXPLORATORY_EXECUTION`; no Phase33 execution is authorized by this report.
