# Feature Selection Evidence & A/B Analysis

วันที่อ้างอิง: 2026-11-23. แหล่งหลักคือ source/config และ saved artifacts ใน repository. ห้ามแก้ไฟล์ผล experiment ต้นฉบับ. กราฟที่สร้างใหม่เป็น derived outputs พร้อม hash ใน `reports/figures/gold_feature_selection_story_20261123/manifest.json`.

## Internal evidence table

| Stage | Original approach | Observed problem | Evidence | Correction | Outcome |
|---|---|---|---|---|---|
| Candidate space | frozen base registry 117; งานใหม่เพิ่ม macro candidates | base117 ไม่เท่ากับ candidates ที่ selector เห็นใน A/B; มี 16 base features ไม่ผ่าน training missingness eligibility | registry JSON; catalogs h1/h5/h20; settings candidate counts 123/127/126 | แยกอธิบาย base registry กับ eligible+macro candidates | ยืนยันจาก catalogs/settings; ไม่มีการแก้ผลเดิม |
| Correlation | คำนวณ feature-to-feature Pearson correlation และตรวจคู่ | correlation ไม่ใช่ target predictive score; คู่ correlated อาจเหลือใน selected set | correlation matrices; counts ≥|r|.90: candidates 12 ต่อ h; selected 2/1/0 | ใช้ correlation เป็น redundancy diagnostic แยกจาก permutation importance | อธิบายขอบเขตได้; ไม่มีหลักฐานว่า correlation selection “ล้มเหลว” |
| Legacy selector | Ridge(alpha=100), training ranking block เดียว, rowwise permutation history | อันดับขึ้นกับ ranking block เดียว; A/B แสดงว่า selected IDs เปลี่ยนมากเมื่อใช้ selector อีกแบบ | code; legacy selected JSON; overlap A/B 16/30,15/30,14/30 | ทดลอง stable-block ด้วย chronological folds + block permutation | สำเร็จ 51/51 fits ทั้ง A/B; RMSE ไม่ได้ดีขึ้นอย่างสม่ำเสมอ |
| Horizon | เดิมมีรายงาน 12 features ร่วมสาม h ใน 117-only run | นำ 12 ไปแทน run ใหม่ผิดได้: macro-augmented stable-block มี intersection 5 | old `gold_permutation_top30_v4`; current selected JSON/overlap CSV | ระบุเวอร์ชัน/universe/selector ทุกครั้ง | ยืนยันความต่าง: 12 ใน old run, 5 stable-block, 8 legacy ใน A/B ปัจจุบัน |
| Model comparison | benchmark รุ่นก่อนบางโมเดลใช้ input sets ต่างกัน; current A/B standardizes within selector | ความต่างของ architecture อาจปนกับ input ในงานเปรียบเทียบเดิม; full117 vs top30 ยังไม่ได้ควบคุมโดยตรงใน AB | settings, selected JSON, report metrics, `ab_matrix.json` | ใช้ 30 set เดียวกันต่อ h สำหรับ feature-aware models ภายใน run; roster/split/window คงที่ | A/B fairness ภายใน suite รองรับ; ผล feature count 117-vs30 ยัง unresolved |
| Hyperparameters | นำค่าค้นหาที่ได้จาก full-117 มาใช้ | ไม่ retune หลังเปลี่ยน selector อาจไม่ใช่ best setting ของแต่ละ input set | run settings/report configuration | **Proposed Improvement:** retune แยกใน chronological validation ภายใต้ protocol เดียวกัน | ยังไม่ทำ; ห้ามอ้างว่าแก้แล้ว |
| A/B result | A stable-block vs B legacy, 30 ต่อ h | ไม่มีผู้ชนะทุก horizon/model; ทิศทาง RMSE แตกต่างตาม h/model | `selector_ab_model_horizon_results.csv`, source metrics | รายงานผลทุกคู่และผลเสีย; ไม่คัดเฉพาะตัวอย่างดี | A wins 24, B wins 21, ties 6; ไม่ได้พิสูจน์ว่า selection เพิ่มผลเหนือ full 117 |
| Suite variants | one-factor alternatives ของ warmup, source-start, market as-of, online updates | บาง run ไม่ครบ; interventions เหล่านี้ไม่ใช่ selector test | `ab_matrix.json`, metrics per run | รายงานแยกและไม่ atrib ผลไปให้ feature selection | warmup 49/51 (HMM fail h5/h20); online policies ต่ำกว่า baseline ใน majority paired models |

## A/B suite reconstruction

**Hypothesis / intervention.** Matrix ระบุ one-factor-at-a-time. การเปรียบเทียบที่เกี่ยวกับ feature selection คือ A=`baseline` (stable-block selector) กับ B=`selection-alternative` (legacy selector). A/B มี model roster/config อื่นตรงกันตาม suite, ใช้ snapshot/target/split ร่วมกัน; ตัวแปรที่เปลี่ยนคือ `selection_method`.

**`skip-delta-capped-v1`.** `skip_delta` สอดคล้องกับ `skip_optional_delta_models=true`: tournament ตัด optional Delta-family ออก. `capped` คือ `max_correction_rmse_multiple=1.0` ของ online correction cap; baseline และ selector alternative ใช้ online policy `none`, ดังนั้น cap ไม่ทำงานในการเทียบ selector.

**Models.** 17 ต่อ horizon: `ridge`, `online_rls`, `nadaraya_watson`, `autogluon`, `hmm`, `zero_return`, `historical_mean_return`, `ols`, `elastic_net`, `kernel_ridge`, `rbf_svr`, `autogluon_gbm`, `autogluon_catboost`, `autogluon_xgboost`, `autogluon_random_forest`, `autogluon_extra_trees`, `autogluon_knn`. `zero_return` และ `historical_mean_return` เป็น baseline ไม่ใช้ feature; ที่เหลือ feature-aware.

**Inputs / split.** 8-observation windows. A และ B เลือก 30 ต่อ h; ภายในแต่ละ selector run feature-aware models ใช้ชุด 30 เดียวกัน ไม่ได้จัดอันดับแยกต่อโมเดล. A กับ B มี feature IDs ต่างกัน. Split 64% train,16% validation,20% evaluation; ขอบเขต target purged ตาม h. Evaluation rows ไม่ได้ใช้เลือก features. Hyperparameters ถูกนำมาจาก full-117 search เดิมและไม่ได้ retune หลัง selection. Source timing status ยัง exploratory/unverified. Shared holdout มีประวัติการตรวจดู จึงไม่ใช่ blind final holdout.

### Per-model paired results

`RMSE Improvement (%) = (A RMSE − B RMSE) / A RMSE × 100`. Positive means B (legacy) has lower RMSE. Metrics: evaluation `return_rmse`, cost=0; table source CSV stores `base_rmse` and under policy none it matches return RMSE. Winner means lower RMSE; ties within 1e-10.

| Model | Horizon | A Configuration | B Configuration | A RMSE | B RMSE | B Improvement % | Winner |
|---|---:|---|---|---:|---:|---:|---|
| autogluon | h=1 | A stable-block · 30 | B legacy · 30 | 0.015167 | 0.015174 | -0.04% | A |
| autogluon_catboost | h=1 | A stable-block · 30 | B legacy · 30 | 0.015167 | 0.015174 | -0.04% | A |
| autogluon_extra_trees | h=1 | A stable-block · 30 | B legacy · 30 | 0.015390 | 0.015257 | +0.86% | B |
| autogluon_gbm | h=1 | A stable-block · 30 | B legacy · 30 | 0.015160 | 0.015176 | -0.10% | A |
| autogluon_knn | h=1 | A stable-block · 30 | B legacy · 30 | 0.015281 | 0.015338 | -0.37% | A |
| autogluon_random_forest | h=1 | A stable-block · 30 | B legacy · 30 | 0.015743 | 0.015589 | +0.98% | B |
| autogluon_xgboost | h=1 | A stable-block · 30 | B legacy · 30 | 0.015172 | 0.015173 | -0.01% | A |
| elastic_net | h=1 | A stable-block · 30 | B legacy · 30 | 0.015175 | 0.015169 | +0.04% | B |
| historical_mean_return | h=1 | A stable-block · 30 | B legacy · 30 | 0.015174 | 0.015174 | +0.00% | เสมอ |
| hmm | h=1 | A stable-block · 30 | B legacy · 30 | 0.015173 | 0.015178 | -0.04% | A |
| kernel_ridge | h=1 | A stable-block · 30 | B legacy · 30 | 0.015168 | 0.015163 | +0.03% | B |
| nadaraya_watson | h=1 | A stable-block · 30 | B legacy · 30 | 0.015173 | 0.015171 | +0.01% | B |
| ols | h=1 | A stable-block · 30 | B legacy · 30 | 0.016377 | 0.016428 | -0.31% | A |
| online_rls | h=1 | A stable-block · 30 | B legacy · 30 | 0.015281 | 0.015274 | +0.05% | B |
| rbf_svr | h=1 | A stable-block · 30 | B legacy · 30 | 0.015384 | 0.015345 | +0.25% | B |
| ridge | h=1 | A stable-block · 30 | B legacy · 30 | 0.015278 | 0.015274 | +0.03% | B |
| zero_return | h=1 | A stable-block · 30 | B legacy · 30 | 0.015182 | 0.015182 | +0.00% | เสมอ |
| autogluon | h=5 | A stable-block · 30 | B legacy · 30 | 0.032312 | 0.032803 | -1.52% | A |
| autogluon_catboost | h=5 | A stable-block · 30 | B legacy · 30 | 0.032636 | 0.032803 | -0.51% | A |
| autogluon_extra_trees | h=5 | A stable-block · 30 | B legacy · 30 | 0.033249 | 0.035159 | -5.75% | A |
| autogluon_gbm | h=5 | A stable-block · 30 | B legacy · 30 | 0.032312 | 0.032508 | -0.61% | A |
| autogluon_knn | h=5 | A stable-block · 30 | B legacy · 30 | 0.034687 | 0.036044 | -3.91% | A |
| autogluon_random_forest | h=5 | A stable-block · 30 | B legacy · 30 | 0.034034 | 0.035915 | -5.53% | A |
| autogluon_xgboost | h=5 | A stable-block · 30 | B legacy · 30 | 0.032648 | 0.032934 | -0.87% | A |
| elastic_net | h=5 | A stable-block · 30 | B legacy · 30 | 0.033455 | 0.032620 | +2.50% | B |
| historical_mean_return | h=5 | A stable-block · 30 | B legacy · 30 | 0.032634 | 0.032634 | +0.00% | เสมอ |
| hmm | h=5 | A stable-block · 30 | B legacy · 30 | 0.032615 | 0.032651 | -0.11% | A |
| kernel_ridge | h=5 | A stable-block · 30 | B legacy · 30 | 0.032881 | 0.033077 | -0.60% | A |
| nadaraya_watson | h=5 | A stable-block · 30 | B legacy · 30 | 0.032622 | 0.032614 | +0.02% | B |
| ols | h=5 | A stable-block · 30 | B legacy · 30 | 0.037934 | 0.035929 | +5.29% | B |
| online_rls | h=5 | A stable-block · 30 | B legacy · 30 | 0.033848 | 0.033284 | +1.67% | B |
| rbf_svr | h=5 | A stable-block · 30 | B legacy · 30 | 0.034267 | 0.036497 | -6.51% | A |
| ridge | h=5 | A stable-block · 30 | B legacy · 30 | 0.033727 | 0.033448 | +0.83% | B |
| zero_return | h=5 | A stable-block · 30 | B legacy · 30 | 0.032756 | 0.032756 | +0.00% | เสมอ |
| autogluon | h=20 | A stable-block · 30 | B legacy · 30 | 0.064239 | 0.062627 | +2.51% | B |
| autogluon_catboost | h=20 | A stable-block · 30 | B legacy · 30 | 0.064239 | 0.062627 | +2.51% | B |
| autogluon_extra_trees | h=20 | A stable-block · 30 | B legacy · 30 | 0.066129 | 0.065375 | +1.14% | B |
| autogluon_gbm | h=20 | A stable-block · 30 | B legacy · 30 | 0.063004 | 0.062516 | +0.78% | B |
| autogluon_knn | h=20 | A stable-block · 30 | B legacy · 30 | 0.077892 | 0.083926 | -7.75% | A |
| autogluon_random_forest | h=20 | A stable-block · 30 | B legacy · 30 | 0.067105 | 0.065750 | +2.02% | B |
| autogluon_xgboost | h=20 | A stable-block · 30 | B legacy · 30 | 0.062753 | 0.062905 | -0.24% | A |
| elastic_net | h=20 | A stable-block · 30 | B legacy · 30 | 0.063851 | 0.071532 | -12.03% | A |
| historical_mean_return | h=20 | A stable-block · 30 | B legacy · 30 | 0.062824 | 0.062824 | +0.00% | เสมอ |
| hmm | h=20 | A stable-block · 30 | B legacy · 30 | 0.062634 | 0.062842 | -0.33% | A |
| kernel_ridge | h=20 | A stable-block · 30 | B legacy · 30 | 0.064944 | 0.063532 | +2.17% | B |
| nadaraya_watson | h=20 | A stable-block · 30 | B legacy · 30 | 0.062827 | 0.062821 | +0.01% | B |
| ols | h=20 | A stable-block · 30 | B legacy · 30 | 0.093531 | 0.113801 | -21.67% | A |
| online_rls | h=20 | A stable-block · 30 | B legacy · 30 | 0.063675 | 0.065140 | -2.30% | A |
| rbf_svr | h=20 | A stable-block · 30 | B legacy · 30 | 0.072368 | 0.066967 | +7.46% | B |
| ridge | h=20 | A stable-block · 30 | B legacy · 30 | 0.063097 | 0.063416 | -0.51% | A |
| zero_return | h=20 | A stable-block · 30 | B legacy · 30 | 0.064048 | 0.064048 | +0.00% | เสมอ |

### Horizon summary

| Horizon | Paired models | Median A RMSE | Median B RMSE | Median B improvement | B wins | A wins | Ties |
|---|---:|---:|---:|---:|---:|---:|---:|
| h=1 | 17 | 0.015175192497 | 0.015178270004 | -0.0203% | 8 | 7 | 2 |
| h=5 | 17 | 0.032880515205 | 0.032933575722 | -0.1614% | 5 | 10 | 2 |
| h=20 | 17 | 0.064048305575 | 0.063532160945 | +0.8059% | 8 | 7 | 2 |

**Combined:** 51 comparisons; B wins 21, A wins 24, ties 6. No significance tests, confidence intervals, bootstrap or multiple-comparison adjustment recorded. Do not call differences statistically significant. Examples: h=5 RBF_SVR B is 6.51% worse; h=20 OLS B is 21.67% worse; h=20 RBF_SVR B is 7.46% better. There is mixed model-specific behavior.

## Mandatory report variants, distinguished from feature selection

Paired each alternative against baseline on matching `(model,horizon)` rows using `return_rmse`, cost=0. Medians are listed baseline → alternative. Warmup alternative has only 49 matched rows.

| Variant (single intervention) | Matched pairs | Alternative wins | Baseline wins | Ties | Median RMSE by horizon: h1 / h5 / h20 (baseline → alternative) | Notes |
|---|---:|---:|---:|---:|---|---|
| selection-alternative | 51 | 21 | 24 | 6 | .0151752→.0151783 / .0328805→.0329336 / .0640483→.0635322 | Selector A/B; only direct selection-method experiment |
| warmup-alternative | 49 | 33 | 13 | 3 | .0151752→.0151798 / .0330646→.0328420 / .0641439→.0628188 | 49/51 fits; HMM failed h5 and h20; not selector evidence |
| source-start-alternative | 51 | 29 | 19 | 3 | .0151752→.0151824 / .0328805→.0327921 / .0640483→.0630296 | source start policy gold; separate intervention |
| market-asof-alternative | 51 | 28 | 20 | 3 | .0151752→.0151824 / .0328805→.0326300 / .0640483→.0643918 | market as-of max age 1 day; separate intervention |
| online-every-matured | 51 | 7 | 44 | 0 | .0151752→.0155835 / .0328805→.0344190 / .0640483→.0669492 | online update policy; worse in 44 paired cases |
| online-rmse-trigger | 51 | 4 | 47 | 0 | .0151752→.0160709 / .0328805→.0343176 / .0640483→.0668941 | online update policy; worse in 47 paired cases |

One-factor config differences are in `ab_matrix.json`; full scores are in each `report/test_and_backtest_metrics.csv`. `ab_results.csv` also contains tournament-level summary; it is not substituted for paired per-model results above. Online alternatives must be evaluated using `return_rmse` (adapted forecast) rather than base-only RMSE. Warmup failures are failures of that run, not evidence that selector failed.

## Feature set and ranking evidence

- Frozen base registry: 117 = Gold 75 + Silver 38 + Market 4 (`research/quant/benchmarks/gold_117_feature_registry.json`).
- Current baseline A eligible candidate catalogs: h1=123, h5=127, h20=126 (macro included; training eligibility filtering applied).
- Both A/B select exactly 30 per h; selected intersection across horizons A stable-block = 5, B legacy = 8.
- A-vs-B overlap within same h = h1 16/30, h5 15/30, h20 14/30.
- Old 117-only `gold_permutation_top30_v4` selected-set all-three overlap =12. This is a different experiment, so it does not conflict with current suite.
- Current candidate feature-feature pairs at |r|≥.90 = 12 at each h; among selected 30: h1=2, h5=1, h20=0. Example h1 pair r=−0.945 (names shown in slide story). Correlation CSV has no forward-target column.
- Stable-block rank examples (mean fold rank, importance shown as average RMSE increase): h1 `silver_silver_momentum_60d` +0.000221531; h5 `gold_momentum_20` +0.002302833; h20 `macro_real_yield_zscore_20` +0.006023850.
- Stable-block selected top30 by **mean fold rank**, not by highest aggregate permutation delta. Legacy selects by mean RMSE increase. Do not conflate ranking score and displayed importance value.

## Corrections and validation status

| Statement | Validation status |
|---|---|
| 117 base registry and family counts | Verified from registry JSON |
| Candidate counts 123/127/126 in current A/B run | Recalculated from catalogs and training settings |
| Exactly 30 selected per h per selector | Verified from selected JSON |
| Evaluation rows excluded from selector fit | Verified in pipeline/settings/split configs |
| Current three-way intersection is 5 A, 8 B | Recalculated from selected feature IDs |
| Correlation means feature-feature, not target score | Verified by matrix dimensions/labels |
| A/B performance | Recalculated from saved evaluation metrics, paired by model+horizon |
| Selector caused a general performance improvement | Not supported |
| 30 features outperform full 117 | Not tested in this controlled A/B suite |
| Stable-block is statistically superior | Not established; no uncertainty analysis |
| Hyperparameter retuning after feature change | Not done |

## Reproduction and artifacts

- Chart generation script: `scripts/plot_feature_selection_ab_story.py`
- Generated charts/CSVs/manifest: `reports/figures/gold_feature_selection_story_20261123/`
- Mandatory experiment: `reports/models/gold/ab-suite-2026-11-23-skip-delta-capped-v1/`
- Selection code: `src/quant/models/gold_permutation_feature_run.py`
- Prior 117-only result: `reports/figures/gold_permutation_top30_v4/`

## Model forecast and equity results (added at 5 bps per side)

Source: baseline stable-block run `report/test_and_backtest_metrics.csv`, evaluation rows at `cost_bps_per_side=5`. The following model leaders are descriptive summaries chosen from evaluation metrics; report explicitly says evaluation-based ranking must not be used for further model selection.

| Horizon | RMSE leader | RMSE | Net cumulative return | Annualized return | Sharpe | Maximum drawdown | Trade count | Net-return leader | RMSE | Net cumulative return | Sharpe | Maximum drawdown |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| h=1 | autogluon_gbm | 0.015160 | +8.42% | +4.08% | 0.140 | −31.15% | 509 | autogluon_gbm | 0.015160 | +8.42% | 0.140 | −31.15% |
| h=5 | autogluon | 0.032312 | −24.32% | −12.86% | −0.700 | −44.99% | 101 | autogluon_xgboost | 0.032648 | +36.10% | 0.532 | −31.21% |
| h=20 | hmm | 0.062634 | +52.37% | +23.13% | 0.683 | −29.19% | 25 | autogluon | 0.064239 | +55.90% | 0.719 | −29.19% |

For the 17 models at 5 bps/side, number with positive net cumulative return: h1 2, h5 8, h20 13. In h1, 14 models are negative and one is exactly/non-strictly zero in the saved metrics; h5 has 8 negative; h20 has 3 negative and one zero. Model forecast RMSE and backtest equity are distinct metrics and can rank models differently; this does not show that feature selection caused the differences.

**Backtest protocol:** `sign(predicted log return)`, fixed horizon, ignore new signals while invested, 1x exposure, monthly compounded equity, 0/5/10 bps per side. 5 bps figures include 5 bps on entry and exit/turnover per the saved backtest cost implementation; actual cost components are unavailable. Baseline evaluation window is 2024-11-19 through 2026-11-19; 509/505/490 origins at h1/h5/h20. Period was previously inspected; exploratory and descriptive, not execution evidence. Equity chart files display eight lowest-test-RMSE models per horizon.

**Interpretation:** At h5, lowest-RMSE model autogluon has −24.32% net cumulative return, while net-return leader autogluon_xgboost has +36.10% and a slightly higher RMSE. At h20, HMM has lowest RMSE while AutoGluon has higher net return. RMSE alone therefore does not identify the best backtest outcome in this sample. This is an observation, not a causal or confirmatory claim.

## Full A/B suite: both saved versions and all six interventions

The repository contains both `ab-suite-2026-11-23-skip-delta-v2` and `ab-suite-2026-11-23-skip-delta-capped-v1`. They must not be collapsed into one result: v2's online-update runs predate a validation-RMSE correction cap; the capped-v1 suite reran the online alternatives with `max_correction_rmse_multiple=1.0`. Both suites use a one-factor-at-a-time matrix with the same six alternatives:

| Variant | One changed setting vs baseline | What it probes |
|---|---|---|
| selection-alternative | `selection_method=legacy` | Direct selector-method A/B |
| warmup-alternative | `warmup_policy=impute-only` | Retain candidates and impute using train-only statistics; no leading train-row trim |
| source-start-alternative | `source_start_policy=gold` | Gold-only source start vs common start |
| market-asof-alternative | `market_asof_max_age_days=1` | One-day market timestamp tolerance vs baseline 3 days |
| online-every-matured | `online_update_policy=every-matured` | Residual correction on every matured label |
| online-rmse-trigger | `online_update_policy=rmse-trigger` | Triggered residual correction; v1 uses validation-RMSE cap |

17 model roster entries per horizon; 2 are no-feature references and 15 are feature-aware. Optional Delta-family models are excluded. Primary equity comparison uses 5 bps per side; reports store 0/5/10 bps metrics. All reported results are evaluation-block summaries, the evaluation was previously inspected, and no significance or uncertainty tests were reported.

### v2 issues and qualification

`ab-suite-2026-11-23-skip-delta-v2/ab_matrix.json` records:

- Legacy-selector report generation initially raised `KeyError` for `mean_fold_rank`, `rank_std`, and `top_k_fold_frequency`, fields that do not exist in the legacy ranking output. Report was recovered/rebuilt from completed training artifacts after adding legacy-selector report support. This was a report-generation failure, not a failed model fit.
- Initial exact-date market-as-of attempt failed because registered market features lacked training support; the saved alternative is a rerun with one-day as-of tolerance.
- Warm-up alternative completed 49 fits; HMM H5 and H20 failed strict convergence.
- The online-update runs predate the validation-RMSE correction cap. Their metrics are historical v2 observations, not evidence for the capped policy.

v2 `ab_results.csv` has 17 model/horizon results for most variants and 16 at warm-up H5/H20 (matched pair counts 16). The saved online v2 RMSE medians are especially degraded: every-matured −3.24%, −7.91%, −75.86% for h1/h5/h20; RMSE-trigger −7.26%, −25.64%, −435.24%. These are explicitly pre-cap historical results and should not be presented as capped-policy outcomes.

### Capped-v1 rerun summary, paired at 5 bps per side

Formulas:

- `RMSE improvement (%) = (baseline median return_rmse − variant median return_rmse) / baseline median return_rmse × 100`. Positive means variant has lower median RMSE.
- `Equity delta (pp) = median across paired models of (variant net_cumulative_return − baseline net_cumulative_return) × 100`. Positive means the variant's paired median return is higher, in percentage points.
- Win counts compare same model+horizon pairs; RMSE/equity tie threshold 1e-10 on the respective difference. For warm-up there are 16 matched models at h5/h20 due HMM failures.

| Variant | Horizon | Pairs | RMSE change | RMSE wins variant/baseline/tie | Median paired equity delta (pp) | Equity wins variant/baseline/tie |
|---|---:|---:|---:|---:|---:|---:|
| selector legacy | h1 | 17 | −0.02% | 8/7/2 | −1.21 | 4/9/4 |
| selector legacy | h5 | 17 | −0.16% | 5/10/2 | +0.14 | 9/4/4 |
| selector legacy | h20 | 17 | +0.81% | 8/7/2 | +0.00 | 5/5/7 |
| warm-up impute-only | h1 | 17 | −0.03% | 8/8/1 | −7.45 | 3/10/4 |
| warm-up impute-only | h5 | 16 | +0.67% | 12/3/1 | +6.09 | 8/5/3 |
| warm-up impute-only | h20 | 16 | +2.07% | 13/2/1 | −2.47 | 2/9/5 |
| source start = Gold | h1 | 17 | −0.05% | 6/10/1 | +0.00 | 5/8/4 |
| source start = Gold | h5 | 17 | +0.27% | 12/4/1 | +4.24 | 9/4/4 |
| source start = Gold | h20 | 17 | +1.59% | 11/5/1 | +0.00 | 8/2/7 |
| market as-of = 1 day | h1 | 17 | −0.05% | 9/7/1 | +0.00 | 7/6/4 |
| market as-of = 1 day | h5 | 17 | +0.76% | 12/4/1 | +14.74 | 10/3/4 |
| market as-of = 1 day | h20 | 17 | −0.54% | 7/9/1 | +0.00 | 5/8/4 |
| online every matured | h1 | 17 | −2.69% | 2/15/0 | −28.50 | 2/15/0 |
| online every matured | h5 | 17 | −4.68% | 2/15/0 | −8.03 | 7/10/0 |
| online every matured | h20 | 17 | −4.53% | 3/14/0 | +0.01 | 9/8/0 |
| online RMSE trigger | h1 | 17 | −5.90% | 0/17/0 | −35.99 | 2/15/0 |
| online RMSE trigger | h5 | 17 | −4.37% | 1/16/0 | +6.25 | 11/6/0 |
| online RMSE trigger | h20 | 17 | −4.44% | 3/14/0 | +11.43 | 10/7/0 |

The table's results are variant-vs-baseline, not selector-vs-117 features. RMSE reductions can coexist with lower net returns (warm-up h20); higher net returns can coexist with higher RMSE (online trigger h5/h20). No universal winner is supported.

### Pairwise data and chart provenance

- `reports/figures/gold_feature_selection_story_20261123/ab_suite_all_variants_model_metrics_5bps.csv` — every matched model/horizon pair for all six alternatives in v2 and capped-v1 (608 total rows).
- `ab_suite_all_variants_horizon_summary_5bps.csv` — paired summaries and win counts.
- Four RMSE/equity heatmaps in the same folder; `ab_suite_manifest.json` hashes raw inputs and generated charts.
- Generation script: `scripts/plot_feature_selection_ab_suite_story.py`.
