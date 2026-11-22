# Feature Selection Research Journey — สไลด์เล่าเส้นทางการทดลอง

> เนื้อหาสำหรับเพิ่มท้าย Canva โดยยึดหลัก “เนื้อหาและภาพจากข้อมูลจริง” ไม่เพิ่มงานตกแต่งสไลด์ ตัวเลข A/B อ้างอิงชุด `ab-suite-2026-11-23-skip-delta-capped-v1`; เป็นการเปรียบเทียบ selector ไม่ใช่การทดลอง 117 เทียบ 30

## ลำดับเรื่อง

คำถามตั้งต้น → ข้อจำกัดของ Correlation → วิธีจัดอันดับด้วย Permutation Importance → เหตุผลที่แยก Horizon → ปรับ selector และเปรียบเทียบ A/B → ผลจริงและ regression → บทเรียน/สิ่งที่ยังตอบไม่ได้

## Slide 1 — ทำไมต้องเลือก Feature

**ข้อความบนสไลด์**

- เริ่มจาก frozen registry 117 features: Gold 75, Silver 38, Market 4
- ใน A/B suite เพิ่ม Macro candidates และกรองตามคุณสมบัติข้อมูลฝั่ง training จึงมี candidate ที่เข้า selector h=1 จำนวน 123, h=5 จำนวน 127, h=20 จำนวน 126
- หลาย Feature เป็นตัวแปรตลาด, indicator และ transformation ที่อาจซ้ำข้อมูลกัน
- คำถามวิจัย: “เมื่อมี Feature จำนวนมาก ตัวไหนช่วยให้โมเดลพยากรณ์ได้ดีขึ้นจริงในแต่ละ Horizon?”

**ภาพ/ข้อมูล**: แผนภาพ inventory แบบข้อความ 117 base (75/38/4) → macro augmentation + training eligibility → 123/127/126 candidates → เลือก 30 ต่อ horizon. ใช้ตัวเลขแบบแยกแหล่ง ห้ามย่อให้เข้าใจว่า A/B เริ่มจาก 117 พอดี

**Speaker notes**: 117 คือ base registry เดิม ไม่ใช่จำนวน candidate ที่เข้า A/B run นี้ เพราะมี macro เพิ่มและตัวกรอง missingness ฝั่ง training. ตัวแปรเป้าหมายใน suite คือ forward log return ตาม horizon ไม่ใช่ราคาปิดโดยตรง.

**หลักฐาน**: `research/quant/benchmarks/gold_117_feature_registry.json`; `runs/baseline/training/settings.json`; `runs/baseline/report/feature_selection/candidate_catalog_h{1,5,20}.csv`.

## Slide 2 — Correlation ช่วยเห็นความซ้ำ แต่ไม่ตอบว่าอะไรพยากรณ์ได้

**ข้อความบนสไลด์**

- Correlation matrix ใน run นี้คำนวณความสัมพันธ์ระหว่าง Feature จาก training rows; ไม่มี target correlation อยู่ใน matrix นี้
- พบคู่ Feature ที่ |Pearson r| ≥ 0.90 จำนวน 12 คู่ใน candidate set ของแต่ละ Horizon
- หลังเลือก 30 ยังเหลือคู่สัมพันธ์สูง 2 คู่ใน h=1, 1 คู่ใน h=5 และ 0 คู่ใน h=20
- ตัวอย่าง h=1: `gold_downside_variance_share_20` กับ `gold_directional_balance_20`, r = −0.945
- จึงใช้ Correlation เพื่อมอง redundancy ไม่ใช่คะแนนคัดเลือกหรือหลักฐานว่า Feature ใดมี predictive value

**ภาพ/ข้อมูล**: `correlation_redundancy_by_horizon.png` (จำนวนคู่ใน candidate เทียบ selected 30). ใส่ caption ว่า “training-only feature-to-feature Pearson correlation; threshold |r|≥0.90”. ไม่ใช้ภาพนี้เรียก feature-target correlation.

**Speaker notes**: Correlation สูงระหว่าง input สองตัวบอกว่ามีข้อมูลร่วมกัน แต่ไม่ได้บอกว่าแต่ละตัวจะช่วยลด RMSE ในข้อมูลอนาคต. และการเหลือคู่ที่ correlated ไม่ได้แปลว่า selector ล้มเหลว เพราะ selector นี้จัดอันดับด้วย permutation importance ไม่ได้ทำ correlation pruning.

**หลักฐาน**: `runs/baseline/report/feature_selection/correlation_candidates_h{1,5,20}.csv`; `correlation_selected_h{1,5,20}.csv`.

## Slide 3 — จาก Legacy สู่ Stable-block Permutation Importance

**ข้อความบนสไลด์**

`Importance(j) = RMSE(permuted feature j) − RMSE(reference)`

1. สร้าง train split ตามเวลา แล้วกันช่วง purge ตาม Horizon
2. ฝึก Ridge (alpha=100) เป็น reference และวัด RMSE
3. สลับประวัติของ Feature ทีละตัว; วัด RMSE ที่เพิ่มขึ้น
4. เรียง Feature และเลือก 30 ต่อ Horizon

**ความต่างที่ทดสอบ**

- A · stable-block: จัดอันดับจาก 4 chronological training folds; permute ประวัติเป็น circular blocks ขนาด max(20, h+1, 8); เลือกด้วย mean fold rank
- B · legacy: ranking block เดียวใน training; permute feature history 5 รอบด้วย rowwise permutation; เลือกจาก mean RMSE increase
- ทั้งสองใช้ Ridge alpha=100 และไม่ใช้ evaluation rows ทำการเลือก

**ภาพ/ข้อมูล**: flow 7 ขั้นเป็นข้อความและลูกศรเรียบ ๆ; อาจใส่ตัวอย่างคะแนนจริง: stable-block อันดับ 1 — h=1 `silver_silver_momentum_60d` (+0.000222 RMSE), h=5 `gold_momentum_20` (+0.002303), h=20 `macro_real_yield_zscore_20` (+0.006024). คะแนนดังกล่าวเป็น average RMSE increase ตาม protocol ของ run; การเลือก stable-block ใช้ mean fold rank.

**Speaker notes**: RMSE ที่เพิ่มเป็นบวกหมายถึง reference model ไวต่อการรบกวน Feature นั้นภายใต้ split/model/protocol ที่กำหนด ไม่ใช่เหตุและผล. Correlated features อาจแบ่งกันแทนข้อมูล, และอันดับสูงอย่างเดียวไม่ได้พิสูจน์ว่าชุดที่เลือกดีกว่า full-feature model.

**หลักฐาน**: `src/quant/models/gold_permutation_feature_run.py`; `runs/baseline/training/selected_features.json`; `runs/selection-alternative/training/selected_features.json`; settings ของทั้งสอง run.

## Slide 4 — ชุด Feature เปลี่ยนไปตาม Horizon และวิธีจัดอันดับ

**ข้อความบนสไลด์**

- แต่ละ Horizon เลือก 30 features แยกกัน
- stable-block มี Feature ร่วมทั้งสาม Horizon 5 ตัว; legacy มี 8 ตัว
- ภายใน Horizon เดียวกัน stable-block กับ legacy เลือกซ้ำกัน h=1 16/30, h=5 15/30, h=20 14/30 เท่านั้น
- ตัวอย่างอันดับต้น stable-block: h=1 silver momentum 60d; h=5 gold momentum 20; h=20 real-yield z-score 20

**ภาพ/ข้อมูล**: `feature_overlap_by_selector.png`; อาจเพิ่มสามรายการ top features พร้อม permutation RMSE increase จาก Slide 3.

**Speaker notes**: สไลด์เก่ารายงาน 12 features ร่วมทุก Horizon จาก `gold_permutation_top30_v4` ซึ่งเป็นงาน 117-only รุ่นก่อน. จำนวน 12 ไม่ใช่ผลจาก macro-augmented A/B suite ปัจจุบัน; ใน baseline stable-block ของ suite นี้ intersection เท่ากับ 5. ต้องระบุเวอร์ชันเมื่ออ้างจำนวน.

**หลักฐาน**: `reports/figures/gold_permutation_top30_v4/`; `runs/{baseline,selection-alternative}/training/selected_features.json`; `feature_overlap_by_selector.csv`.

## Slide 5 — ทำให้การเทียบโมเดลยุติธรรมขึ้นแค่ไหน

**ข้อความบนสไลด์**

- A และ B ใช้ model roster เดียวกัน 17 โมเดลต่อ Horizon; 15 โมเดลใช้ Feature และ 2 baseline ไม่ใช้ Feature
- ภายในแต่ละ selector run, feature-aware models ใช้ selected set 30 ตัวเดียวกันต่อ Horizon
- ทั้งสองใช้ input window 8 observations, warehouse snapshot/target/split เดียวกัน และ evaluation แยกจากการเลือก Feature
- แต่ hyperparameters มาจากการค้นหากับ full-117 ก่อนหน้า และไม่ได้ retune หลังเปลี่ยน selector
- ชุดนี้จึงทดสอบ “วิธีเลือก 30 แบบใด” ไม่ได้ทดสอบผลของ 30 เทียบ 117 โดยตรง

**ภาพ/ข้อมูล**: ตาราง A stable-block vs B legacy: same 30 per-horizon *within run*, same 8-step window, same model roster/split; selector และ selected feature IDs ต่างกัน. แสดงข้อจำกัดเรื่อง hyperparameters เป็นแถวแยก.

**Speaker notes**: ไม่ควรสรุปความต่างระหว่างโมเดลใน benchmark รุ่นเก่าว่าเกิดจาก architecture อย่างเดียว หาก input features ต่างกัน. ใน A/B suite นี้ควบคุม set ให้เหมือนกันข้าม feature-aware models ภายใน variant แต่ A กับ B ตั้งใจใช้ selector และ selected IDs ต่างกันเพื่อทดสอบ selector. `zero_return` และ `historical_mean_return` เป็น no-feature baselines.

**หลักฐาน**: `ab_matrix.json`; `runs/{baseline,selection-alternative}/training/settings.json`; `training/selected_features.json`; `report/test_and_backtest_metrics.csv`.

## Slide 6 — ทดลองแล้วเกิดอะไรขึ้น? — A/B Experiment Results

**ข้อความบนสไลด์**

เปรียบเทียบ A = stable-block กับ B = legacy บน 17 โมเดลที่จับคู่ได้ต่อ Horizon (51 คู่รวม). ค่าเป็น median evaluation return RMSE; ต่ำกว่าดีกว่า.

| Horizon | A stable-block | B legacy | B ลด RMSE เทียบ A | B/A wins (เสมอ) |
|---|---:|---:|---:|---:|
| h=1 | 0.015175 | 0.015178 | −0.020% | 8 / 7 (2) |
| h=5 | 0.032881 | 0.032934 | −0.161% | 5 / 10 (2) |
| h=20 | 0.064048 | 0.063532 | +0.806% | 8 / 7 (2) |
| รวม | — | — | — | B ชนะ 21 · A ชนะ 24 · เสมอ 6 |

**ข้อค้นพบ**: ไม่มี selector ไหนชนะทุก Horizon; stable-block ชนะรวม 24 ต่อ 21 แต่ median ที่ h=20 เป็นฝั่ง legacy. มี regression เช่น legacy ทำให้ h=20 OLS RMSE แย่ลง 21.67% แต่ h=20 RBF_SVR ดีขึ้น 7.46%.

**ภาพ/ข้อมูล**: `selector_ab_median_rmse.png` และ `selector_ab_model_deltas.png`; หากพื้นที่พอ ให้แสดงตัวอย่าง regression สองทิศทางข้างต้น.

**Speaker notes**: “B ลด RMSE (%)” คำนวณ (RMSE_A−RMSE_B)/RMSE_A×100. ค่าบวกคือ B ดีขึ้น. Suite ตั้ง `cost_bps_per_side=0` จึงใช้ `base_rmse` ซึ่งเท่ากับ `return_rmse` สำหรับคู่นี้. ไม่มี statistical significance test หรือ confidence interval; evaluation holdout เคยถูกตรวจดูมาก่อน จึงเป็นผลเชิง exploratory. ชื่อ `skip-delta-capped-v1`: optional Delta-family models ถูก skip; online correction cap ตั้งไว้ แต่ policy none ในการเปรียบเทียบ selector จึงไม่ใช่ intervention นี้.

**หลักฐาน**: `ab_matrix.json`; `ab_results.csv`; `runs/{baseline,selection-alternative}/report/test_and_backtest_metrics.csv`; generated paired CSV and manifest.

## Slide 7 — สิ่งที่ผลบอก และสิ่งที่ยังสรุปไม่ได้

**สิ่งที่เห็นในหลักฐาน**

- เปลี่ยน selector แล้ว selected inputs เปลี่ยนจริง: ซ้ำกันในแต่ละ h เพียง 14–16 จาก 30
- แต่ผล RMSE ไม่ชนะสม่ำเสมอ; stable-block wins 24, legacy 21, เสมอ 6
- การเลือกแยก Horizon สำคัญ: intersection ใน run ปัจจุบันไม่เท่ากับงาน 117-only รุ่นก่อน
- Correlation อธิบายความซ้ำระหว่าง inputs ได้ แต่ไม่ใช่ score ของการคัดเลือก

**ยังไม่ทราบ**

- ผลของการลด 117 เหลือ 30 โดยตรง เพราะ suite นี้ไม่ได้ทำ controlled full-117 vs selected-30 A/B
- ผลหลัง retune hyperparameters สำหรับแต่ละ selector
- ความไม่แน่นอนทางสถิติและผลบน holdout ใหม่ที่ยังไม่ถูกตรวจ
- ผลของ optional Delta-family models ซึ่งถูก skip

**ผล suite ที่เกี่ยวข้อง (ไม่ใช่ feature-selection A/B)**: warmup-alternative สำเร็จ 49/51 และ HMM ล้มเหลวที่ h=5,20; source-start, market-asof และ online-update เป็น intervention คนละเรื่อง ห้ามนำมานับเป็นหลักฐาน selector. เทียบ baseline ด้วย `return_rmse`: online-every-matured ชนะ baseline เพียง 7/51 คู่; online-rmse-trigger 4/51 คู่. รายละเอียดอื่นใน evidence appendix.

**Proposed Improvement**: ทำ nested chronological experiment ที่ใช้ training/validation ภายในสำหรับเลือกและ retune, คง test block ใหม่ที่ยังไม่เปิดดู; เปรียบเทียบ full candidate, selected30 และจำนวนอื่นด้วย split/roster เดียวกัน พร้อม uncertainty interval.

**Speaker notes**: บทสรุปที่ข้อมูลรองรับคือ selector ทำให้ชุด inputs ต่างกันและผลขึ้นกับ Horizon/Model; ยังไม่มีหลักฐานว่าการเลือก 30 โดยตัวมันเองเพิ่มคุณภาพเหนือ full 117.

**หลักฐาน**: A/B results; settings; selector source; experiment matrix.

## ภาพจากข้อมูลจริง

- `reports/figures/gold_feature_selection_story_20261123/correlation_redundancy_by_horizon.png`
- `reports/figures/gold_feature_selection_story_20261123/feature_overlap_by_selector.png`
- `reports/figures/gold_feature_selection_story_20261123/selector_ab_median_rmse.png`
- `reports/figures/gold_feature_selection_story_20261123/selector_ab_model_deltas.png`

ใช้ภาพเหล่านี้แบบตรงไปตรงมา ไม่ต้องเพิ่ม illustration หรือตกแต่งเพิ่มเติม. ตัวเลขสร้างจาก CSV/JSON ของ run; provenance และ hashes อยู่ใน `manifest.json`.

## Slide 8 — Model Results: RMSE ไม่ได้แทน Equity

**ข้อความบนสไลด์**

ผล baseline stable-block บน evaluation period ที่ cost 5 bps ต่อด้าน (เลือกตัวอย่างตามผลใน evaluation เพื่ออธิบาย metric เท่านั้น; ไม่ใช้เลือกโมเดล)

| Horizon | RMSE ต่ำสุด | RMSE | Net cumulative return | Sharpe | Max drawdown |
|---|---|---:|---:|---:|---:|
| h=1 | autogluon_gbm | 0.015160 | +8.42% | 0.140 | −31.15% |
| h=5 | autogluon | 0.032312 | −24.32% | −0.700 | −44.99% |
| h=20 | hmm | 0.062634 | +52.37% | 0.683 | −29.19% |

ที่ h=5 โมเดล RMSE ต่ำสุดไม่ใช่โมเดล Net return สูงสุด: `autogluon_xgboost` มี RMSE 0.032648 และ net cumulative return +36.10% (Sharpe 0.532, max drawdown −31.21%). ที่ h=20 `autogluon` ได้ net return สูงสุด +55.90% แต่ RMSE 0.064239 สูงกว่า HMM.

**ภาพ/ข้อมูล**: ตารางค่าจริงจาก `test_and_backtest_metrics.csv` ที่ cost 5 bps/side. ชี้ให้เห็นว่า forecast loss และ strategy outcome วัดคนละด้าน.

**Speaker notes**: metric leaders เลือกจาก evaluation block เพื่อสรุปสิ่งที่เกิดขึ้นเท่านั้น ไม่ใช่ขั้นตอนเลือกโมเดล. Backtest ใช้ sign(predicted log return), fixed horizon, ไม่รับสัญญาณใหม่ขณะยังถือ position, 1x exposure และ compounding; transaction cost 5 bps ต่อด้าน. Evaluation window เคยถูกตรวจมาก่อน ผลจึง exploratory ไม่ใช่ผลยืนยันหรือการรับรองการซื้อขายจริง.

**หลักฐาน**: `runs/baseline/report/test_and_backtest_metrics.csv`; `runs/baseline/report/report.md`.

## Slide 9 — Equity Curves: ผลเมื่อรวมต้นทุน 5 bps/side

**ข้อความบนสไลด์**

- แสดง equity curve และ monthly return ของ 8 โมเดลที่ RMSE ต่ำสุดในแต่ละ Horizon
- ผลสุทธิแตกต่างกันตาม Horizon; h=5 RMSE leader มี cumulative return ติดลบ แม้ h=20 RMSE leader เป็นบวก
- อ่านกราฟพร้อม Sharpe, maximum drawdown, trade count และต้นทุน ไม่ดู cumulative return อย่างเดียว

**ภาพ/ข้อมูล**: ใช้รายงานจริง 3 รูป วางแยก h=1, h=5, h=20: `test_equity_monthly_h1.png`, `test_equity_monthly_h5.png`, `test_equity_monthly_h20.png` จาก baseline report. ภาพเหล่านี้แสดง 8 โมเดล RMSE ต่ำสุดต่อ horizon ไม่ใช่การเทียบ A/B selector.

**Speaker notes**: Evaluation ช่วง 2024-11-19 ถึง 2026-11-19; จำนวน origins h1=509, h5=505, h20=490. ข้อมูลเป็น backtest เชิงพรรณนา; ไม่ใช่ผล execution. 5 bps/side เป็นสมมติฐานรวม spread/slippage/commission เนื่องจากส่วนประกอบต้นทุนจริงแยกไม่ได้. First/last month อาจเป็นเดือนบางส่วน.

**หลักฐาน**: `runs/baseline/report/test_equity_monthly_h{1,5,20}.png`; `runs/baseline/report/report.md`; `test_and_backtest_metrics.csv`.

## Slide 10 — A/B Suite: เราทดสอบอะไรบ้าง

**ข้อความบนสไลด์**

ทุก variant เปลี่ยนปัจจัยเดียวเทียบ baseline; 17 โมเดล × 3 Horizon, ตัด optional Delta-family models ออก

| Variant | สิ่งที่เปลี่ยนจาก baseline |
|---|---|
| Feature selection | stable-block → legacy selector |
| Warm-up | train-filter → impute-only |
| Source start | common → เริ่มจาก Gold |
| Market as-of | อนุญาตข้อมูลย้อนหลังสูงสุด 3 วัน → 1 วัน |
| Online update | ไม่ปรับ → update ทุก matured label |
| Online update | ไม่ปรับ → update เมื่อ RMSE trigger |

**ภาพ/ข้อมูล**: ตาราง intervention; ชี้ว่าเฉพาะแถว Feature selection ทดสอบวิธีเลือก Feature โดยตรง. อีก 5 variant เป็นการทดสอบระบบข้อมูล/การ update.

**Speaker notes**: Suite มี baseline หนึ่งชุดและหก alternatives, one-factor-at-a-time. Primary results ด้าน equity ใช้ต้นทุน 5 bps ต่อด้าน; source CSV มี 0/5/10 bps. Evaluation เป็น holdout ที่เคยตรวจมาก่อน. ไม่รวม 35 optional Delta-family models.

**หลักฐาน**: `ab-suite-2026-11-23-skip-delta-capped-v1/ab_matrix.json`; `runs/*/training/settings.json`.

## Slide 11 — รอบ v2: เห็นผลครบ แต่ Online run ยังไม่มี cap รุ่นใหม่

**ข้อความบนสไลด์**

- แสดงครบทั้ง 6 variant แยก Horizon: heatmap ซ้าย = median RMSE change; ขวา = median paired net-return change ที่ 5 bps/side
- ใน v2, online-every-matured ที่ h=20 มี median RMSE แย่ลง 75.86%; online-rmse-trigger แย่ลง 435.24%
- ผล equity online ไม่ได้แย่ทุก Horizon; RMSE กับ equity จึงให้คำตอบคนละแบบ
- **ข้อจำกัดสำคัญ**: `ab_matrix` ระบุว่า online-update runs นี้ทำก่อน validation-RMSE correction cap; ห้ามใช้อธิบายผลของ capped policy รุ่นปัจจุบัน

**ภาพ/ข้อมูล**: `ab_suite_v2_rmse_heatmap.png` และ `ab_suite_v2_equity_heatmap_5bps.png`.

**Speaker notes**: v2 คือผลรอบก่อนที่ยังมีประโยชน์ต่อการติดตามประวัติ แต่ต้องแยกจาก `skip-delta-capped-v1`. v2 มี 17 model fits ต่อ h ยกเว้น warmup H5/H20 ที่ไม่มี HMM. ใน v2 online-rmse-trigger h20 RMSE แย่ลงมาก (median improvement −435.24%) แต่ median paired equity เปลี่ยน +2.10pp; เพราะ policy รุ่นนี้ยังไม่มี cap ที่มาเพิ่มทีหลัง จึงไม่ใช่ผลของ policy ที่ถูก cap. ไม่มี statistical testing.

**หลักฐาน**: `ab-suite-2026-11-23-skip-delta-v2/ab_matrix.json`; `ab_results.csv`; `ab_figure_summary.csv`.

## Slide 12 — Capped v1 Rerun: ผลหลังแก้ Online Correction

**ข้อความบนสไลด์**

- ใช้ 6 variant เดิม; online runs ถูก rerun ภายใต้ correction cap 1.0× validation RMSE
- Online update ทั้งสองแบบมี median RMSE แย่ลงทุก Horizon
  - every-matured: −2.69%, −4.68%, −4.53% (h=1/5/20)
  - RMSE-trigger: −5.90%, −4.37%, −4.44%
- แต่ equity เปลี่ยนไม่เหมือนกัน: RMSE-trigger มี median paired net return +6.26pp ที่ h=5 และ +11.43pp ที่ h=20; h=1 ลดลง −35.99pp
- Warm-up impute-only ลด median RMSE ที่ h=5/20 แต่ h=20 median paired net return ลดลง −2.47pp และ HMM fit ไม่ผ่านที่ h=5/20

**ภาพ/ข้อมูล**: `ab_suite_capped_v1_rmse_heatmap.png` และ `ab_suite_capped_v1_equity_heatmap_5bps.png`.

**Speaker notes**: Positive RMSE change means lower variant RMSE than baseline; negative equity delta means lower median paired net cumulative return. ตัวเลขเป็น median ต่อ Horizon จาก matched model pairs. Warm-up pair count H1=17,H5=16,H20=16 เพราะ HMM ล้มเหลว H5/H20. Online-RMSE-trigger แสดง trade-off ระหว่าง forecast RMSE กับผล backtest ใน sample นี้; ไม่ควรเลือก policy จาก return อย่างเดียวหรือจาก holdout ที่เคยตรวจแล้ว.

**หลักฐาน**: `ab-suite-2026-11-23-skip-delta-capped-v1/ab_matrix.json`; `runs/*/report/test_and_backtest_metrics.csv`; derived paired CSV/heatmaps.

## Slide 13 — ผลรวม A/B: ไม่มี Variant ที่ชนะทุกด้าน

**ข้อความบนสไลด์**

- Feature selector เป็นการทดสอบเดียวที่เปลี่ยน selection method โดยตรง; stable-block ชนะ RMSE รวม 24 ต่อ 21 (เสมอ 6) ใน 51 model/Horizon pairs แต่ไม่ได้ชนะทุก Horizon
- Warm-up, source start และ market as-of ทำให้ RMSE/equity เปลี่ยนคนละทิศตาม Horizon; เป็นผลของ intervention เหล่านั้น ไม่ใช่หลักฐานว่า Feature Selection ดีขึ้น
- Online updates ใน capped v1 ทำให้ RMSE median แย่ลงทุก Horizon; equity บาง Horizon ดีขึ้นและบาง Horizonแย่ลง
- v2 online metrics เป็นก่อน cap; ต้องอ้าง v1 เมื่อต้องการผล capped policy

**ปัญหา/การแก้ระหว่าง experiment**

- v2 สร้าง report ของ legacy selector ไม่ผ่านเพราะ report คาดคอลัมน์ fold-rank ที่ selector นี้ไม่มี; สร้าง report ใหม่จาก training artifacts หลังเพิ่ม support
- exact-date market alignment รอบแรกไม่มี training support สำหรับ registered market features; rerun ใช้ as-of limit 1 วัน
- warm-up impute-only มี HMM failure ที่ h=5 และ h=20; v1 จึงมี 49/51 fits แทน 51/51

**ยังสรุปไม่ได้**: ไม่มี significance/uncertainty test; evaluation ถูกตรวจในงานก่อน; ไม่มี unseen final holdout; ผล equity เป็น backtest ภายใต้ cost assumption ไม่ใช่ผล execution.

**ภาพ/ข้อมูล**: ใช้ heatmaps หน้า 11–12 และแสดง matched sample count ทุกช่อง/ตาราง.

**Speaker notes**: รายงานคู่แบบ same model+horizon. RMSE improvement = (baseline median RMSE − variant median RMSE)/baseline median ×100. Equity delta คือ median ของ (variant−baseline) net cumulative return ในแต่ละ matched model pair หน่วย percentage points. ทุกผลเป็น descriptive/exploratory.

**หลักฐาน**: v2/v1 `ab_matrix.json`, raw `ab_results.csv` และ derived paired rows.

## A/B suite charts and data tables

- `reports/figures/gold_feature_selection_story_20261123/ab_suite_v2_rmse_heatmap.png`
- `reports/figures/gold_feature_selection_story_20261123/ab_suite_v2_equity_heatmap_5bps.png`
- `reports/figures/gold_feature_selection_story_20261123/ab_suite_capped_v1_rmse_heatmap.png`
- `reports/figures/gold_feature_selection_story_20261123/ab_suite_capped_v1_equity_heatmap_5bps.png`
- Pair rows and horizon summaries: `ab_suite_all_variants_model_metrics_5bps.csv`, `ab_suite_all_variants_horizon_summary_5bps.csv`
