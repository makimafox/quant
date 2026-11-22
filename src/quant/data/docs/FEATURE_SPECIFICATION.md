# Feature Specification

เอกสารนี้เป็นข้อตกลง feature ที่สร้างจริงจาก cleaned data สำหรับ `h=1`, `h=5`
และ `h=20` โดยใช้ native observations เป็นหน่วยเวลา

- `t` = gold observation ปัจจุบัน
- `h` = horizon ของไฟล์
- `C_t` = `gold_close` ที่เวลา `t`
- `r_t` = `gold_log_return` ที่เวลา `t`
- feature ทุกตัวต้องใช้ข้อมูลไม่เกิน `t`
- `forward_log_return` เป็น target ภายนอก feature file ไม่ใช่ feature

## ขอบเขตและกติกาที่ทีมต้องใช้ร่วมกัน

- แหล่งข้อมูลที่อนุมัติคือไฟล์ใน `src/quant/data/cleaned/` ทั้ง 4 ไฟล์เท่านั้น
- `h=1`, `h=5`, `h=20` หมายถึงจำนวน native observations ไม่ใช่จำนวนวันปฏิทิน
- สูตร rolling, lag และ diff ต้องใช้ข้อมูลย้อนหลังถึง `t` เท่านั้น
- target ใช้สำหรับ screening และ validation ภายนอก feature file ห้ามนำมาเป็น input
- ค่า missing จาก source macro/COT ห้ามเติมเป็นศูนย์โดยไม่มี policy ที่อนุมัติ
- การเลือก feature สุดท้ายต้องทำด้วย chronological walk-forward validation ไม่ใช่
  full-sample correlation เพียงอย่างเดียว

## สถานะและเกณฑ์การคัดแยก

| สถานะ | ความหมาย | การใช้งาน |
|---|---|---|
| `KEEP` | ผ่าน coverage, finite-value, non-constant และ low-signal gate | candidate สำหรับ validation |
| `REVIEW_LOW_SIGNAL` | มีข้อมูลและสูตรถูกต้อง แต่ `abs(Spearman rho) < 0.02` | เก็บไว้เพื่อทดสอบ stability เพิ่ม |
| `REVIEW_LOW_COVERAGE` | coverage ต่ำกว่า 80% | ตรวจ source และ missingness ก่อนใช้ |
| `KEEP_AUDIT_ONLY` | เป็น metadata หรือ availability field | ใช้ตรวจ provenance/leakage ไม่ส่งเข้าโมเดลโดยอัตโนมัติ |
| `DROP_HARD_INVALID` | constant, non-finite, non-numeric ที่ไม่ใช่ metadata หรือมี structural leakage | ไม่ใช้จนกว่าจะแก้ source/logic |

`abs(Spearman rho) >= 0.05` ใน selected files เป็นเพียง descriptive screen
ส่วน `abs(Spearman rho) >= 0.02` ใน model-ready เป็น quality gate ต่ำเพื่อรักษา
candidate ไว้ให้มากที่สุด ไม่ใช่เกณฑ์พิสูจน์ predictive power

## ฟิลด์ที่ต้องรายงานต่อทีมก่อน train

สำหรับทุก feature ให้ตรวจจาก `timeframe_feature_quality_report.csv` และรายงาน:

- `horizon` และชื่อ feature
- `coverage`, `non_null`, `finite_rate` และ `nunique`
- `spearman_rho`, `abs_spearman_rho` และ `n_target_pairs`
- `status` และ `reason`
- `structural_leakage_check`
- source column และสูตรจากตารางด้านล่าง

ค่าดังกล่าวเป็นหลักฐานประกอบการตัดสินใจ ไม่ใช่การรับรองว่า feature จะทำกำไร

## Feature ใหม่รอบ Macro-specific

รายการนี้เป็น **candidate ที่เสนอเพิ่มจากรอบก่อน** สถานะการนำเข้า pipeline
สรุปไว้ในหัวข้อ “สถานะ candidate จาก commit” ด้านล่าง ทุก feature ยังคงเป็น
candidate จนกว่าจะผ่าน source, PIT, quality และ walk-forward gates
เครื่องหมาย `★ NEW` ใช้แยก feature รอบนี้ให้เห็นชัดเจน

### `h=1` — Daily shock และ event reaction

| Feature | สูตร | ความหมาย | สถานะข้อมูล |
|---|---|---|---|
| `★ NEW fed_rate_acceleration_1` | `ΔFED_t - ΔFED_{t-1}` | Fed กำลังเร่งหรือชะลอการเปลี่ยนแปลง | สร้างจาก `DFF` |
| `★ NEW fed_rate_percentile_60` | `percentile(FED_t, window=60)` | ระดับ policy เทียบกับช่วงล่าสุด | สร้างจาก `DFF` |
| `★ NEW days_since_rate_change` | `t - วันที่ FED เปลี่ยนครั้งล่าสุด` | อายุของ policy action | ต้องระบุ event rule |
| `★ NEW policy_reversal_flag` | `1[sign(ΔFED_t) != sign(ΔFED_{t-1})]` | จุดกลับทิศของ policy | สร้างจาก `DFF` |
| `★ NEW real_yield_zscore_20` | `(RY_t - mean_{20}) / std_{20}` | real yield สูง/ต่ำผิดปกติ | สร้างจาก `DFII10` |
| `★ NEW real_yield_rolling_std_5` | `std(RY_{t-4},...,RY_t)` | ความผันผวนของ real yield | สร้างจาก `DFII10` |
| `★ NEW real_yield_shock_1` | `abs(ΔRY_t) > Q_{rolling}` | เหตุการณ์ real-yield shock | สร้างจาก `DFII10` |
| `★ NEW us10y_change_1` | `DGS10_t - DGS10_{t-1}` | nominal 10Y shock | ต้องเพิ่ม `DGS10` |
| `★ NEW us10y_zscore_20` | `(DGS10_t - mean_{20}) / std_{20}` | nominal yield ผิดจาก regime ล่าสุด | ต้องเพิ่ม `DGS10` |
| `★ NEW us10y_rolling_std_5` | `std(DGS10_{t-4},...,DGS10_t)` | ความผันผวนของ nominal 10Y | ต้องเพิ่ม `DGS10` |
| `★ NEW policy_surprise_1` | `actual_rate_change - expected_rate_change` | Fed hawkish/dovish surprise | ต้องมี futures/OIS expectation |
| `★ NEW policy_shock_abs_1` | `abs(policy_surprise_1)` | ขนาดของ policy surprise | ต้องมี futures/OIS expectation |
| `★ NEW policy_shock_direction_1` | `sign(policy_surprise_1)` | ทิศทาง hawkish/dovish | ต้องมี futures/OIS expectation |
| `★ NEW days_since_fomc` | `t - วันที่ FOMC ล่าสุด` | อายุของ policy event | ต้องมี FOMC dates |
| `★ NEW cpi_release_flag_1` | `1` เมื่อมี CPI release ณ `t` | ปฏิกิริยารอบประกาศ CPI | ต้องมี release timestamp |
| `★ NEW cpi_surprise_1` | `actual_CPI - expected_CPI` | CPI สูง/ต่ำกว่าที่ตลาดคาด | ต้องมี consensus และ vintage |

### `h=5` — Multi-session transmission

| Feature | สูตร | ความหมาย | สถานะข้อมูล |
|---|---|---|---|
| `★ NEW fed_rate_acceleration_5` | `ΔFED_t - ΔFED_{t-5}` | ความเร็วการเปลี่ยน policy ในรอบสั้น | สร้างจาก `DFF` |
| `★ NEW us10y_change_5` | `DGS10_t - DGS10_{t-5}` | nominal yield trend | ต้องเพิ่ม `DGS10` |
| `★ NEW us10y_return_5` | `DGS10_t / DGS10_{t-5} - 1` | การเปลี่ยนแปลงเชิงสัดส่วนของ yield | ต้องเพิ่ม `DGS10` |
| `★ NEW real_yield_zscore_60` | `(RY_t - mean_{60}) / std_{60}` | real-yield regime ระยะกลาง | สร้างจาก `DFII10` |
| `★ NEW us10y_rolling_std_20` | `std(DGS10_{t-19},...,DGS10_t)` | bond volatility ระยะกลาง | ต้องเพิ่ม `DGS10` |
| `★ NEW yield_policy_ratio` | `DGS10_t / FED_t` | relative level ของ long yield ต่อ policy | ต้องเพิ่ม `DGS10` |
| `★ NEW term_policy_spread` | `DGS10_t - FED_t` | long yield เทียบ policy rate | ต้องเพิ่ม `DGS10` |
| `★ NEW term_policy_spread_change_5` | `spread_t - spread_{t-5}` | curve steepening/flattening | ต้องเพิ่ม `DGS10` |
| `★ NEW policy_curve_inversion` | `1[DGS10_t < FED_t]` | policy rate สูงกว่า long yield | ต้องเพิ่ม `DGS10` |
| `★ NEW breakeven_10y_change_5` | `Δ(DGS10 - DFII10)_{5}` | inflation expectation เปลี่ยน | ต้องมี `DGS10` |
| `★ NEW cpi_mom` | `CPI_t / CPI_{t-1} - 1` | เงินเฟ้อรายเดือน | สร้างจาก monthly CPI |
| `★ NEW cpi_yoy_change` | `CPI_YoY_t - CPI_YoY_{t-1}` | เงินเฟ้อเร่งหรือชะลอ | สร้างจาก monthly CPI |
| `★ NEW real_yield_x_cpi` | `RY_t × CPI_YoY_t` | interaction ระหว่างต้นทุนจริงกับเงินเฟ้อ | ต้องสร้าง `CPI_YoY` |
| `★ NEW post_fomc_drift_5` | `gold_return` หลัง FOMC 5 observations | การตอบสนองหลัง policy event | ต้องมี FOMC dates |

### `h=20` — Structural macro regime

| Feature | สูตร | ความหมาย | สถานะข้อมูล |
|---|---|---|---|
| `★ NEW fed_rate_percentile_60` | `percentile(FED_t, window=60)` | policy regime ระยะกลาง | สร้างจาก `DFF` |
| `★ NEW fed_policy_regime` | `easing / neutral / tightening` จาก `ΔFED` | state ของนโยบาย Fed | ต้องกำหนด threshold |
| `★ NEW real_policy_rate` | `FED_t - CPI_YoY_t` | ex-post real policy rate | ต้องสร้าง `CPI_YoY` |
| `★ NEW real_policy_rate_change_20` | `Δ(FED - CPI_YoY)_{20}` | การเปลี่ยนต้นทุนจริงเชิง policy | ต้องสร้าง `CPI_YoY` |
| `★ NEW us10y_level` | `DGS10_t` | ระดับ nominal 10Y | ต้องเพิ่ม `DGS10` |
| `★ NEW us10y_change_20` | `DGS10_t - DGS10_{t-20}` | nominal yield trend | ต้องเพิ่ม `DGS10` |
| `★ NEW real_yield_duration_20` | จำนวน observations ที่ `sign(ΔRY)` เดิม | persistence ของ real-yield trend | สร้างจาก `DFII10` |
| `★ NEW real_yield_drawdown` | `RY_t / rolling_max(RY) - 1` | ระยะห่างจาก real-yield peak | สร้างจาก `DFII10` |
| `★ NEW real_yield_regime` | `falling / neutral / rising` จาก `ΔRY` | state ของ real yield | ต้องกำหนด threshold |
| `★ NEW breakeven_10y` | `DGS10_t - DFII10_t` | inflation expectation จากตลาดพันธบัตร | ต้องเพิ่ม `DGS10` |
| `★ NEW breakeven_10y_change_20` | `Δ(DGS10 - DFII10)_{20}` | inflation expectation trend | ต้องเพิ่ม `DGS10` |
| `★ NEW cpi_yoy` | `CPI_t / CPI_{t-12} - 1` | เงินเฟ้อรายปี | สร้างจาก monthly CPI |
| `★ NEW cpi_mom_annualized` | `12 × ln(CPI_t / CPI_{t-1})` | เงินเฟ้อรายเดือนแบบ annualized | สร้างจาก monthly CPI |
| `★ NEW cpi_3m_annualized` | `4 × ln(CPI_t / CPI_{t-3})` | เงินเฟ้อระยะสั้นแบบลด noise | สร้างจาก monthly CPI |
| `★ NEW cpi_6m_annualized` | `2 × ln(CPI_t / CPI_{t-6})` | เงินเฟ้อระยะกลางแบบลด noise | สร้างจาก monthly CPI |
| `★ NEW cpi_trend_slope_6` | slope ของ `CPI_YoY` ใน 6 เดือน | แนวโน้มเงินเฟ้อ | สร้างจาก monthly CPI |
| `★ NEW cpi_acceleration` | `ΔCPI_YoY_t - ΔCPI_YoY_{t-1}` | จุดเร่ง/ชะลอของเงินเฟ้อ | สร้างจาก monthly CPI |
| `★ NEW cpi_mom_acceleration` | `CPI_MoM_t - CPI_MoM_{t-1}` | การเร่ง/ชะลอของเงินเฟ้อรายเดือน | สร้างจาก monthly CPI |
| `★ NEW cpi_high_regime` | `1[CPI_YoY > training_quantile]` | state เงินเฟ้อสูง | ต้อง fit ใน training fold |
| `★ NEW cpi_direction` | `accelerating / stable / decelerating` | ทิศทางเงินเฟ้อ | ต้องกำหนด threshold |
| `★ NEW inflation_regime` | `low / normal / high` จาก training quantile | state เงินเฟ้อ | ต้อง fit ใน training fold |
| `★ NEW tightening_high_inflation` | `1[ΔFED>0 AND CPI_YoY high]` | tightening ขณะเงินเฟ้อสูง | ต้องสร้าง `CPI_YoY` |

### Features ใหม่ที่ใช้ได้หลาย timeframe

| Feature | สูตร | ความหมาย | สถานะข้อมูล |
|---|---|---|---|
| `★ NEW fed_cpi_gap` | `FED_t - CPI_YoY_t` | policy rate เทียบเงินเฟ้อ | ต้องสร้าง `CPI_YoY` |
| `★ NEW fed_minus_cpi_change` | `ΔFED - ΔCPI_YoY` | policy ตอบสนองทันเงินเฟ้อหรือไม่ | ต้องสร้าง `CPI_YoY` |
| `★ NEW real_policy_rate_zscore` | `zscore(FED - CPI_YoY)` | real policy rate ผิดจาก regime ล่าสุดหรือไม่ | ต้องสร้าง `CPI_YoY` |
| `★ NEW real_policy_rate_regime` | `negative / neutral / positive` | state ของ ex-post real policy rate | ต้องสร้าง `CPI_YoY` |
| `★ NEW fed_vs_bond_divergence` | `ΔFED - ΔDGS10` | Fed กับ bond market เคลื่อนสวนกัน | ต้องเพิ่ม `DGS10` |
| `★ NEW nominal_real_yield_decomposition` | `ΔDGS10 - ΔDFII10` | ส่วนของ yield ที่มาจาก inflation expectation | ต้องเพิ่ม `DGS10` |
| `★ NEW real_share_of_yield_move` | `ΔDFII10 / ΔDGS10` | สัดส่วน real-yield ใน yield shock | ต้องเพิ่ม `DGS10` |
| `★ NEW yield_shock_x_gold_volatility` | `abs(ΔRY) × gold_volatility` | gold sensitivity ใน bond shock | ใช้ source ปัจจุบันได้ |
| `★ NEW macro_regime_state` | คู่สถานะ Fed × CPI × real yield | จำแนก regime เศรษฐกิจ | ต้องสร้าง state variables |
| `★ NEW cpi_observation_age_bucket` | bucket ของ `cpi_age_days` | แยก CPI ใหม่/เก่า | มี source metadata แล้ว |
| `★ NEW policy_inaction_high_inflation` | `1[CPI สูง AND ΔFED=0]` | Fed ยังไม่ตอบสนองขณะเงินเฟ้อสูง | ต้องสร้าง `CPI_YoY` |

Feature ที่มีคำว่า `DGS10`, `policy_surprise`, `cpi_surprise`, `FOMC` หรือ
`breakeven` ต้องตรวจ status รายตัวด้านล่าง เพราะบางส่วนสร้างได้จาก FRED ที่เพิ่ม
เข้ามาแล้ว ขณะที่ event/surprise features ยังติดเงื่อนไขแหล่งข้อมูลและเวลาเผยแพร่

### สถานะ candidate จาก commit `6190151`

นำ feature ที่คำนวณจาก `DFF`, `DFII10`, `DGS10` และ `CPIAUCSL` ซึ่ง align แบบ
conservative เข้า `macro_specific_features.csv` แล้ว และ `build_timeframe_features.py`
จะส่งต่อเข้า `h1_feature.csv`, `h5_feature.csv`, `h20_feature.csv` ตาม suffix
ของ horizon ส่วน feature ที่ใช้ได้ทุก horizon จะถูกส่งเข้าทั้งสามไฟล์
รายละเอียดชื่อที่สร้างและรายการที่ block จะถูกบันทึกใน
`macro_modeling_handoff.json` เมื่อรัน pipeline

ยัง block `policy_surprise_1`, `policy_shock_abs_1`, `policy_shock_direction_1`,
`cpi_surprise_1`, `days_since_fomc` และ `cpi_release_flag_1` จนกว่าจะมีข้อมูล
expectation หรือปฏิทินพร้อม release timestamp ที่ตรวจสอบได้; `post_fomc_drift_5`
เป็นผลตอบสนองจากราคาทอง จึงไม่ส่งเข้า predictor; regime ที่ต้องใช้ quantile เช่น
`cpi_high_regime`, `inflation_regime`, `tightening_high_inflation` และ
`policy_inaction_high_inflation` ต้อง fit threshold ภายใน training fold ก่อน;
`yield_shock_x_gold_volatility` จะคำนวณแยกตาม horizon ในตัวสร้าง timeframe

ทุก feature ที่สร้างยังติดสถานะ `PIT_CONSERVATIVE` ไม่ใช่ `PIT_VERIFIED` และ
ต้องผ่าน fold-safe selection ก่อนนำไปอ้างผล OOS

## Macro enrichment ที่สร้างแล้ว

สคริปต์ `src/quant/data/pipeline/macro_enrichment.py` ดึงเฉพาะ FRED public CSV
ที่ยังไม่มีใน raw inventory (`DGS10`, `DFEDTARU`, `DFEDTARL`) และทำความสะอาด
ร่วมกับ `DFF`, `DFII10`, `CPIAUCSL` โดยไม่ interpolate หรือแก้ค่า source-null
ไฟล์ raw ที่เพิ่มจะถูกเก็บแยกใน `src/quant/data/raw/macro_enrichment/` เพื่อไม่
รบกวน strict inventory ของ baseline clean pipeline; การสร้างและ align macro
features อยู่ใน `src/quant/features/fred.py`

ผลลัพธ์:

- `cleaned_macro_enrichment.csv`: native observations พร้อม `source_obs_date`,
  `value_status` และ `availability_status`
- `macro_specific_features.csv`: one row per gold session; feature count depends
  on the generated macro candidate set
- `macro_model_ready_conservative.csv`: complete-case rows after the current
  candidate set's warm-up periods; row count is recorded in the handoff manifest
- `h1_feature.csv`, `h5_feature.csv`, `h20_feature.csv`: รวม macro features
  ที่ prefix `macro_` เข้าไปกับ feature เดิมแล้ว พร้อม source-date และ
  availability metadata ของ macro source
- `h1_feature_model_ready.csv`, `h5_feature_model_ready.csv`,
  `h20_feature_model_ready.csv`: complete-case exports สำหรับ train โดย
  ตัดเฉพาะ rows ที่มีค่าใน training columns ไม่ครบ
- `macro_model_ready_train.csv` และ `h1_feature_train.csv`,
  `h5_feature_train.csv`, `h20_feature_train.csv`: train matrices ที่ตัด
  status/provenance columns ออกจาก input แล้ว เหลือเฉพาะ key และ feature values
- ไฟล์ `h*_feature_train.csv` ถูกคัดด้วย EDA gate: coverage อย่างน้อย 80%,
  numeric/finite/non-constant และ `abs(Spearman rho) >= 0.02` กับ target
  ของ horizon นั้น ๆ; feature ที่ไม่ผ่านถูกตัดออกจาก train matrix
- ก่อนประเมินผลจริง ให้ใช้ `prepare_modeling_data.py` สร้าง
  `h1/h5/h20_modeling_manifest.json` และ `h*_feature_fold_safe_train.csv`
  ซึ่งคัด correlation ภายใน training fold เท่านั้น พร้อม purge และ embargo
  ไม่ควรใช้ full-sample `h*_feature_train.csv` เป็นผล OOS สุดท้าย
- `macro_modeling_handoff.json`: manifest สำหรับทีม modeling ระบุ feature,
  warm-up rows, blockers และสถานะ readiness
- ใน feature CSV มี metadata `row_status`, `warmup_features`,
  `warmup_feature_count` และ `source_missing_feature_count` เพื่อแยก
  warm-up จาก missing source อย่างชัดเจน
- ฟีเจอร์ที่สร้าง ได้แก่ `yield_curve_breakeven_10y`, `term_policy_spread`,
  `fed_target_mid`, `fed_target_width`, `fed_target_gap`, `cpi_yoy`,
  `cpi_mom`, `real_policy_rate_ex_post`, rolling real-yield z-score และ
  horizon changes สำหรับ `h=1`, `h=5`, `h=20`

การ align ใช้ lag 1 วันสำหรับ daily series และ lag 2 เดือนสำหรับ CPI จึงมีสถานะ
`PIT_CONSERVATIVE` และพร้อมใช้เป็น training candidate แบบ conservative เท่านั้น
ยังไม่ใช่ `PIT_VERIFIED` เพราะ FRED public observation CSV ไม่มี intraday
publication timestamp และ first-release vintage หลักฐานสำหรับทุก observation
ฟีเจอร์ `policy_surprise`, `cpi_surprise` และ event-time features จึงยังถูก block
จนกว่าจะมี expectation และ release-clock source ที่ตรวจสอบได้

`row_status=READY` หมายถึง feature ที่สร้างแล้วไม่มีค่า warm-up หาย,
`row_status=WARMUP` หมายถึงค่าหายเฉพาะเพราะ rolling/lag window ยังไม่ครบ
และไม่ใช่ missing source, ส่วน `row_status=SOURCE_MISSING` ใช้เมื่อ source
ที่ align แล้วไม่มีค่า ทีม modeling ควรใช้ `row_status` และเลือก feature subset
ก่อนตัดแถว ไม่ควรใช้ `fillna` แบบ global

ไฟล์ `macro_model_ready_conservative.csv` เป็นไฟล์ที่ส่งให้ทีม modeling
เริ่มทดลองได้ทันที แต่สถานะยังเป็น `READY_FOR_MODELING_CONSERVATIVE_ONLY`
ไม่ใช่ `VERIFIED_PIT_TRAINABLE` โดย manifest จะ block การ promote จนกว่า
release/vintage evidence จะผ่าน gate ครบ

`PIT_VERIFIED` จะเลื่อนสถานะได้ต่อเมื่อมีหลักฐานครบต่อ observation ได้แก่
`published_at`, `available_at`, vintage/revision identity, source identity,
revision policy และ evidence artifact ที่ตรวจสอบ hash ได้ จากนั้นต้องรัน
`pit_contract`, row-level availability audit และ feature readiness gate ให้ผ่าน
ก่อนสร้าง dataset classification `VERIFIED_PIT_TRAINABLE`; ห้ามเปลี่ยน status
ด้วยการแก้ manifest หรือใช้ observation date แทนเวลาประกาศ

## Source fields ที่ใช้ร่วมกัน

| Field | สูตร/ที่มา | Source | สถานะ |
|---|---|---|---|
| `trade_date` | วันที่ของ gold session | `quant_daily_features.trade_date` | key |
| `gold_close` | ค่าปิดทอง | `quant_daily_features.gold_close` | feature |
| `silver_close` | ค่าปิดเงิน | `quant_daily_features.silver_close` | feature |
| `sp500_close` | ค่าปิด S&P 500 | `quant_daily_features.sp500_close` | feature |
| `vix_close` | ค่า VIX | `quant_daily_features.vix_close` | feature |
| `dxy_close` | ค่า DXY | `quant_daily_features.dxy_close` | feature |
| `fed_funds_rate` | ค่า Fed Funds rate ที่ align แล้ว | `quant_daily_features.fed_funds_rate` | feature |
| `real_yield_10y` | ค่า 10Y real yield ที่ align แล้ว | `quant_daily_features.real_yield_10y` | feature |
| `cpi` | ค่า CPI ที่ align แล้ว | `quant_daily_features.cpi` | feature |
| `gold_return_1d` | ค่า return ที่ pipeline คำนวณไว้ | `quant_daily_features.gold_return_1d` | feature |
| `sp500_return_1d` | ค่า return ที่ pipeline คำนวณไว้ | `quant_daily_features.sp500_return_1d` | feature |
| `gold_open` | ราคาเปิด XAUUSD | `cleaned_market_prices.open`, `symbol=XAUUSD` | feature |
| `gold_high` | ราคาสูงสุด XAUUSD | `cleaned_market_prices.high`, `symbol=XAUUSD` | feature |
| `gold_low` | ราคาต่ำสุด XAUUSD | `cleaned_market_prices.low`, `symbol=XAUUSD` | feature |
| `gold_volume` | volume ที่ source รายงาน | `cleaned_market_prices.volume`, `symbol=XAUUSD` | feature, ตรวจหน่วยก่อนใช้ |
| `gold_ohlc_valid_source` | flag ความถูกต้องของ OHLC | `cleaned_market_prices.ohlc_valid` | audit-only |
| `source_report_date` | report COT ก่อนหน้าที่นำมาใช้ | `cleaned_cot_positioning.report_date` หลัง lag 1 report | audit-only |
| `cot_net_speculative_position` | net speculative position ของ report ก่อนหน้า | `cleaned_cot_positioning.net_speculative_position` หลัง lag | feature |
| `cot_open_interest` | open interest ของ report ก่อนหน้า | `cleaned_cot_positioning.open_interest` หลัง lag | feature |
| `cot_age_days` | `trade_date - source_report_date` | คำนวณจากสอง field ข้างต้น | audit/availability |

## Feature ที่คำนวณร่วมกันทุก timeframe

Daily cross-market returns and indicators are first computed on each source's
native observation dates, then aligned backward to the Gold timeline. The
latest prior or same-label observation may be carried for at most three
calendar days; older gaps remain missing. The modeling matrix applies its
one-Gold-observation feature lag afterward. This is causal by date order but
does not prove provider publication or bar-close availability.

| Feature | สูตร | ใช้ source | ความหมาย |
|---|---|---|---|
| `gold_log_return` | `ln(C_t / C_{t-1})` | `gold_close` | ผลตอบแทน log ของทอง |
| `gold_range_pct` | `(gold_high_t - gold_low_t) / C_t` | `gold_high`, `gold_low`, `gold_close` | intraday range เทียบราคา |
| `gold_log_range` | `ln(gold_high_t / gold_low_t)` | `gold_high`, `gold_low` | log range |
| `gold_volume_log1p` | `ln(1 + max(gold_volume_t, 0))` | `gold_volume` | ลด scale ของ volume |
| `gold_silver_ratio` | `gold_close_t / silver_close_t` | `gold_close`, `silver_close` | relative precious-metal price |
| `gold_dxy_return_spread` | `r_t - ln(dxy_close_t / dxy_close_{t-1})` | gold/DXY close | return ทองเทียบ DXY |
| `gold_sp500_return_spread` | `r_t - ln(sp500_close_t / sp500_close_{t-1})` | gold/S&P close | return ทองเทียบ equity |
| `vix_change` | `vix_close_t - vix_close_{t-1}` | `vix_close` | การเปลี่ยนแปลงความกลัวตลาด |
| `cot_net_oi_ratio` | `cot_net_speculative_position / cot_open_interest` | COT fields | positioning normalized ด้วย OI |

## `h1_feature.csv`

### Horizon-specific features

| Feature | สูตร | Source | ความหมาย |
|---|---|---|---|
| `gold_return_lag_1` | `r_{t-1}` | `gold_log_return` | return ก่อนหน้า 1 observation |
| `gold_momentum_1` | `sum(r_i, i=t..t)` = `r_t` | `gold_log_return` | momentum ระยะ 1 |
| `gold_volatility_1` | `abs(r_t)` | `gold_log_return` | realized move magnitude; ไม่ใช่ sample std |
| `gold_range_mean_1` | `gold_range_pct_t` | `gold_range_pct` | range ปัจจุบัน |
| `dxy_return_1` | `ln(dxy_close_t / dxy_close_{t-1})` | `dxy_close` | DXY return ระยะ 1 |
| `sp500_return_1` | `ln(sp500_close_t / sp500_close_{t-1})` | `sp500_close` | S&P return ระยะ 1 |
| `vix_change_1` | `vix_close_t - vix_close_{t-1}` | `vix_close` | VIX change ระยะ 1 |
| `real_yield_change_1` | `real_yield_10y_t - real_yield_10y_{t-1}` | `real_yield_10y` | real yield change ระยะ 1 |
| `fed_funds_change_1` | `fed_funds_rate_t - fed_funds_rate_{t-1}` | `fed_funds_rate` | policy rate change ระยะ 1 |

### หมายเหตุ h1

`gold_momentum_1` กับ `gold_log_return` มีสูตรเดียวกัน และ
`gold_range_mean_1` กับ `gold_range_pct` เป็นข้อมูลเดียวกันเชิงคณิตศาสตร์
จึงควรเก็บไว้ใน candidate ได้ แต่ไม่ควรส่งทั้งคู่เข้า linear model โดยไม่ตรวจ
redundancy

## `h5_feature.csv`

### Horizon-specific features

| Feature | สูตร | Source | ความหมาย |
|---|---|---|---|
| `gold_return_lag_5` | `r_{t-5}` | `gold_log_return` | return เมื่อ 5 observations ก่อน |
| `gold_momentum_5` | `sum(r_i, i=t-4..t)` | `gold_log_return` | cumulative momentum 5 |
| `gold_volatility_5` | `std(r_{t-4},...,r_t)` | `gold_log_return` | rolling volatility 5 |
| `gold_range_mean_5` | `mean(range_{t-4},...,range_t)` | `gold_range_pct` | average range 5 |
| `dxy_return_5` | `ln(dxy_close_t / dxy_close_{t-5})` | `dxy_close` | DXY return 5 |
| `sp500_return_5` | `ln(sp500_close_t / sp500_close_{t-5})` | `sp500_close` | S&P return 5 |
| `vix_change_5` | `vix_close_t - vix_close_{t-5}` | `vix_close` | VIX change 5 |
| `real_yield_change_5` | `real_yield_10y_t - real_yield_10y_{t-5}` | `real_yield_10y` | real yield change 5 |
| `fed_funds_change_5` | `fed_funds_rate_t - fed_funds_rate_{t-5}` | `fed_funds_rate` | policy rate change 5 |
| `gold_drawdown_5` | `C_t / max(C_{t-4}..C_t) - 1` | `gold_close` | distance จาก high ใน window 5 |

## `h20_feature.csv`

### Horizon-specific features

| Feature | สูตร | Source | ความหมาย |
|---|---|---|---|
| `gold_return_lag_20` | `r_{t-20}` | `gold_log_return` | return เมื่อ 20 observations ก่อน |
| `gold_momentum_20` | `sum(r_i, i=t-19..t)` | `gold_log_return` | cumulative momentum 20 |
| `gold_volatility_20` | `std(r_{t-19},...,r_t)` | `gold_log_return` | rolling volatility 20 |
| `gold_range_mean_20` | `mean(range_{t-19},...,range_t)` | `gold_range_pct` | average range 20 |
| `dxy_return_20` | `ln(dxy_close_t / dxy_close_{t-20})` | `dxy_close` | DXY return 20 |
| `sp500_return_20` | `ln(sp500_close_t / sp500_close_{t-20})` | `sp500_close` | S&P return 20 |
| `vix_change_20` | `vix_close_t - vix_close_{t-20}` | `vix_close` | VIX change 20 |
| `real_yield_change_20` | `real_yield_10y_t - real_yield_10y_{t-20}` | `real_yield_10y` | real yield change 20 |
| `fed_funds_change_20` | `fed_funds_rate_t - fed_funds_rate_{t-20}` | `fed_funds_rate` | policy rate change 20 |
| `gold_drawdown_20` | `C_t / max(C_{t-19}..C_t) - 1` | `gold_close` | distance จาก high ใน window 20 |

## สถานะไฟล์และการคัดแยก

- `h*_feature.csv` เก็บ candidate features เต็ม
- `h*_feature_selected.csv` เก็บ feature ที่ผ่าน descriptive `abs(Spearman rho) >= 0.05`
- `timeframe_features_all.csv` รวม candidate ทุก horizon เป็นไฟล์เดียว
- `timeframe_features_model_ready.csv` เก็บตัวที่ผ่าน quality gate ต่ำ
  (`abs(rho) >= 0.02`, coverage อย่างน้อย 80%, ไม่ใช่ metadata และไม่ constant)
- `timeframe_feature_review.csv` เก็บ feature ที่ยังไม่ถูกทิ้ง เช่น low-signal
- `timeframe_feature_rejected.csv` เก็บเฉพาะ hard invalid เช่น constant

การไม่ผ่าน correlation cutoff ไม่ได้แปลว่าสูตรผิดหรือ feature เป็น garbage
การตัดสินใจใช้จริงต้องดู leakage, availability, redundancy, stability และ
walk-forward performance แยกตาม timeframe
