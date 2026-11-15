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
