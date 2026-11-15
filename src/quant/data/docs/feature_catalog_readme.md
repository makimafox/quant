# Cleaned Data Feature Catalog

เอกสารนี้เป็น **candidate feature catalog** สำหรับงานวิจัย Quant จากข้อมูลทั้ง 4 ไฟล์ใน
`src/quant/data/cleaned/` เท่านั้น ยังไม่ได้แปลว่า feature ใดมี predictive power
หรือมี correlation สูงกับทองคำ

## ข้อมูลที่ใช้ได้จริง

| ตาราง | คีย์เวลา | ข้อมูลที่พบ |
|---|---|---|
| `cleaned_market_prices.csv` | `trade_date` + `symbol` | `XAUUSD`, `XAGUSD`, `^GSPC`, `^VIX`, `DX-Y.NYB` และ OHLCV/status |
| `cleaned_macro_indicators.csv` | `obs_date` + `series_id` | `CPIAUCSL`, `DFF`, `DFII10` และ `value_status` |
| `cleaned_cot_positioning.csv` | `report_date` + `commodity` | GOLD COT, positions และ open interest รายสัปดาห์ |
| `quant_daily_features.csv` | `trade_date` | daily gold-session table ที่ align ราคาและ macro ไว้แล้ว พร้อม availability metadata |

`ingested_at` เป็น metadata ของการดึงข้อมูล ไม่ใช่ market feature
`cleaned_macro_indicators.csv` มี source-missing `value` ได้ตาม policy; ห้ามเติมเป็น
ศูนย์โดยอัตโนมัติ

## 0. Features ที่ pipeline สร้างไว้แล้ว

`quant_daily_features.csv` มี feature ที่คำนวณและ align ไว้แล้ว จึงใช้เป็น baseline
ได้โดยไม่ต้องสร้างซ้ำ:

- `gold_close`, `silver_close`, `sp500_close`, `vix_close`, `dxy_close`
- `fed_funds_rate`, `real_yield_10y`, `cpi`
- `gold_return_1d`, `sp500_return_1d`
- `*_obs_date`, `*_age_days`, `*_is_carried`, `*_availability_status`
- `gold_volume_status`, `gold_ohlc_valid`, `market_availability_status`,
  `outlier_review_status`, `feature_status`
- `cpi_skipped_null_period`, `cpi_observation_month_lag`

คอลัมน์ `*_age_days`, carry และ availability เป็น provenance/quality features
ควรเก็บไว้ตรวจข้อมูลเสมอ แต่ต้องตัดสินใจก่อนว่าจะอนุญาตให้โมเดลใช้เป็นตัวแปร
ทำนายหรือใช้เฉพาะ audit

## 1. Features จากราคาและตลาด

คำนวณแยกตาม `symbol` ก่อน แล้วจึงค่อย align เข้ากับ gold observation

### 1.1 Price และ return

- `close`, `open`, `high`, `low`, `adj_close`
- Simple return: `close[t] / close[t-1] - 1`
- Log return: `log(close[t] / close[t-1])`
- Lagged returns: `return[t-1]`, `return[t-2]`, ... ตาม lookback ที่กำหนด
- Cumulative return: `close[t] / close[t-k] - 1`
- Momentum: cumulative log/simple return ในหน้าต่าง `k`
- Price distance: `close[t] / rolling_mean(close, k) - 1`
- Trend slope หรือ rolling linear-regression slope ของ `log(close)` ในหน้าต่าง `k`

ไม่ใช้ `adj_close` ซ้ำกับ `close` โดยไม่ตรวจว่ามีความหมายต่างกันจริง

### 1.2 Intraday range จาก OHLC

- High-low range: `(high - low) / close`
- Log range: `log(high / low)`
- Open-close return: `close / open - 1`
- Body size: `abs(close - open) / open`
- Upper/lower wick และ wick ratio
- Parkinson variance: `log(high / low)^2 / (4 * log(2))`
- Garman-Klass variance จาก `open`, `high`, `low`, `close`
- Rogers-Satchell variance จาก `open`, `high`, `low`, `close`
- Rolling mean/median/std ของ range และ OHLC estimators

ใช้เฉพาะแถวที่ `price_status` และ `ohlc_valid` ผ่านตาม policy; ห้ามแก้ OHLC
เพื่อให้สูตรคำนวณผ่านโดยไม่มี audit

### 1.3 Volatility และ risk state

- Rolling standard deviation ของ log return
- Rolling variance และ realized variance จาก squared log return
- EWMA variance/volatility
- Absolute-return volatility: rolling mean ของ `abs(log return)`
- Downside/upside volatility แยกกัน
- Rolling skewness และ excess kurtosis ของ return
- Maximum drawdown จาก running peak
- Distance from rolling high/low
- Volatility-of-volatility: dispersion ของ rolling volatility
- Volatility regime flags จาก quantile หรือ threshold ที่กำหนดใน training data

ห้าม annualize โดยสมมติจำนวนวัน หาก observation clock ของ source ยังไม่ได้รับรอง

### 1.4 Volume และคุณภาพแถว

- `volume`, `log1p(volume)`
- Volume change และ volume z-score
- Price-volume features เช่น return คูณ volume z-score
- `ohlc_valid`, `price_status`, `volume_status` เป็น quality flags สำหรับ audit

Volume ของแต่ละ provider อาจมีความหมายไม่เหมือนกัน จึงไม่ควรเปรียบเทียบข้าม
สินทรัพย์โดยตรงโดยไม่ตรวจหน่วยก่อน

## 2. Cross-asset features ที่คำนวณได้

สร้างโดย align ตาม gold `trade_date` และเก็บ source date/age ของค่าที่นำมาใช้

- Gold-silver ratio: `XAUUSD_close / XAGUSD_close`
- Gold-silver spread: `log(XAUUSD_close) - log(XAGUSD_close)`
- Gold-DXY relative return และ return spread
- Gold-S&P 500 relative return และ return spread
- Gold-VIX level, change และ return
- Cross-asset rolling correlation/covariance ของ gold กับ silver, DXY,
  S&P 500 และ VIX
- Rolling beta ของ gold ต่อ DXY, S&P 500 และ VIX
- Cross-asset dispersion: std/mean absolute deviation ของ returns
- Lead-lag features: lagged return/volatility ของสินทรัพย์อื่น
- Risk-on/risk-off composite จาก standardized returns ของ S&P 500, VIX และ DXY
- Relative momentum และ relative volatility ของ gold เทียบกับ silver หรือ S&P 500

Feature เหล่านี้เป็น candidate เชิงกลไก ไม่ใช่การยืนยันว่า correlation เป็นบวก
หรือลบ

## 3. Macro features จาก FRED

ข้อมูลใน cleaned table มี `CPIAUCSL`, `DFF`, `DFII10`

### 3.1 Level และ change

- Raw level ของแต่ละ series
- First difference: `value[t] - value[t-k]`
- Percentage change หรือ log change เมื่อค่าบวกและเหมาะสม
- Rolling mean/std/min/max/range
- Rolling z-score ที่ fit จากข้อมูล training เท่านั้น
- Shock flags จาก quantile หรือ threshold ที่ pre-specify

### 3.2 อัตราดอกเบี้ยและ real-yield relations

- `DFF` level/change/rolling change
- `DFII10` level/change/rolling change
- Nominal-policy minus real-yield spread: `DFF - DFII10`
- Change in `DFF - DFII10`
- Distance ของ real yield จาก rolling mean
- Joint regime flags เช่น real yield rising/falling และ policy rate rising/falling

ผลต่างของอัตราเหล่านี้ยังอยู่ในหน่วย percentage points ไม่ใช่ผลตอบแทนของทองคำ

### 3.3 Inflation features จาก CPI

- CPI level
- Month-over-month inflation: `CPI[t] / CPI[t-1] - 1`
- Year-over-year inflation: `CPI[t] / CPI[t-12] - 1`
- Change/acceleration ของ inflation
- Rolling inflation mean/std
- CPI surprise proxy ทำได้เฉพาะเมื่อมี expected/previous-release data ที่ถูกต้อง;
  จาก cleaned files ปัจจุบันยังไม่มี consensus forecast จึงไม่สร้าง surprise จริง

## 4. COT positioning features

ใช้ `report_date` เป็น observation label และต้อง lag ตามเวลาที่รายงานเผยแพร่จริง
ก่อนนำไปใช้พยากรณ์

### 4.1 Position levels และ balances

- `open_interest`
- `net_speculative_position`
- `noncomm_long - noncomm_short`
- `comm_long - comm_short`
- `reportable_long - reportable_short`
- `nonreportable_long - nonreportable_short`
- Total long/short แยกตามกลุ่ม
- Long/short ratio เมื่อ denominator เป็นบวก

### 4.2 Normalized positioning

- Net speculative position / open interest
- Long, short และ spread / open interest
- Non-commercial share ของ open interest
- Reportable/non-reportable share
- Percentile rank และ rolling z-score ของ positioning
- Extreme positioning flags จาก training-period quantiles

### 4.3 Position changes และ flow

- Weekly change ของทุก position และ open interest
- Multi-week change และ rate of change
- Change in net speculative position
- Change in net position / change in open interest
- Positioning momentum และ reversal flags
- Rolling mean/std ของ positioning change

ห้ามตีความ contract counts เป็น ounces, USD หรือจำนวนผู้ลงทุน และห้ามเติม null
เป็นศูนย์โดยไม่มี policy รองรับ

## 5. การแบ่ง feature ตาม timeframe

ในโค้ดปัจจุบัน timeframe หมายถึงจำนวน native observations:

| Target horizon | ความหมายเชิงงานวิจัย | Feature emphasis |
|---|---|---|
| `h=1` | การเปลี่ยนแปลงของ gold ใน observation ถัดไป | market state ปัจจุบัน, shock, range และ lag สั้น |
| `h=5` | การเปลี่ยนแปลงสะสมใน 5 observations ถัดไป | short swing momentum, volatility และ cross-asset regime |
| `h=20` | การเปลี่ยนแปลงสะสมใน 20 observations ถัดไป | medium-horizon trend, macro state และ positioning |

ไม่ควรแปลงเป็นจำนวนวันตามปฏิทินโดยอัตโนมัติ เพราะวันหยุดและ session gap
ยังไม่ได้รับรองเป็นเวลาการซื้อขายที่เท่ากัน

### 5.1 `h=1` — short horizon

Candidate หลัก:

- Gold lagged log return: `1`, `2`, `3`, `5` observations
- Current/lagged OHLC range, body, wick และ Parkinson/Garman-Klass/Rogers-Satchell
- Rolling volatility/variance ขนาด `5` และ `20`
- Absolute return, downside/upside volatility และ recent shock flags
- Gold volume change/volume z-score เมื่อหน่วย volume ผ่านการตรวจสอบ
- Same-day และ lagged return ของ silver, DXY, S&P 500 และ VIX
- Gold/silver ratio และการเปลี่ยนแปลงของ ratio
- `DFF`, `DFII10` levels และ recent changes หาก availability ก่อน decision time ถูกยืนยัน
- COT ล่าสุดที่ถูก lag ตาม release availability; ใช้เป็น slow-state feature ไม่ใช่ข้อมูล
  ของวันเดียวกันโดยอัตโนมัติ

เหมาะกับ target `forward_log_return_h1` และ target volatility/variance `h1`
แต่ต้องระวัง noise และ sensitivity ต่อ bar construction

### 5.2 `h=5` — short swing horizon

Candidate หลัก:

- Cumulative return/momentum ใน `5`, `10` และ `20` observations
- Rolling volatility/variance ใน `5` และ `20` observations
- Rolling skewness/kurtosis และ volatility-of-volatility
- Distance จาก rolling mean/high/low และ drawdown
- Cross-asset relative return, rolling beta และ rolling covariance ใน `5`/`20`
- Gold/silver spread และ relative momentum
- DXY, S&P 500 และ VIX changes ใน `1`, `5` และ `20` observations
- Changes และ spreads ของ `DFF` กับ `DFII10`
- CPI inflation features ที่ถูก carry ตาม maximum age และ availability policy
- COT weekly net-position/open-interest change และ rolling state ใน `2`-`4` reports

เหมาะกับ target สะสม `forward_log_return_h5`, `forward_realized_volatility_h5`
และ `forward_realized_variance_h5`

### 5.3 `h=20` — medium horizon

Candidate หลัก:

- Momentum/cumulative return ใน `20`, `60` และ `120` observations
- Rolling volatility/variance ใน `20`, `60` และ `252` observations
- Trend slope ของ log price และ distance จาก rolling high/low
- Drawdown, recovery และ volatility regime
- Rolling cross-asset correlation/beta ใน `20` และ `60` observations
- Gold/silver ratio trend และ relative volatility
- DXY/S&P 500/VIX medium-term returns และ risk-on/risk-off regime
- `DFF` และ `DFII10` level, 20/60-observation change และ `DFF - DFII10`
- CPI month-over-month/year-over-year inflation และ inflation acceleration
- COT net positioning/open-interest ratio, percentile และ changes ใน `4`, `8`
  และ `12` reports

เหมาะกับ target สะสม `forward_log_return_h20`, `forward_realized_volatility_h20`
และ `forward_realized_variance_h20`

### 5.4 กฎการใช้ร่วมกัน

- Feature เดียวกันสามารถใช้ได้หลาย horizon แต่ต้องสร้างจากข้อมูลถึง origin `t`
  เท่านั้น
- ค่า `k` เป็นจำนวน observations ไม่ใช่จำนวนวันปฏิทิน
- ควรประเมิน feature set แยกตาม horizon; ห้ามนำผลของ `h=1` ไปสรุปแทน `h=5`
  หรือ `h=20`
- COT และ CPI เป็นข้อมูลความถี่ต่ำ จึงควรเก็บ source date/age และใช้ lag ที่
  conservative กว่าตลาดรายวัน
- ชุด feature ที่จะใช้จริงต้องกำหนดล่วงหน้าใน protocol ก่อนดูผลทดสอบ

## 6. รายงานการตรวจสอบและไฟล์ที่สร้าง

ตรวจสอบกับ cleaned schema จริงแล้ว:

- ทุก feature ในไฟล์ใหม่มาจากคอลัมน์ที่มีอยู่ใน cleaned CSV หรือเป็นสูตร
  deterministic จากคอลัมน์เหล่านั้น
- `quant_daily_features.csv` เป็นฐาน daily gold-session ที่ align market/macro แล้ว;
  OHLC/volume ของ XAUUSD มาจาก `cleaned_market_prices.csv` และ positioning มาจาก
  `cleaned_cot_positioning.csv` โดยใช้รายงานก่อนหน้า
- `cleaned_macro_indicators.csv` และ symbols/series ที่คาดหวังถูกตรวจเป็น input
  contract ทุกครั้งที่รัน builder; ค่า macro ที่ align แล้วใช้จาก daily cleaned table
- ไม่พบการใช้ข้อมูลภายนอก และไม่มี forward target, `label_end` หรือคอลัมน์ที่อ่าน
  จาก `t+1` เป็นต้นไปใน output

ไฟล์ที่สร้างใน [cleaned/](D:/Coding/Ai/quant/src/quant/data/cleaned/):

| ไฟล์ | Horizon | แถว | คอลัมน์ | ใช้หลัก ๆ |
|---|---:|---:|---:|---|
| `h1_feature.csv` | 1 observation | 2,528 | 40 | lag สั้น, range, volatility, market change |
| `h5_feature.csv` | 5 observations | 2,528 | 40 | momentum/volatility 5 observations และ cross-asset change |
| `h20_feature.csv` | 20 observations | 2,528 | 40 | medium momentum/volatility, rates และ positioning |

ตัวอย่าง feature ใหม่ที่อ่านง่าย:

- `gold_range_pct` — ความกว้าง high-low เทียบกับ close
- `gold_log_return` — log return ของ gold จาก close ปัจจุบันกับ observation ก่อนหน้า
- `gold_volatility_5` / `gold_volatility_20` — rolling standard deviation ของ gold
- `gold_silver_ratio` — ราคาทองหารด้วยราคาเงิน
- `gold_dxy_return_spread` — gold log return ลบ DXY log return
- `cot_net_oi_ratio` — net speculative position หารด้วย open interest
- `gold_momentum_5` / `gold_momentum_20` — ผลรวม log return ย้อนหลังตาม horizon

ค่าว่างที่พบใน output เป็น warm-up ของ lag/rolling หรือช่วงที่ source feature
ยังไม่มีค่า ไม่ได้ถูกเติมด้วยศูนย์หรือค่าจากอนาคต การสร้างซ้ำใช้:

```text
PYTHONPATH=src python src/quant/eda/build_timeframe_features.py
```

ไฟล์เหล่านี้เป็น feature candidates สำหรับ research เท่านั้น ยังไม่ได้แสดงว่า
feature ใดมี predictive power หรือเหมาะกับการเทรดจริง

## 7. EDA correlation screening

เพื่อให้เห็น feature ที่มีความสัมพันธ์กับ target ไม่น้อยเกินไป ได้ทำ
descriptive screening จาก cleaned/EDA sample ทั้งชุดด้วย:

- Target: `forward_log_return_h{1,5,20}` ที่คำนวณจาก `gold_close[t+h]`
- วิธีวัด: Spearman correlation แบบ pairwise หลังตัดค่าว่าง
- เกณฑ์: `abs(rho) >= 0.05`
- ไม่รวม price-level/raw metadata บางกลุ่มใน screening เพื่อไม่ให้ความสัมพันธ์
  ของระดับราคาแทนที่ signal ของ return โดยตรง

ผลที่ผ่านเกณฑ์:

| Horizon | จำนวน candidate ที่ตรวจ | จำนวนที่ผ่าน | Feature ที่ผ่านแบบย่อ |
|---|---:|---:|---|
| `h=1` | 25 | 2 | `cot_net_oi_ratio`, `dxy_return_1` |
| `h=5` | 26 | 6 | `gold_silver_ratio`, `cpi`, `cot_net_oi_ratio`, `real_yield_10y`, `cot_net_speculative_position`, `fed_funds_rate` |
| `h=20` | 26 | 11 | `gold_silver_ratio`, `real_yield_10y`, `fed_funds_rate`, `cpi`, `cot_net_oi_ratio`, `cot_net_speculative_position`, `dxy_return_20`, `sp500_return_20`, `fed_funds_change_20`, `vix_change_20`, `cot_open_interest` |

ไฟล์ผลลัพธ์:

- `h1_feature_selected.csv`
- `h5_feature_selected.csv`
- `h20_feature_selected.csv`
- `timeframe_feature_correlation_report.csv`

ไฟล์ `h*_feature.csv` เดิมยังเก็บ candidate เต็ม ส่วน `h*_feature_selected.csv`
เก็บเฉพาะ feature ที่ผ่านเกณฑ์ `0.05` เพื่อให้เปรียบเทียบได้ ไม่ได้ลบ candidate
ออกจาก cleaned data

สำหรับ `h=1` การผ่านเพียง 2 ตัวไม่ได้ทำให้ candidate ที่เหลือเป็น garbage:
`cot_net_speculative_position` (`|rho|=.048`), `cpi` (`.047`),
`gold_silver_ratio` (`.047`) และ `gold_dxy_return_spread` (`.046`) อยู่ใกล้
เกณฑ์มากและยังเป็น candidate ที่มีความหมายเชิงข้อมูล เพียงไม่ผ่าน cutoff ที่
เลือกไว้ ส่วน `gold_volatility_1` ถูกนิยามเป็น `abs(log return)` เพราะ standard
deviation จาก observation เดียวคำนวณไม่ได้

หมายเหตุสำคัญ: การใช้ทั้ง sample เพื่อคัดเลือกตามที่กำหนดเป็น **descriptive EDA
screening** และทำให้ค่า correlation ที่รายงานเป็นผลจาก sample เดียวกันกับการ
คัดเลือก จึงห้ามนำไปเรียกว่า out-of-sample evidence หรือ causal relationship
โดยเฉพาะ feature ที่เป็นระดับ เช่น `cpi`, `fed_funds_rate` และ `gold_silver_ratio`

รันซ้ำได้ด้วย:

```text
PYTHONPATH=src python src/quant/eda/build_timeframe_features.py
PYTHONPATH=src python src/quant/eda/screen_timeframe_features.py
```

## 8. Target-aligned feature rules

ก่อนสร้าง feature matrix:

1. เรียงข้อมูลตาม observation time และใช้ gold sessions เป็นแกนหลัก
2. ใช้เฉพาะข้อมูลที่มีอยู่ ณ decision time (`t`) และ lag low-frequency data ตาม
   availability ที่ตรวจสอบได้
3. rolling/standardization/quantile ต้อง fit จาก training fold เท่านั้น
4. ห้ามใช้ค่า `t+1` เป็นต้นไปใน feature ของ origin `t`
5. เก็บ `source_obs_date`, age และ carry flag เมื่อใช้ as-of alignment
6. ไม่ forward-fill ราคาโดยอัตโนมัติ; การ carry macro/COT ต้องมี maximum age ที่
   กำหนดล่วงหน้า
7. feature ที่เป็น target transform เช่น forward return หรือ forward variance
   อยู่ใน target layer ไม่ใช่ feature layer

## สถานะ

รายการนี้เป็น feature catalog และผล descriptive screening จาก cleaned data
พร้อม scripts สำหรับสร้าง candidate, screen และ audit แล้ว แต่ยังไม่มีการ
รับรอง feature importance, out-of-sample performance หรือความพร้อมใช้งานจริง
สำหรับคู่มือเริ่มต้นและคำสั่งรัน ให้ดู [FEATURE_HANDOFF.md](FEATURE_HANDOFF.md)
