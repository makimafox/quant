# Feature Handoff

เอกสารนี้เป็นจุดเริ่มต้นสำหรับผู้ที่จะทำงานต่อกับ feature ของ gold forecasting
บน branch `feature`

## รันแบบสั้นจาก repository root

ต้องใช้ Python `>=3.13` และมี `pandas`, `numpy`:

```powershell
# ถ้ายังไม่มี environment/dependencies
python -m pip install -e .

$env:PYTHONPATH = "src"
python src\quant\eda\build_timeframe_features.py
python src\quant\eda\screen_timeframe_features.py
python src\quant\eda\audit_timeframe_features.py
```

ลำดับมีความสำคัญ:

1. `build_timeframe_features.py` สร้าง candidate features จาก cleaned data
2. `screen_timeframe_features.py` ทำ descriptive Spearman report ที่ cutoff
   `abs(rho) >= 0.05`
3. `audit_timeframe_features.py` ตรวจ coverage/constant/structural leakage และ
   รวมไฟล์ feature

## Input ที่ใช้จริง

สคริปต์อ่านจาก `src/quant/data/cleaned/`:

- `quant_daily_features.csv` — daily gold-session base ที่ align market/macro แล้ว
- `cleaned_market_prices.csv` — XAUUSD OHLC/volume ที่ใช้สร้าง range/return
- `cleaned_macro_indicators.csv` — ตรวจ schema/series contract; ค่า macro ที่นำมา
  ใช้ใน output มาจาก daily aligned table
- `cleaned_cot_positioning.csv` — positioning และ open interest; ใช้รายงานก่อนหน้า
  เพื่อหลีกเลี่ยงการใช้ COT label เดียวกันโดยตรง

ไม่มีการเรียก API หรือใช้ข้อมูลนอก cleaned folder

## สิ่งที่นำเสนอทีม Data Scientist

เอกสารและรายงานควรทำให้ทีมตอบคำถามต่อไปนี้ได้สำหรับทุก feature:

1. มาจาก cleaned file และ source column ใด
2. คำนวณด้วยสูตรอะไร และใช้ข้อมูลย้อนหลังถึงเวลา `t` หรือไม่
3. อยู่ใน horizon ใด และใช้ native observations กี่จุด
4. มี coverage, missingness, finite rate และจำนวนค่าที่ไม่ซ้ำเท่าใด
5. ผ่าน structural leakage check หรือไม่ และ source มี PIT availability ยืนยันแล้วหรือยัง
6. ถูกจัดเป็น `KEEP`, `REVIEW`, `KEEP_AUDIT_ONLY` หรือ `DROP_HARD_INVALID` ด้วยเหตุผลใด
7. มี feature ซ้ำหรือใกล้เคียงกับตัวอื่นหรือไม่

`FEATURE_SPECIFICATION.md` เป็นเอกสารอ้างอิงสูตรและ source ราย feature
ส่วน `timeframe_feature_quality_report.csv` เป็นหลักฐานเชิงตัวเลขของ quality gate

## Output สำคัญ

| ไฟล์ | ใช้ทำอะไร |
|---|---|
| `h1_feature.csv`, `h5_feature.csv`, `h20_feature.csv` | candidate features เต็ม แยกตาม horizon |
| `h1_feature_selected.csv`, `h5_feature_selected.csv`, `h20_feature_selected.csv` | ผ่าน descriptive `abs(Spearman rho) >= 0.05` |
| `timeframe_feature_correlation_report.csv` | correlation และจำนวนคู่ข้อมูลของ candidate |
| `timeframe_features_all.csv` | feature candidate ทุก horizon รวมเป็นไฟล์เดียว |
| `timeframe_features_model_ready.csv` | feature ที่ผ่าน quality gate ต่ำ `abs(rho) >= 0.02`, coverage อย่างน้อย 80% และไม่เป็น metadata |
| `timeframe_feature_quality_report.csv` | สถานะ `KEEP`, `REVIEW_*`, `KEEP_AUDIT_ONLY`, `DROP_HARD_INVALID` |
| `timeframe_feature_review.csv` | feature ที่ยังไม่ถูกทิ้ง แต่ควร review |
| `timeframe_feature_rejected.csv` | feature ที่ invalid จริง เช่น constant |

ไฟล์ output อยู่ใน `cleaned/` ซึ่งถูก `.gitignore` ไว้ตาม policy ข้อมูล
สามารถสร้างใหม่ได้เสมอจาก scripts; อย่าแก้ CSV ผลลัพธ์ด้วยมือ

## ตารางตีความ quality report

| ฟิลด์ | ความหมาย |
|---|---|
| `coverage` | สัดส่วนแถวที่ feature ไม่เป็น null |
| `finite_rate` | สัดส่วนค่าที่เป็น finite ในกลุ่มที่ไม่เป็น null |
| `nunique` | จำนวนค่าที่แตกต่างกัน ใช้ตรวจ constant feature |
| `spearman_rho` | ความสัมพันธ์แบบ rank กับ forward target ใน EDA sample |
| `n_target_pairs` | จำนวนคู่ข้อมูล feature-target ที่ใช้คำนวณ correlation |
| `structural_leakage_check` | ตรวจชื่อคอลัมน์อนาคตและ source date ที่ไม่ strict-prior |
| `reason` | เหตุผลที่ได้ status จาก quality audit |

ตัวเลขเหล่านี้ต้องอ่านร่วมกับ chronological split และ walk-forward result
เพราะรายงานปัจจุบันคำนวณจาก full EDA sample

## ความหมายสั้น ๆ ของ feature หลัก

- `gold_log_return` — log return ของทองจาก observation ก่อนหน้า
- `gold_range_pct` — `(high-low)/close`
- `gold_volatility_5`, `gold_volatility_20` — rolling return volatility
- `gold_momentum_5`, `gold_momentum_20` — ผลรวม log return ย้อนหลัง
- `gold_silver_ratio` — ราคาทองเทียบราคาเงิน
- `gold_dxy_return_spread` — gold return ลบ DXY return
- `cot_net_oi_ratio` — net speculative position / open interest
- `real_yield_change_*`, `fed_funds_change_*` — การเปลี่ยนแปลงอัตราดอกเบี้ย

`h=1`, `h=5`, `h=20` คือจำนวน native observations ไม่ใช่จำนวนวันปฏิทิน
และไม่มี forward target อยู่ใน feature output

## Leakage และข้อจำกัด

- rolling/diff/lag ใน builder ใช้ข้อมูลถึง origin `t` เท่านั้น
- `source_report_date` ของ COT ต้องอยู่ก่อน `trade_date`
- quality report ตรวจชื่อคอลัมน์อนาคตและ source date ที่ไม่ strict-prior
- ไม่มี structural forward leakage ที่ผ่านการตรวจใน output ปัจจุบัน
- อย่างไรก็ตาม เวลาเผยแพร่จริงของ macro/COT และ historical vintage ยังไม่ยืนยัน
  ดังนั้น PIT safety ของ source ยังเป็น `UNVERIFIED`
- correlation report ใช้ข้อมูลเต็ม EDA sample เพื่ออธิบายข้อมูล ไม่ใช่หลักฐาน
  out-of-sample หรือ causal evidence

ก่อน train จริง ให้ทำ chronological walk-forward validation, fit scaler/imputer
ภายใน training fold และกำหนด target/embargo/purge ให้ตรงกับ horizon

## Redundancy ที่ต้องตรวจ

- `gold_momentum_1` ซ้ำเชิงสูตรกับ `gold_log_return`
- `gold_range_mean_1` ซ้ำเชิงสูตรกับ `gold_range_pct`
- feature ที่ใช้ source เดียวกันหลาย window อาจมี correlation กันเองสูง

ควรตรวจ correlation ภายใน feature set หรือใช้ feature clustering ก่อนเลือกโมเดล
โดยไม่ตัด candidate เพียงเพราะมีความสัมพันธ์กับ feature อื่น

เอกสาร feature catalog และสูตรทั้งหมดอยู่ที่
[feature_catalog_readme.md](feature_catalog_readme.md)

ตารางสูตรราย feature แยกตาม timeframe อยู่ที่
[FEATURE_SPECIFICATION.md](FEATURE_SPECIFICATION.md)
