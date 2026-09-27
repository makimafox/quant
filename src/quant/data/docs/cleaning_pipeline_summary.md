# คู่มือและสรุปขั้นตอนการ Clean ข้อมูล (Cleaning Pipeline Summary)

เอกสารนี้สรุป `clean_pipeline.py` ที่แปลง raw 9 ชุดเป็น cleaned 4 ตารางแบบ null-free ในหน้าต่างย้อนหลัง 10 ปี โดยยึด Spot Gold (`XAUUSD`) เป็นแกนหลักเพื่อใช้ทำ **EDA**; ยังไม่ใช่ point-in-time model dataset เพราะ raw ไม่มี historical release time/vintage ของ FRED/COT

ผลตรวจครบหกมิติและข้อจำกัดของ snapshot อยู่ใน [data-quality report](data_quality_report.md); จำนวนแถวจริงให้อ้างอิง manifest ล่าสุด PostgreSQL ได้สำรองข้อมูลเดิมและสลับ 4 active tables เป็น CSV ชุดนี้แล้ว โดยตรวจหลัง commit ผ่าน ดู [database schema](database_schema.md)

---

## 1. ภาพรวมสถาปัตยกรรมกระบวนการ Clean

```text
Raw Sources (9 ไฟล์ใน src/quant/data/raw/)
  ├── Market (5): XAUUSD, XAGUSD (Spot via TradingView), GSPC, VIX, DX-Y_NYB
  ├── Macro  (3): DFII10, DFF, CPIAUCSL
  └── COT    (1): GOLD_COT
       │
       ▼ [clean_pipeline.py]
  ├── 1. clean_market_prices()      ──► cleaned_market_prices.csv
  ├── 2. clean_macro_indicators()   ──► cleaned_macro_indicators.csv
  ├── 3. clean_cot_positioning()    ──► cleaned_cot_positioning.csv
  └── 4. build_quant_daily_features()─► quant_daily_features.csv (0 nulls)
                                    ├── quality/quant_daily_features_exclusions.csv
                                    ├── quality/macro_source_missing.csv
                                    ├── quality/market_asof_uses.csv
                                    └── quality/clean_run_manifest.json

จำนวนแถวและช่วงวันที่เป็น snapshot-dependent ให้ยึด `clean_run_manifest.json` ของการรันล่าสุดเป็นแหล่งอ้างอิง

ก่อนคลีนต้องตรวจ inventory ให้เป็น `*_raw.csv` 9 ชื่อใน catalog **พอดี**; ถ้ามี raw ไฟล์เก่าค้างหรือขาดไฟล์ใดให้หยุด ไม่อ่านข้ามเงียบ ๆ และไม่ลบไฟล์ให้เอง
```

---

## 2. รายละเอียดการ Clean แยกตามตารางผลลัพธ์

### 2.1 ตารางที่ 1: `cleaned_market_prices.csv` (ราคาตลาด 5 สินทรัพย์)
- **ข้อมูลต้นทาง:** `XAUUSD_raw.csv`, `XAGUSD_raw.csv`, `GSPC_raw.csv`, `VIX_raw.csv`, `DX-Y_NYB_raw.csv`
- **โครงสร้างข้อมูล:** Long Table รูปแบบ `(symbol, trade_date)`
- **ขั้นตอนและกฎการ Clean:**
  1. **Date Standardization:** แปลง `date` ให้อยู่ในฟอร์แมตมาตรฐาน `YYYY-MM-DD` เป็น `trade_date` พร้อมเรียงลำดับเวลา (Chronological Sort)
  2. **Timestamp Alignment:** แปลง `timestamp_utc` ของแท่งเทียนให้แสดงเป็นเวลาประเทศไทย (+07:00) ในคอลัมน์ `source_timestamp_th` โดยคง session date เดิมไว้
  3. **Numeric Validation:** แปลงราคา `open`, `high`, `low`, `close`, `adj_close` และ `volume` เป็นตัวเลข ปฏิเสธ token ที่ parse ไม่ได้; ค่า missing หากเกิดใน snapshot ใหม่ต้องมี flag/ผ่าน final no-null gate
  4. **OHLC Validity Check (`ohlc_valid`):** ตรวจสอบทางคณิตศาสตร์ว่า `high >= max(open, close)` และ `low <= min(open, close)` หรือไม่ โดย **ไม่แก้ไขดัดแปลงราคาเอง** แต่จะติดธง `False` เพื่อความโปร่งใส
  5. **Price Status (`price_status`):** ระบุสถานะราคาปิดว่า `observed` (ปกติ) หรือ `invalid_close` (กรณีไม่มีราคาปิดหรือราคาติดลบ)
  6. **Volume Status Classification (`volume_status`):**
     - `observed`: มีการรายงานปริมาณการซื้อขายตามปกติ
     - `zero_reported`: รายงานปริมาณสัญญาเป็น 0 (พบใน Gold/Silver บางวัน)
     - `index_volume_unreported`: สำหรับดัชนีหุ้น `^GSPC` ที่โบรกเกอร์บางแห่งไม่รายงาน Volume
     - `not_applicable`: สำหรับดัชนีที่ไม่มี Volume อยู่แล้วตามธรรมชาติ เช่น `^VIX`, `DX-Y.NYB`

---

### 2.2 ตารางที่ 2: `cleaned_macro_indicators.csv` (ตัวชี้วัดเศรษฐกิจมหภาคจาก FRED)
- **ข้อมูลต้นทาง:** `DFII10_raw.csv`, `DFF_raw.csv`, `CPIAUCSL_raw.csv`
- **โครงสร้างข้อมูล:** Long Table รูปแบบ `(series_id, obs_date)`
- **ขั้นตอนและกฎการ Clean:**
  1. **Standardize Observation Date:** จัดรูปแบบวัน observation เป็น `obs_date` (ไม่ใช่เวลาเผยแพร่จริง)
  2. **Preserve source-null rows:** raw DFII10 มี source null 254 แถว (110 ในสิบปี) และ CPI null หนึ่งเดือนที่ `2025-10-01`; คงแถวเหล่านี้ใน macro clean ด้วย `value=NaN`, `value_status=source_missing` ส่วนค่าที่มีจริงเป็น `observed`; `source_obs_date=obs_date` ระบุวันอ้างอิงของแถว ไม่ได้อ้างว่ามีค่าที่วัดจริงเมื่อ `source_missing`; ไม่ส่ง `age_days` ที่เป็น 0 ทุกแถว
  3. **Missing audit:** แถว null ยังถูกบันทึกใน `quality/macro_source_missing.csv` พร้อมวันก่อน/หลังและลำดับช่องว่างโดยไม่ใช้ค่าหลังในการเติม; raw ยังเก็บแถวเดิม
  4. **Native cadence:** DFF ต้องมีทุกวันปฏิทิน, DFII10 ทุกวันจันทร์–ศุกร์ (วันหยุดอาจมี row ที่ value null), CPI ทุก observation month; ถ้า row หายทั้งช่วงจะหยุดแทนการเติมแบบมองไม่เห็น

---

### 2.3 ตารางที่ 3: `cleaned_cot_positioning.csv` (รายงานสถานะสัญญา COT จาก CFTC)
- **ข้อมูลต้นทาง:** `GOLD_COT_raw.csv`
- **โครงสร้างข้อมูล:** ตารางรายสัปดาห์ตาม `report_date` (ส่วนใหญ่เป็นวันอังคารใน raw; ไม่ใช่วันเผยแพร่ที่ยืนยันแล้ว) ระบุ `(commodity = 'GOLD', report_date)`
- **ขั้นตอนและกฎการ Clean:**
  1. **Contract Integer Cast:** แปลงจำนวนสัญญา Open Interest และสถานะกลุ่มผู้เล่น (Commercial, Non-Commercial) เป็น `Int64`
  2. **Derived Net Speculative Position:** คำนวณความเชื่อมั่นของกลุ่มเก็งกำไรรายใหญ่:
     $$\text{net\_speculative\_position} = \text{noncomm\_long} - \text{noncomm\_short}$$
  3. **Accounting Balance Gate:** Notebook, tests และ pipeline ตรวจสมการบัญชีสัญญา; หากไม่สมดุลให้หยุดก่อนสร้าง cleaned data:
     $$\text{open\_interest} = \text{reportable\_long} + \text{nonreportable\_long} = \text{reportable\_short} + \text{nonreportable\_short}$$
  4. **Weekly cadence:** รายงานติดกันต้องห่าง 6–8 วันใน snapshot/policy ปัจจุบัน; ถ้าหายทั้งสัปดาห์ pipeline หยุดให้ตรวจ source

---

### 2.4 ตารางที่ 4: `quant_daily_features.csv` (Gold-session EDA Feature Table 45 คอลัมน์)
ตารางนี้รวมราคา 5 ตลาดกับ FRED 3 series เพื่อ EDA; **ไม่รวม COT** และไม่ใช่ข้อมูลที่พิสูจน์แล้วว่ารู้ได้ทันเวลาตัดสินใจ:
- `outlier_review_status` จะติด `unresolved` ให้ gold native-session return ที่เกิน Q1−1.5×IQR หรือ Q3+1.5×IQR ในหน้าต่าง 10 ปีของรอบนั้น; เป็นคิวตรวจ ไม่ลบหรือเติมราคา และเกณฑ์นี้เป็น descriptive EDA ไม่ใช่โมเดลย้อนหลังแบบ point-in-time
- เกณฑ์ outlier คำนวณจาก gold native-session returns **ทั้งหมดที่อยู่ในหน้าต่างรอบนั้น**; snapshot นี้ candidate 121 วันและ wide เก็บครบ 121 วัน
- **หลักการจัดแนวแกนเวลา (Gold Calendar Anchored):** คำนวณบน native sessions ก่อน แล้วเลือกปลายช่วงจาก gold date ล่าสุดที่ครบค่า จากนั้นนับถอย 10 ปีแบบ dynamic
- **ขั้นตอนและกฎการ Clean:**
  1. **Daily Returns Calculation:** คำนวณ `gold_return_1d`/`sp500_return_1d` บน native sessions; บนวันที่ S&P ไม่มี session ค่า S&P return ใน wide คือ return ของ **session ล่าสุด** ไม่ใช่ return 0 ของวันนั้น
  2. **Market as-of:** ราคาทองต้องมีจริงตรงวัน; ตลาดอื่นถ้าไม่มีแถวตรงวันและไม่ใช่ขอบ snapshot ใช้ราคาปิดล่าสุดอายุ ≤3 วัน พร้อม `<feature>_obs_date`, `_age_days`, `_is_carried`, `_availability_status`; audit ทุกครั้งใน `market_asof_uses.csv` ไม่เรียกค่านี้ว่าราคาที่วัดใหม่ในวันที่ตลาดปิด
  3. **DFF/DFII10 bounded as-of:** ใช้ค่าตรงวันถ้ามี; source-null แถวเดี่ยวอายุ ≤3 วันสำหรับทั้งสอง series จึงใช้ค่าจริงก่อนหน้าใน wide พร้อม provenance; ไม่ carry ถึงขอบ snapshot
  4. **Monthly Inflation Alignment (`CPIAUCSL`):**
     - ดึงค่า CPI ที่รายงานจริงล่าสุดตาม observation date โดยห่างไม่เกิน 2 observation months (`observation_month_lag <= 2`); เดือน ต.ค. 2025 ไม่มีค่า official และยังไม่มี verified publication date ใน raw
     - บันทึก `cpi_obs_date`, `cpi_age_days`, `cpi_skipped_null_period` เพื่อความโปร่งใส; month lag ยังคำนวณ/ตรวจภายใน แต่ไม่ส่ง `cpi_observation_month_lag` ใน CSV
  5. **Null-free gate & exclusions:**
     - รักษา gold sessions ที่มี feature ตรงวันหรือ latest-known ตามกฎ; ถ้าไม่มี prior ที่ใช้ได้/แหล่งข้อมูลผิด/ขอบ snapshot ยังไม่ครบ จึง exclude พร้อมเหตุผลใน `quality/quant_daily_features_exclusions.csv`
     - รอบนี้เก็บ gold sessions ในหน้าต่างครบ 2,581 วันและ exclusions ภายในหน้าต่าง 0; gold raw วันที่ `2026-09-25` อยู่นอกปลายช่วงเพราะ daily FRED ยังไม่มาถึง

---

## 3. สรุปผลลัพธ์ข้อมูลล่าสุดหลัง Clean (Verified Dataset Metrics)

| ชื่อตาราง / ไฟล์ | จำนวนแถว | จำนวนคอลัมน์ | เซลล์ที่เป็น Null | ช่วงเวลาของข้อมูล |
|---|---:|---:|---:|---|
| **`cleaned_market_prices.csv`** | 12,703 | 14 | 0 | ดูจาก manifest |
| **`cleaned_macro_indicators.csv`** | 6,381 | 7 | 111 (`value` เท่านั้น) | ดูจาก manifest |
| **`cleaned_cot_positioning.csv`** | 522 | 16 | 0 | ดูจาก manifest |
| **`quant_daily_features.csv`** | 2,581 | 45 | 0 | 2016-09-26–2026-09-24 |

### Exclusions และการ trace

วันที่ Spot Gold มีข้อมูลแต่ยังสร้าง feature ที่ใช้ได้ไม่ได้จะอยู่ใน `quant_daily_features_exclusions.csv` (รอบนี้ 0 ภายในหน้าต่าง); source-null จริงอยู่ทั้งใน macro clean และ `macro_source_missing.csv` (111 แถว), และ market as-of อยู่ใน `market_asof_uses.csv` (202 ครั้ง/70 gold dates). Snapshot hash และจำนวนจริงอยู่ใน manifest

---

## 4. คำสั่งสำหรับรัน Pipeline ทั้งหมด

```bash
# 1. รัน Ingestion ดึง Raw Data 9 ตัวหลัก (บันทึกลง src/quant/data/raw/)
python -m quant.data.pipeline.raw_ingestion --all

# 2. รัน Clean Pipeline ประมวลผลและสร้าง 4 Clean Datasets (บันทึกลง src/quant/data/cleaned/)
PYTHONPATH=src .venv/bin/python -m quant.data.pipeline.clean_pipeline

# 3. รันทดสอบความถูกต้องของสัญญาข้อมูล
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -q
```
