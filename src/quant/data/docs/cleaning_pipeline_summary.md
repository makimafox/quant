# คู่มือและสรุปขั้นตอนการ Clean ข้อมูล (Cleaning Pipeline Summary)

เอกสารนี้สรุปกระบวนการทำงานของ `clean_pipeline.py` ในการแปลงข้อมูลดิบ (Raw Data) 9 รายการหลัก ให้กลายเป็น 4 ชุดข้อมูลสะอาด (Clean Datasets) ที่พร้อมสำหรับการวิเคราะห์ EDA และป้อนเข้าโมเดลพยากรณ์ราคาทองคำแท่งทันที Spot Gold (`XAUUSD`)

---

## 1. ภาพรวมสถาปัตยกรรมกระบวนการ Clean

```text
Raw Sources (9 ไฟล์ใน src/quant/data/raw/)
  ├── Market (5): XAUUSD (Spot Gold via TradingView), SI_F, GSPC, VIX, DX-Y_NYB
  ├── Macro  (3): DFII10, DFF, CPIAUCSL
  └── COT    (1): GOLD_COT
       │
       ▼ [clean_pipeline.py]
  ├── 1. clean_market_prices()     ──► cleaned_market_prices.csv     (59,749 แถว)
  ├── 2. clean_macro_indicators()   ──► cleaned_macro_indicators.csv  (33,531 แถว)
  ├── 3. clean_cot_positioning()    ──► cleaned_cot_positioning.csv   (456 แถว)
  └── 4. build_quant_daily_features()─► quant_daily_features.csv      (2,527 แถว, 0 nulls)
                                    └── quality/quant_daily_features_exclusions.csv (73 วัน)
```

---

## 2. รายละเอียดการ Clean แยกตามตารางผลลัพธ์

### 2.1 ตารางที่ 1: `cleaned_market_prices.csv` (ราคาตลาด 5 สินทรัพย์)
- **ข้อมูลต้นทาง:** `XAUUSD_raw.csv`, `XAGUSD_raw.csv`, `GSPC_raw.csv`, `VIX_raw.csv`, `DX-Y_NYB_raw.csv`
- **โครงสร้างข้อมูล:** Long Table รูปแบบ `(symbol, trade_date)`
- **ขั้นตอนและกฎการ Clean:**
  1. **Date Standardization:** แปลง `date` ให้อยู่ในฟอร์แมตมาตรฐาน `YYYY-MM-DD` เป็น `trade_date` พร้อมเรียงลำดับเวลา (Chronological Sort)
  2. **Timestamp Alignment:** แปลง `timestamp_utc` ของแท่งเทียนให้แสดงเป็นเวลาประเทศไทย (+07:00) ในคอลัมน์ `source_timestamp_th` โดยคง session date เดิมไว้
  3. **Numeric Validation:** แปลงราคา `open`, `high`, `low`, `close`, `adj_close` และ `volume` เป็นตัวเลขทศนิยมและจำนวนเต็มที่ถูกต้อง ปฏิเสธค่าว่างและอักขระพิเศษ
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
  1. **Standardize Observation Date:** จัดรูปแบบวันที่เผยแพร่ข้อมูลเศรษฐกิจเป็น `obs_date`
  2. **Preserve Source Missingness (สำคัญมาก):** วันหยุดราชการสหรัฐฯ หรือช่วงที่ FRED ไม่มีค่าตัวเลข จะถูกบันทึกเป็น `NaN` และติดสถานะ `value_status = 'source_missing'` **โดยไม่มีการเติมค่ามั่วหรือลบแถวทิ้ง** เพื่อรักษาความจริงของข้อมูลต้นทางไว้ 100% (ตรวจพบ missing แท้จริง 255 เซลล์ในรอบประวัติศาสตร์)

---

### 2.3 ตารางที่ 3: `cleaned_cot_positioning.csv` (รายงานสถานะสัญญา COT จาก CFTC)
- **ข้อมูลต้นทาง:** `GOLD_COT_raw.csv`
- **โครงสร้างข้อมูล:** ตารางรายสัปดาห์ (ออกทุกวันศุกร์) ระบุ `(commodity = 'GOLD', report_date)`
- **ขั้นตอนและกฎการ Clean:**
  1. **Contract Integer Cast:** แปลงจำนวนสัญญา Open Interest และสถานะกลุ่มผู้เล่น (Commercial, Non-Commercial) เป็น `Int64`
  2. **Derived Net Speculative Position:** คำนวณความเชื่อมั่นของกลุ่มเก็งกำไรรายใหญ่:
     $$\text{net\_speculative\_position} = \text{noncomm\_long} - \text{noncomm\_short}$$
  3. **Accounting Balance Validation:** ตรวจสอบความถูกต้องของสมการบัญชีสัญญา:
     $$\text{open\_interest} = \text{reportable\_long} + \text{nonreportable\_long} = \text{reportable\_short} + \text{nonreportable\_short}$$

---

### 2.4 ตารางที่ 4: `quant_daily_features.csv` (Master EDA & Feature Table 30 คอลัมน์)
ตารางนี้คือหัวใจสำคัญในการนำไปวิเคราะห์และสร้างโมเดล โดยรวมฟีเจอร์จากทุกแหล่งเข้าด้วยกัน:
- **หลักการจัดแนวแกนเวลา (Gold Calendar Anchored):** ยึดวันที่มีการซื้อขายจริงของราคาทองคำแท่ง Spot Gold (`XAUUSD`) เป็นหลัก โดยเลือกช่วงเวลาย้อนหลัง 10 ปี (ตั้งแต่ `2016-08-31` เป็นต้นมา)
- **ขั้นตอนและกฎการ Clean:**
  1. **Daily Returns Calculation:** คำนวณผลตอบแทน 1 วัน (`gold_return_1d`, `sp500_return_1d`) บนปฏิทินของแต่ละสินทรัพย์เองก่อนนำมา Join
  2. **Federal Funds Rate Match:** ดึงค่า `DFF` ที่ตรงกับวันซื้อขายทองคำแบบเป๊ะ ๆ (Exact Match)
  3. **10-Year Real Yield Bounded Carry (`DFII10`):**
     - วันที่ตลาดทองคำเปิด แต่ตลาดพันธบัตรรัฐบาลสหรัฐฯ ปิดทำการ (เช่น Columbus Day, Veterans Day) จะอนุญาตให้ยกยอดค่าล่าสุด (Bounded Carry) มาได้ **ไม่เกิน 1 วันทำการ และอายุข้อมูลไม่เกิน 5 วัน**
     - พร้อมทั้งบันทึก Provenance ให้ตรวจสอบย้อนหลังได้เสมอ: `real_yield_10y_obs_date`, `real_yield_10y_age_days`, `real_yield_10y_is_carried`
  4. **Monthly Inflation Alignment (`CPIAUCSL`):**
     - ดึงค่า CPI ล่าสุดที่สังเกตได้ (Latest Available Observation) โดยมีเงื่อนไขว่าต้องเป็นข้อมูลย้อนหลังไม่เกิน 2 เดือน (`observation_month_lag <= 2`)
     - บันทึก `cpi_obs_date`, `cpi_age_days`, `cpi_skipped_null_period` เพื่อความโปร่งใส
  5. **Complete-Case Filtering & Exclusions Audit:**
     - ตรวจสอบความครบถ้วนของข้อมูลทุกแถว หากวันใดขาดตัวแปรหลักสำคัญหรือไม่ผ่านเกณฑ์ Bounded Carry จะถูกคัดออกจากตาราง Master เพื่อไม่ให้เกิดค่าว่าง (NaN) ในโมเดล
     - วันที่ถูกคัดออกจะถูกบันทึกเหตุผลอย่างละเอียดลงใน `src/quant/data/cleaned/quality/quant_daily_features_exclusions.csv`

---

## 3. สรุปผลลัพธ์ข้อมูลล่าสุดหลัง Clean (Verified Dataset Metrics)

| ชื่อตาราง / ไฟล์ | จำนวนแถว | จำนวนคอลัมน์ | เซลล์ที่เป็น Null | ช่วงเวลาของข้อมูล |
|---|---:|---:|---:|---|
| **`cleaned_market_prices.csv`** | 58,205 | 12 | 0 | 1927-12-30 ถึง 2026-09-25 |
| **`cleaned_macro_indicators.csv`** | 33,531 | 4 | 255 | 1947-01-01 ถึง 2026-09-24 |
| **`cleaned_cot_positioning.csv`** | 456 | 13 | 0 | 2018-01-02 ถึง 2026-09-22 |
| **`quant_daily_features.csv`** | **2,528** | **30** | **0** | **2016-08-31 ถึง 2026-09-25** |

### วันทำการที่ถูกคัดออก 72 วัน (Exclusions Log)
เนื่องจากตลาด Spot Gold (`XAUUSD`) ซื้อขายแบบ OTC ตลอด 24 ชั่วโมงในระดับโลก ในขณะที่ตลาดหุ้นและพันธบัตรสหรัฐฯ ปิดทำการในวันหยุดราชการสหรัฐฯ (เช่น US Thanksgiving, Independence Day, Labor Day, Memorial Day) เพื่อรักษาคุณภาพ Complete-case 100% ปราศจากค่าว่างและไม่นำสัญญาณเก่าของ S&P 500/VIX มาหลอกโมเดล Pipeline จึงคัดกรองวันหยุดเหล่านี้ออกไปยัง `quant_daily_features_exclusions.csv` โดยบันทึกสาเหตุ `MARKET_EXACT` ไว้อย่างโปร่งใสครบถ้วน

---

## 4. คำสั่งสำหรับรัน Pipeline ทั้งหมด

```bash
# 1. รัน Ingestion ดึง Raw Data 9 ตัวหลัก (บันทึกลง src/quant/data/raw/)
python -m quant.data.pipeline.raw_ingestion --all

# 2. รัน Clean Pipeline ประมวลผลและสร้าง 4 Clean Datasets (บันทึกลง src/quant/data/cleaned/)
$env:PYTHONPATH="src"; python -m quant.data.pipeline.clean_pipeline

# 3. รันทดสอบความถูกต้องของสัญญาข้อมูล (Unit Tests 9/9 ผ่านครบ)
$env:PYTHONPATH="src"; python -m unittest discover -s tests
```
