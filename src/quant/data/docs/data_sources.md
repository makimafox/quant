# Data Sources และ Data Lineage (9 Core Datasets)

เอกสารนี้อธิบายรายการข้อมูล 9 ชุดหลักสำหรับการพยากรณ์ราคาทองคำแท่งทันที Spot Gold (`XAUUSD`) แหล่งที่มา สถาปัตยกรรมการ Ingest การ Clean และโครงสร้างตารางใน PostgreSQL Warehouse

---

## สรุปภาพรวม Pipeline (9 Datasets Architecture)

Pipeline ถูกปรับปรุงให้กระชับ โฟกัสเฉพาะข้อมูลที่จำเป็นและมีผลกระทบทางเศรษฐศาสตร์ต่อทองคำจริง เพื่อป้องกันปัญหา Overfitting และ Garbage In, Garbage Out

```text
External Data Sources (9 Series)
    │
    ├── TradingView (2 series): XAUUSD (Spot Gold Target), XAGUSD (Spot Silver)
    ├── yfinance    (3 series): ^GSPC, ^VIX, DX-Y.NYB
    ├── FRED        (3 series): DFII10, DFF, CPIAUCSL
    └── CFTC        (1 series): GOLD_COT
          = 9 Source Series
    │
    ▼
Layer 1: 9 Raw CSV Files
    src/quant/data/raw/
    │
    ▼
Layer 2: 3 Source-Clean Tables + 1 Daily Features Table
    src/quant/data/cleaned/
    │
    ▼
PostgreSQL Warehouse: 4 Actively Loaded Tables
```

### ตารางที่บันทึกและโหลดเข้า Database

| กลุ่มข้อมูล | Source Series | Cleaned CSV | PostgreSQL Table | โครงสร้างตาราง |
| :--- | :--- | :--- | :--- | :--- |
| **ราคา Spot & ตลาด (TradingView + yfinance)** | 5 (`XAUUSD`, `XAGUSD`, `^GSPC`, `^VIX`, `DX-Y.NYB`) | `cleaned_market_prices.csv` | `market_prices` | Long Table: `(symbol, trade_date)` |
| **เศรษฐกิจมหภาค (FRED)** | 3 (`DFII10`, `DFF`, `CPIAUCSL`) | `cleaned_macro_indicators.csv` | `macro_indicators` | Long Table: `(series_id, obs_date)` |
| **COT ทองคำ (CFTC)** | 1 (`GOLD_COT`) | `cleaned_cot_positioning.csv` | `cot_positioning` | Weekly Table: `(commodity, report_date)` |
| **Daily EDA Features** | ราคาตลาด 5 ชุด + FRED 3 ชุด; COT แยกตาราง | `quant_daily_features.csv` | `quant_daily_features` | Wide Table: `trade_date` (2,581 gold sessions, bounded as-of features) |


---

## 1. รายละเอียดข้อมูลต้นทาง 9 ชุด (Core 9 Data Catalog)

### 1.1 TradingView (2 Series: Spot Precious Metals via OANDA)

| # | Ticker | ชื่อข้อมูล | ความถี่ | บทบาท / กลไกทางเศรษฐศาสตร์ (Mechanics) | Raw File |
| :-: | :--- | :--- | :-: | :--- | :--- |
| 1 | **`XAUUSD`** | Spot Gold (OANDA Feed) | Daily | **Candidate target & own momentum:** ราคาทองคำ spot ไม่มี futures rollover; raw มี session date/timestamp แต่ยังไม่ยืนยันเวลา bar close หรือเวลาที่ราคาใช้ได้จริง | `XAUUSD_raw.csv` |
| 2 | **`XAGUSD`** | Spot Silver (OANDA Feed) | Daily | **Precious Metals Peer:** โลหะมีค่าคู่แฝดในตลาด Spot (Gold/Silver Ratio, อุปสงค์อุตสาหกรรม) ไม่มีปัญหา Rollover | `XAGUSD_raw.csv` |

### 1.2 yfinance (3 Series: Market Indices & Currency)

| # | Ticker | ชื่อข้อมูล | ความถี่ | บทบาท / กลไกทางเศรษฐศาสตร์ (Mechanics) | Raw File |
| :-: | :--- | :--- | :-: | :--- | :--- |
| 3 | **`^GSPC`** | S&P 500 Index | Daily | **Risk-On Alternative:** สินทรัพย์เสี่ยงเทียบกับ Safe-Haven (การหมุนเวียนเม็ดเงิน) | `GSPC_raw.csv` |
| 4 | **`^VIX`** | CBOE Volatility Index | Daily | **Market Fear Index:** มาตรวัดความตื่นตระหนกในตลาดหุ้น เมื่อกลัวเม็ดเงินมักวิ่งเข้าทองคำ | `VIX_raw.csv` |
| 5 | **`DX-Y.NYB`**| US Dollar Index (DXY) | Daily | **Currency Factor:** ค่าเงินดอลลาร์สหรัฐฯ (ทองคำซื้อขายใน USD จึงมีสหสัมพันธ์ผกผันสูง) | `DX-Y_NYB_raw.csv` |

### 1.3 FRED (3 Series: Macroeconomics, Rates & Inflation)

| # | Series ID | ชื่อข้อมูล | ความถี่ | บทบาท / กลไกทางเศรษฐศาสตร์ (Mechanics) | Raw File |
| :-: | :--- | :--- | :-: | :--- | :--- |
| 6 | **`DFII10`** | 10-Year Real Yield (TIPS) | Daily | **Opportunity Cost:** อัตราผลตอบแทนพันธบัตรแท้จริง (หักเงินเฟ้อ) ต้นทุนค่าเสียโอกาสที่แท้จริงของการถือทองคำ | `DFII10_raw.csv` |
| 7 | **`DFF`** | Federal Funds Effective Rate | Daily | **Monetary Policy Benchmark:** ดอกเบี้ยนโยบายของเฟด สะท้อนทิศทางสภาพคล่องและวงจรดอกเบี้ย | `DFF_raw.csv` |
| 8 | **`CPIAUCSL`** | Consumer Price Index (CPI) | Monthly | **Inflation Pressure:** ดัชนีราคาผู้บริโภค ทองคำถูกใช้เป็นสินทรัพย์ป้องกันความเสี่ยงจากเงินเฟ้อระยะยาว | `CPIAUCSL_raw.csv` |

### 1.4 CFTC (1 Series: Positioning & Market Sentiment)

| # | Series ID | ชื่อข้อมูล | ความถี่ | บทบาท / กลไกทางเศรษฐศาสตร์ (Mechanics) | Raw File |
| :-: | :--- | :--- | :-: | :--- | :--- |
| 9 | **`GOLD_COT`** | Gold Commitments of Traders | Weekly | **Institutional Positioning:** สถานะการถือครองของกลุ่ม Non-Commercial (เก็งกำไร) และ Open Interest | `GOLD_COT_raw.csv` |

---

## 2. ขั้นตอนการประมวลผล (Pipeline Stages)

### Stage 1: Ingestion (`raw_ingestion.py`)
- อ่านรายชื่อ 9 series จาก `CATALOG`
- เรียก Source Fetcher (`tradingview_fetch`, `yfinance_fetch`, `fred_fetch`, `cftc_fetch`)
- บันทึกไฟล์ CSV ลง `src/quant/data/raw/` แบบ Atomic write พร้อม Retry mechanism

### Stage 2: Cleaning & Validation (`clean_pipeline.py`)
- **`market_prices`**: แปลงเป็นรูปแบบ `(symbol, trade_date)` พร้อมตรวจความถูกต้องของ OHLC และบันทึก `price_status`, `ohlc_valid`, `volume_status`
- **`macro_indicators`**: แปลงเป็น long table `(series_id, obs_date)` และคง native observation rows ทั้งหมด; source-null 110 DFII10 + 1 CPI ในสิบปีมี `value=NaN`, `value_status=source_missing` ใน macro clean และอยู่ใน `quality/macro_source_missing.csv` ด้วย ไม่สร้างค่าจริงปลอมสำหรับวัน/เดือนที่ขาด
- **`cot_positioning`**: คำนวณ `net_speculative_position = noncomm_long - noncomm_short` และจัดเก็บสถานะสถานะสัญญา
- **`quant_daily_features`**: รวมฟีเจอร์รายวันโดยยึดปฏิทินของ Spot Gold (`XAUUSD`) เป็นแกนหลัก:
  - Gold close/return ต้องมาจาก gold session จริง; `silver_close`, `sp500_close`, `vix_close`, `dxy_close` และ `sp500_return_1d` เป็นค่าจาก session ล่าสุดอายุ ≤3 วันเมื่อไม่มี row ตรงวัน พร้อม `<feature>_obs_date`, `_age_days`, `_is_carried`, `_availability_status`; ตรวจรายการใน `quality/market_asof_uses.csv`
  - Daily Macro: `fed_funds_rate` และ `real_yield_10y` ใช้ค่า observed ตรงวัน หรือ prior ที่มีจริงเฉพาะ source-null แถวเดี่ยวอายุ ≤3 วันตามหลักฐาน EDA; ไม่เติม macro long table
  - Monthly Macro: `cpi` ใช้ observation ล่าสุดที่มีจริง lag ≤2 เดือน พร้อม `_obs_date`, `_age_days`, `_skipped_null_period`; pipeline คำนวณและตรวจ month lag ภายในแต่ไม่ส่ง `_observation_month_lag` ใน CSV; ไม่มี CPI official เดือน ต.ค. 2025
  - คำนวณปลายช่วงจาก gold date ล่าสุดที่ผ่านกฎข้อมูล, ครอป cleaned ทั้ง 4 ตารางย้อนหลัง 10 ปี; ใน snapshot นี้ gold sessions 2,581 วันถูกเก็บครบใน wide ที่มี 0 null และ exclusions ภายในช่วง 0 วัน; macro clean มี 111 source-null `value`

### Stage 3: Warehouse Load (`db_loader.py`)
- โหลดข้อมูลจาก 4 Cleaned CSVs ขึ้น PostgreSQL Warehouse (`quant_warehouse`) อย่างปลอดภัยผ่าน Transaction Staging & Atomic Swap

---

## 3. ช่วงเวลาและข้อจำกัดก่อนทำโมเดล

`quant_daily_features` ใช้หน้าต่างย้อนหลัง 10 ปีแบบ dynamic โดยอิงวัน Spot Gold ล่าสุดที่ผ่าน bounded-as-of gate; ทั้ง 4 cleaned CSV ถูก crop ให้อยู่ในช่วงเดียวกัน แต่ macro clean คง source-null เฉพาะ `value` ส่วนอีก 3 CSV ต้องไม่มี null. Raw COT เริ่ม `2015-01-06` จึงครอบคลุมหน้าต่าง 10 ปีปัจจุบัน แต่ยังไม่ได้ถูกเติมหรือ map เข้า daily wide เพราะเป็น weekly report และ report date ไม่ใช่ verified release time. ช่วงวันที่และจำนวนแถวจริงให้อ้างอิง `clean_run_manifest.json`

ยังไม่ควรกำหนด train/validation/test dates คงที่หรืออ้างว่า backtest ปลอด leakage จนกว่าจะระบุ target, forecast horizon, เวลาปิด bar และ historical publication/vintage ของ FRED/COT ค่า as-of ใน wide มี provenance แต่ observation date ยังไม่ใช่วันเผยแพร่จริง

ข้อกำหนด PDF โปรเจคให้ระบุ data license/ข้อจำกัดการใช้ด้วย แต่ raw CSV และ catalog ไม่บันทึกเงื่อนไข license ของ TradingView/OANDA, Yahoo Finance, FRED และ CFTC ดังนั้นก่อนส่ง raw data หรือเผยแพร่ซ้ำต้องตรวจ terms ของแต่ละ provider และบันทึกวันที่ตรวจ; อย่าอนุมานสิทธิ์จากการดึง API ได้

---

## 4. วิธีสั่งรัน Pipeline

```bash
# รันครบวงจร (Ingest 9 ชุด -> Clean 4 ตาราง -> Load เข้า DB)
python src/quant/data/pipeline/run_pipeline.py

# รันเฉพาะ Clean ข้อมูลดิบที่มีอยู่แล้ว
PYTHONPATH=src .venv/bin/python -m quant.data.pipeline.clean_pipeline

# รันทดสอบ Unit Tests ของ Pipeline
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -q
```
