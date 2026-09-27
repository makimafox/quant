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
| **Master Daily Features** | รวม 9 รายการเป็นฟีเจอร์รายวัน | `quant_daily_features.csv` | `quant_daily_features` | Wide Table: `trade_date` (Complete-case 2,527 แถว) |


---

## 1. รายละเอียดข้อมูลต้นทาง 9 ชุด (Core 9 Data Catalog)

### 1.1 TradingView (2 Series: Spot Precious Metals via OANDA)

| # | Ticker | ชื่อข้อมูล | ความถี่ | บทบาท / กลไกทางเศรษฐศาสตร์ (Mechanics) | Raw File |
| :-: | :--- | :--- | :-: | :--- | :--- |
| 1 | **`XAUUSD`** | Spot Gold (OANDA Feed) | Daily | **Target & Own Momentum:** ราคาทองคำแท่งทันที (Spot Gold) ปิดแท่ง 17:00 น. NY เวลามาตรฐานสากล ไม่มีวันหมดอายุ ไม่มีปัญหา Rollover | `XAUUSD_raw.csv` |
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
- เรียก Source Fetcher (`yfinance_fetch`, `fred_fetch`, `cftc_fetch`)
- บันทึกไฟล์ CSV ลง `src/quant/data/raw/` แบบ Atomic write พร้อม Retry mechanism

### Stage 2: Cleaning & Validation (`clean_pipeline.py`)
- **`market_prices`**: แปลงเป็นรูปแบบ `(symbol, trade_date)` พร้อมตรวจความถูกต้องของ OHLC และบันทึก `price_status`, `ohlc_valid`, `volume_status`
- **`macro_indicators`**: แปลงเป็น long table `(series_id, obs_date)` โดยคงค่า Missing ดั้งเดิมของ FRED ไว้ครบถ้วน (`value_status = 'source_missing'`)
- **`cot_positioning`**: คำนวณ `net_speculative_position = noncomm_long - noncomm_short` และจัดเก็บสถานะสถานะสัญญา
- **`quant_daily_features`**: รวมฟีเจอร์รายวันโดยยึดปฏิทินของ Spot Gold (`XAUUSD`) เป็นแกนหลัก:
  - Daily market closes & 1-day returns: `gold_close`, `silver_close`, `sp500_close`, `vix_close`, `dxy_close`, `gold_return_1d`, `sp500_return_1d`
  - Daily Macro: `fed_funds_rate` (exact date match), `real_yield_10y` (bounded carry สูงสุด 5 วัน ในวันหยุดตลาดบอนด์ SIFMA)
  - Monthly Macro: `cpi` (ดึง observation ล่าสุด lag ≤ 2 เดือน พร้อมบันทึก `_obs_date`, `_age_days`, `_skipped_null_period`, `_observation_month_lag`)
  - คัดกรองวันหยุด/ข้อมูลไม่สมบูรณ์ 4 วันออกไปยัง `cleaned/quality/quant_daily_features_exclusions.csv` เพื่อให้ได้ complete-case EDA table ที่ไม่มี Null แม้แต่ช่องเดียว (2,527 วัน ครอบคลุม 10 ปีเต็ม)

### Stage 3: Warehouse Load (`db_loader.py`)
- โหลดข้อมูลจาก 4 Cleaned CSVs ขึ้น PostgreSQL Warehouse (`quant_warehouse`) อย่างปลอดภัยผ่าน Transaction Staging & Atomic Swap

---

## 3. การแบ่งข้อมูลเวลาสำหรับการเทรน (Time-Series Splitting Validation)

ชุดข้อมูล `quant_daily_features` มีจำนวน **2,522 วันทำการ (Trading Sessions)** เริ่มตั้งแต่วันที่ **2016-08-31 ถึง 2026-09-18** (ครอบคลุม 10 ปีเต็ม) โดยแต่ละปีมีประมาณ 250–253 วันทำการอย่างสม่ำเสมอ

### แนวทางการแบ่งชุดข้อมูล (Recommended Splits)

1. **Chronological Train / Validation / Test Split (มาตรฐาน Time-series ห้ามสับแถว):**
   - **Training Set (70%):** 2016-08-31 ถึง 2023-08-31 (~1,765 วันทำการ / ~7 ปี)
     - ครอบคลุมหลายภาวะตลาด: ตลาดดอกเบี้ยต่ำ, วิกฤต COVID-19 (2020), ยุคเงินเฟ้อพุ่งและขึ้นดอกเบี้ยแรง (2022-2023)
   - **Validation Set (15%):** 2023-09-01 ถึง 2025-03-31 (~378 วันทำการ / ~1.5 ปี)
     - ใช้ปรับ Hyperparameters และทดสอบ Early Stopping ในช่วงที่ดอกเบี้ยทรงตัวสูง
   - **Out-of-Sample Test Set (15%):** 2025-04-01 ถึง 2026-09-25 (~379 วันทำการ / ~1.5 ปี)
     - ประเมินผลในสภาวะตลาดปัจจุบัน (Modern Regime / Gold Bull Run)

2. **Walk-Forward Cross Validation (Sliding / Expanding Window):**
   - **Window Size:** Window Lookback 30–60 วันทำการ (1.5 ถึง 3 เดือน) สำหรับ Sequence input (LSTM / Transformer / TCN)
   - **Prediction Horizon:** $t+1$ (1 วัน), $t+2$ (2 วัน), $t+30$ (1 เดือน)
   - **Embargo / Purging:** เว้นระยะ 2–5 วันทำการระหว่าง Train กับ Val/Test เพื่อป้องกัน Data Leakage จาก Lagged Returns

---

## 4. วิธีสั่งรัน Pipeline

```bash
# รันครบวงจร (Ingest 9 ชุด -> Clean 4 ตาราง -> Load เข้า DB)
python src/quant/data/pipeline/run_pipeline.py

# รันเฉพาะ Clean ข้อมูลดิบที่มีอยู่แล้ว
$env:PYTHONPATH="src"; python -m quant.data.pipeline.clean_pipeline

# รันทดสอบ Unit Tests ของ Pipeline
$env:PYTHONPATH="src"; python -m unittest tests/test_clean_pipeline.py
```
