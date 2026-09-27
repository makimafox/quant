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
| **Master Daily Features** | รวม 9 รายการเป็นฟีเจอร์รายวัน | `quant_daily_features.csv` | `quant_daily_features` | Wide Table: `trade_date` (Complete-case 2,528 แถว) |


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

## 4. ที่มาของข้อมูลและแผนขอข้อมูล (Data Acquisition & Request Plan)

| ชุดข้อมูล | เจ้าของ/URL | วิธีได้มา | ช่วงเวลา/ความถี่ | สิทธิ์และข้อจำกัด | สถานะ |
| :--- | :--- | :---: | :---: | :--- | :---: |
| **`XAUUSD`** (Spot Gold) | [TradingView](https://www.tradingview.com) (OANDA Feed) | API (`tvdatafeed`) | 2007–ปัจจุบัน / Daily | Free/Research, Fair Use, Rate Limit ~50 req/min | **มีแล้ว** |
| **`XAGUSD`** (Spot Silver) | [TradingView](https://www.tradingview.com) (OANDA Feed) | API (`tvdatafeed`) | 2007–ปัจจุบัน / Daily | Free/Research, Fair Use, Rate Limit ~50 req/min | **มีแล้ว** |
| **`^GSPC`** (S&P 500) | [Yahoo Finance](https://finance.yahoo.com) | API (`yfinance`) | 1927–ปัจจุบัน / Daily | Open Access, Research Use Only | **มีแล้ว** |
| **`^VIX`** (Volatility Index) | [CBOE / Yahoo Finance](https://finance.yahoo.com) | API (`yfinance`) | 1990–ปัจจุบัน / Daily | Open Access, Research Use Only | **มีแล้ว** |
| **`DX-Y.NYB`** (US Dollar) | [ICE / Yahoo Finance](https://finance.yahoo.com) | API (`yfinance`) | 1971–ปัจจุบัน / Daily | Open Access, Research Use Only | **มีแล้ว** |
| **`DFII10`** (10Y Real Yield) | [Federal Reserve Bank of St. Louis (FRED)](https://fred.stlouisfed.org) | API (`fredapi` / CSV) | 2003–ปัจจุบัน / Daily | Public Domain (US Gov), ไม่จำกัดสิทธิ์ | **มีแล้ว** |
| **`DFF`** (Fed Funds Rate) | [Federal Reserve Bank of St. Louis (FRED)](https://fred.stlouisfed.org) | API (`fredapi` / CSV) | 1954–ปัจจุบัน / Daily | Public Domain (US Gov), ไม่จำกัดสิทธิ์ | **มีแล้ว** |
| **`CPIAUCSL`** (US CPI) | [US Bureau of Labor Statistics / FRED](https://fred.stlouisfed.org) | API (`fredapi` / CSV) | 1947–ปัจจุบัน / Monthly | Public Domain (US Gov), ไม่จำกัดสิทธิ์ | **มีแล้ว** |
| **`GOLD_COT`** (CFTC Positioning)| [U.S. CFTC](https://www.cftc.gov) | File (Bulk ZIP / Web) | 2018–ปัจจุบัน / Weekly | Public Domain (US Gov), ไม่จำกัดสิทธิ์ | **มีแล้ว** |

---

### 4.1 Data request specification

| Field/Entity ที่ขอ | เหตุผลที่ต้องใช้ | ความถี่ | รูปแบบข้อมูล (Format/Type) | Volume | SLA (ความพร้อมข้อมูล) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`XAUUSD`** (OHLCV) | **Target Variable:** ราคา Spot Gold แท้จริง และคำนวณ Momentum/Volatility | Daily (17:00 NY) | CSV / Float64, Int64 | ~845 KB (5,000 แถว) | T+0 หลังปิดตลาดนิวยอร์ก (~05:00 น. TH) |
| **`XAGUSD`** (OHLCV) | **Peer Asset:** คู่แฝดโลหะมีค่า คำนวณ Gold/Silver Ratio และ Lead-Lag Signals | Daily (17:00 NY) | CSV / Float64, Int64 | ~835 KB (5,000 แถว) | T+0 หลังปิดตลาดนิวยอร์ก (~05:00 น. TH) |
| **`^GSPC`** (OHLCV) | **Equity Sentiment:** สภาวะ Risk-on ในตลาดหุ้นเทียบกับ Safe-haven Gold | Daily | CSV / Float64 | ~5.3 MB (24,800+ แถว) | T+0 หลังปิดตลาดหุ้นสหรัฐฯ (~04:30 น. TH) |
| **`^VIX`** (Close) | **Market Fear Index:** ชี้วัดความตื่นตระหนก เมื่อหุ้นตกแรงเงินมักไหลเข้าทองคำ | Daily | CSV / Float64 | ~1.9 MB (9,200+ แถว) | T+0 หลังปิดตลาดสหรัฐฯ (~04:30 น. TH) |
| **`DX-Y.NYB`** (Close) | **Currency Factor:** ค่าเงินดอลลาร์สหรัฐฯ มีสหสัมพันธ์ผกผันโดยตรงกับทองคำ | Daily | CSV / Float64 | ~3.0 MB (14,100+ แถว) | T+0 หลังปิดตลาดนิวยอร์ก (~05:00 น. TH) |
| **`DFII10`** (Value) | **Opportunity Cost:** ดอกเบี้ยแท้จริง 10 ปี (TIPS) ต้นทุนค่าเสียโอกาสถือทอง | Daily | CSV / Float64 | ~383 KB (6,191 แถว) | T+1 ช่วงเย็นนิวยอร์ก (~04:00 น. TH วันถัดไป) |
| **`DFF`** (Value) | **Monetary Policy:** ดอกเบี้ยนโยบายเฟด สะท้อนทิศทางสภาพคล่องและวงจรดอกเบี้ย | Daily | CSV / Float64 | ~1.5 MB (26,000+ แถว) | T+1 ช่วงเช้านิวยอร์ก (~20:00 น. TH วันถัดไป) |
| **`CPIAUCSL`** (Value) | **Inflation Benchmark:** ดัชนีเงินเฟ้อ CPI สะท้อนบทบาท Inflation Hedge | Monthly | CSV / Float64 | ~62 KB (945 แถว) | กลางเดือนถัดไป (ประกาศตามปฏิทิน BLS) |
| **`GOLD_COT`** (Positions) | **Smart Money Flow:** สถานะสุทธิสัญญาฟิวเจอร์สของกองทุนเก็งกำไรรายใหญ่ | Weekly | CSV / Int64 | ~74 KB (456 แถว) | T+3 (ประกาศทุกวันศุกร์ 15:30 น. NY / เสาร์เช้า TH) |

---

## 5. วิธีสั่งรัน Pipeline

```bash
# รันครบวงจร (Ingest 9 ชุด -> Clean 4 ตาราง -> Load เข้า DB)
python src/quant/data/pipeline/run_pipeline.py

# รันเฉพาะ Clean ข้อมูลดิบที่มีอยู่แล้ว
PYTHONPATH=src .venv/bin/python -m quant.data.pipeline.clean_pipeline

# รันทดสอบ Unit Tests ของ Pipeline
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -q
```
