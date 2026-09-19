# PostgreSQL Database Schema & Data Dictionary

เอกสารอธิบายโครงสร้างตาราง (Database Schemas), Data Dictionary, Data Types, Constraints, และตัวอย่างการ Query สำหรับ Quant Researchers และ Data Scientists

> [!NOTE]
> **ข้อมูลการเชื่อมต่อ PostgreSQL Warehouse Container:**
> - **Host:** `127.0.0.1` หรือ `localhost`
> - **Port:** `5433`
> - **Database:** `quant_warehouse`
> - **Username:** `quant`
> - **Password:** `quant_password`
> - **Connection String:** `postgresql://quant:quant_password@127.0.0.1:5433/quant_warehouse`

---

## สรุปภาพรวมตารางทั้งหมด (Tables Overview)

```mermaid
erDiagram
    QUANT_DAILY_FEATURES {
        DATE trade_date PK
        FLOAT gold_close
        BIGINT gold_volume
        FLOAT sp500_close
        FLOAT fed_funds_rate
        FLOAT treasury_10y
        FLOAT real_yield_10y
        FLOAT yield_curve_10y_2y
        BIGINT gold_cot_net_spec
        FLOAT gold_return_1d
    }

    MARKET_PRICES {
        VARCHAR symbol PK
        DATE trade_date PK
        FLOAT open
        FLOAT high
        FLOAT low
        FLOAT close
        FLOAT adj_close
        BIGINT volume
    }

    MACRO_INDICATORS {
        VARCHAR series_id PK
        DATE obs_date PK
        FLOAT value
    }

    COT_POSITIONING {
        VARCHAR commodity PK
        DATE report_date PK
        BIGINT open_interest
        BIGINT net_speculative_position
        BIGINT noncomm_long
        BIGINT noncomm_short
    }
```

| Table Name | ประเภทข้อมูล | Primary Key | แหล่งที่มา (CSV) | จำนวนแถว | วัตถุประสงค์การใช้งาน |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`quant_daily_features`** | Master Wide Table | `trade_date` | `quant_daily_features.csv` | **6,538** | 🎯 **ตารางหลักสำหรับ ML/EDA** รวมทุก Features ไม่มีค่าว่าง (Zero NaNs) |
| **`market_prices`** | Granular OHLCV | `(symbol, trade_date)` | `cleaned_market_prices.csv` | **92,226** | ราคาเปิด-ปิด-สูงสุด-ต่ำสุด รายวันแยกตามแต่ละสินทรัพย์ 10 ตัว |
| **`macro_indicators`** | Macro Long Table | `(series_id, obs_date)` | `cleaned_macro_indicators.csv` | **176,806** | ตัวชี้วัดเศรษฐกิจจาก FRED 21 ตัวย้อนหลังรายวัน/รายเดือน |
| **`cot_positioning`** | Sentiment / Positioning | `(commodity, report_date)` | `cleaned_cot_positioning.csv` | **455** | ข้อมูลสถานะการเก็งกำไรและ Open Interest ทองคำจาก CFTC |

---

## 1. ตาราง `quant_daily_features` (Master Analytical Dataset)

ตารางนี้เป็น **Wide Table รายวัน** ที่เกิดจากการนำราคาสินทรัพย์หลัก, ตัวเลขเศรษฐกิจ, และ Sentiment มาจัดเรียงตามวันเปิดทำการของตลาดทองคำ (`trade_date`) พร้อมทำ Forward-fill ปิด Gap วันหยุด และคำนวณ Derived Signals ไว้ล่วงหน้า

- **Primary Key:** `trade_date` (DATE)
- **Index:** `idx_features_trade_date` (B-Tree on `trade_date`)

### Data Dictionary

| Column Name | PostgreSQL Type | Nullable | คำอธิบาย | ตัวอย่างข้อมูล |
| :--- | :---: | :---: | :--- | :--- |
| **`trade_date`** | `DATE` | ❌ No | วันที่ซื้อขาย (Primary Key) | `2026-09-18` |
| **`gold_close`** | `DOUBLE PRECISION` | ❌ No | ราคาปิดสัญญาทองคำล่วงหน้า (Gold Futures - GC=F) | `4424.8999` |
| **`gold_volume`** | `BIGINT` | ❌ No | ปริมาณซื้อขายสัญญาทองคำ | `184520` |
| **`sp500_close`** | `DOUBLE PRECISION` | ❌ No | ดัชนี S&P 500 (^GSPC) | `7650.50` |
| **`sp500_volume`** | `BIGINT` | ❌ No | ปริมาณการซื้อขาย S&P 500 | `3450210000` |
| **`silver_close`** | `DOUBLE PRECISION` | ❌ No | ราคาปิดแร่เงิน (Silver Futures - SI=F) | `31.45` |
| **`silver_volume`** | `BIGINT` | ❌ No | ปริมาณซื้อขายแร่เงิน | `45210` |
| **`copper_close`** | `DOUBLE PRECISION` | ❌ No | ราคาปิดทองแดง (Copper - HG=F) | `4.32` |
| **`copper_volume`** | `BIGINT` | ❌ No | ปริมาณซื้อขายทองแดง | `23100` |
| **`crude_oil_close`**| `DOUBLE PRECISION` | ❌ No | น้ำมันดิบ WTI (CL=F) | `72.50` |
| **`crude_oil_volume`**| `BIGINT` | ❌ No | ปริมาณซื้อขาย WTI | `254100` |
| **`brent_oil_close`**| `DOUBLE PRECISION` | ❌ No | น้ำมันดิบ Brent (BZ=F) | `76.20` |
| **`natgas_close`** | `DOUBLE PRECISION` | ❌ No | ก๊าซธรรมชาติ (Natural Gas - NG=F) | `2.85` |
| **`vix_close`** | `DOUBLE PRECISION` | ❌ No | ดัชนีความผันผวน CBOE VIX (^VIX) | `14.25` |
| **`dxy_close`** | `DOUBLE PRECISION` | ❌ No | ดัชนีดอลลาร์สหรัฐ (U.S. Dollar Index - DX-Y) | `102.30` |
| **`fed_funds_rate`**| `DOUBLE PRECISION` | ❌ No | อัตราดอกเบี้ย Fed Funds Rate (DFF) (%) | `3.88` |
| **`treasury_2y`** | `DOUBLE PRECISION` | ❌ No | อัตราผลตอบแทนพันธบัตรสหรัฐ 2 ปี (DGS2) (%) | `4.67` |
| **`treasury_10y`** | `DOUBLE PRECISION` | ❌ No | อัตราผลตอบแทนพันธบัตรสหรัฐ 10 ปี (DGS10) (%) | `4.94` |
| **`real_yield_10y`**| `DOUBLE PRECISION` | ❌ No | Real Yield 10 ปี (DFII10 - TIPS) (%) | `1.85` |
| **`corp_bond_spread`**| `DOUBLE PRECISION`| ❌ No | สเปรดหุ้นกู้ภาคเอกชน (BAMLC0A0CM) | `1.15` |
| **`high_yield_spread`**| `DOUBLE PRECISION`| ❌ No | สเปรดหุ้นกู้ผลตอบแทนสูง (BAMLH0A0HYM2) | `3.45` |
| **`bbb_corp_spread`**| `DOUBLE PRECISION` | ❌ No | สเปรดหุ้นกู้ Investment Grade BBB | `1.30` |
| **`financial_stress_index`**| `DOUBLE PRECISION`| ❌ No | ดัชนีความตึงเครียดทางการเงิน St. Louis (STLFSI4) | `-0.42` |
| **`cpi`** | `DOUBLE PRECISION` | ❌ No | ดัชนีราคาผู้บริโภค (CPIAUCSL) Point-in-Time | `314.50` |
| **`pce_price_index`**| `DOUBLE PRECISION` | ❌ No | ดัชนีราคาการใช้จ่ายบริโภคส่วนบุคคล (PCEPI) | `125.80` |
| **`unemployment_rate`**| `DOUBLE PRECISION`| ❌ No | อัตราการว่างงานสหรัฐฯ (UNRATE) (%) | `4.1` |
| **`m2_money_supply`**| `DOUBLE PRECISION`| ❌ No | ปริมาณเงินในระบบ M2 (M2SL) (พันล้าน USD) | `21450.2` |
| **`gold_cot_net_spec`**| `BIGINT` | ❌ No | สถานะ Net สัญญาฝั่งเก็งกำไรทองคำ (Non-commercial Long - Short) | `245100` |
| **`gold_cot_open_interest`**| `BIGINT` | ❌ No | จำนวนสัญญาคงค้างทั้งหมดในตลาดทองคำ | `512000` |
| **`yield_curve_10y_2y`**| `DOUBLE PRECISION`| ❌ No | ส่วนต่างอัตราผลตอบแทนพันธบัตร (10Y Yield - 2Y Yield) | `0.27` |
| **`gold_return_1d`** | `DOUBLE PRECISION` | ❌ No | อัตราผลตอบแทนทองคำ 1 วัน (Percentage Change) | `0.0057` |
| **`sp500_return_1d`**| `DOUBLE PRECISION` | ❌ No | อัตราผลตอบแทน S&P 500 1 วัน (Percentage Change) | `0.0028` |
| **`updated_at`** | `TIMESTAMPTZ` | ❌ No | เวลาอัปเดตข้อมูลเข้าฐานข้อมูล | `2026-09-19 12:30:15+00` |

---

## 2. ตาราง `market_prices` (Granular Market OHLCV)

เก็บราคาละเอียดระดับ OHLCV ย้อนหลังของ 10 สินทรัพย์: `GC=F`, `^GSPC`, `ES=F`, `SI=F`, `HG=F`, `CL=F`, `BZ=F`, `NG=F`, `^VIX`, `DX-Y.NYB`

- **Composite Primary Key:** `(symbol, trade_date)`
- **Index:** `idx_market_sym_date` (B-Tree on `symbol, trade_date`)

### Data Dictionary

| Column Name | PostgreSQL Type | Nullable | คำอธิบาย | ตัวอย่างข้อมูล |
| :--- | :---: | :---: | :--- | :--- |
| **`symbol`** | `VARCHAR(32)` | ❌ No | สัญลักษณ์ Ticker สินทรัพย์ (PK) | `GC=F` |
| **`trade_date`** | `DATE` | ❌ No | วันที่ซื้อขาย (PK) | `2026-09-18` |
| **`open`** | `DOUBLE PRECISION` | ✔️ Yes | ราคาเปิด | `4401.50` |
| **`high`** | `DOUBLE PRECISION` | ✔️ Yes | ราคาสูงสุดของวัน | `4435.20` |
| **`low`** | `DOUBLE PRECISION` | ✔️ Yes | ราคาต่ำสุดของวัน | `4398.10` |
| **`close`** | `DOUBLE PRECISION` | ✔️ Yes | ราคาปิด | `4424.90` |
| **`adj_close`** | `DOUBLE PRECISION` | ✔️ Yes | ราคาปิดปรับสิทธิ์ | `4424.90` |
| **`volume`** | `BIGINT` | ✔️ Yes | ปริมาณการซื้อขาย | `184520` |

---

## 3. ตาราง `macro_indicators` (FRED Macroeconomic Series)

เก็บบันทึกข้อมูลตัวชี้วัดเศรษฐกิจรายตัว 21 Series จาก Federal Reserve Economic Data (FRED)

- **Composite Primary Key:** `(series_id, obs_date)`
- **Index:** `idx_macro_series_date` (B-Tree on `series_id, obs_date`)

### Data Dictionary

| Column Name | PostgreSQL Type | Nullable | คำอธิบาย | ตัวอย่างข้อมูล |
| :--- | :---: | :---: | :--- | :--- |
| **`series_id`** | `VARCHAR(32)` | ❌ No | รหัส Series ของ FRED (เช่น `DGS10`, `DFF`, `CPIAUCSL`) | `DGS10` |
| **`obs_date`** | `DATE` | ❌ No | วันที่สังเกตการณ์ / วันที่ประกาศข้อมูล (PK) | `2026-09-18` |
| **`value`** | `DOUBLE PRECISION` | ✔️ Yes | ค่าของตัวชี้วัด ณ วันนั้น | `4.94` |

#### รายการ Series ID สำคัญ:
- **ดอกเบี้ยและ Yields:** `DFF` (Fed Funds), `DGS2` (2Y), `DGS10` (10Y), `DFII10` (10Y Real Yield), `DGS30` (30Y)
- **เงินเฟ้อ & เศรษฐกิจ:** `CPIAUCSL` (CPI), `PCEPI` (PCE), `UNRATE` (Unemployment), `M2SL` (M2 Money Supply)
- **ความเสี่ยง & เครดิต:** `STLFSI4` (Financial Stress Index), `BAMLC0A0CM` (Corp Spread), `BAMLH0A0HYM2` (High Yield Spread)

---

## 4. ตาราง `cot_positioning` (CFTC Commitments of Traders)

เก็บข้อมูลสถานะการถือครองสัญญาฟิวเจอร์สทองคำของกลุ่มผู้เล่นในตลาด (Commercial vs. Non-Commercial) ทุกสัปดาห์จาก CFTC

- **Composite Primary Key:** `(commodity, report_date)`
- **Index:** `idx_cot_date` (B-Tree on `commodity, report_date`)

### Data Dictionary

| Column Name | PostgreSQL Type | Nullable | คำอธิบาย | ตัวอย่างข้อมูล |
| :--- | :---: | :---: | :--- | :--- |
| **`commodity`** | `VARCHAR(32)` | ❌ No | ชื่อสินค้าโภคภัณฑ์ (PK) | `GOLD` |
| **`report_date`** | `DATE` | ❌ No | วันที่รายงาน (ทุกวันอังคาร) (PK) | `2026-09-15` |
| **`open_interest`** | `BIGINT` | ✔️ Yes | จำนวนสัญญาคงค้างทั้งหมด (Open Interest) | `512450` |
| **`net_speculative_position`** | `BIGINT` | ✔️ Yes | สัญญา Long ลบ Short ของนักเก็งกำไรรายใหญ่ | `245100` |
| **`noncomm_long`** | `BIGINT` | ✔️ Yes | สัญญา Long ของกลุ่ม Non-Commercial (Hedge Funds/Speculators) | `310200` |
| **`noncomm_short`** | `BIGINT` | ✔️ Yes | สัญญา Short ของกลุ่ม Non-Commercial | `65100` |
| **`noncomm_spread`**| `BIGINT` | ✔️ Yes | สัญญา Spreading ของกลุ่ม Non-Commercial | `45100` |
| **`comm_long`** | `BIGINT` | ✔️ Yes | สัญญา Long ของกลุ่ม Commercial (เหมืองทอง/ผู้ผลิต) | `85200` |
| **`comm_short`** | `BIGINT` | ✔️ Yes | สัญญา Short ของกลุ่ม Commercial (Hedgers) | `342100` |
| **`reportable_long`** | `BIGINT` | ✔️ Yes | รวมสัญญา Long ที่ต้องรายงาน | `395400` |
| **`reportable_short`**| `BIGINT` | ✔️ Yes | รวมสัญญา Short ที่ต้องรายงาน | `407200` |
| **`nonreportable_long`**| `BIGINT` | ✔️ Yes | สัญญา Long ของรายย่อย (Retail) | `117050` |
| **`nonreportable_short`**| `BIGINT`| ✔️ Yes | สัญญา Short ของรายย่อย (Retail) | `105250` |

---

## 5. ตัวอย่าง SQL Queries สำหรับ Data Scientists

### 1) ดึงตาราง Master ไปเทรน Machine Learning
```sql
SELECT 
    trade_date,
    gold_close,
    gold_return_1d,
    real_yield_10y,
    yield_curve_10y_2y,
    vix_close,
    dxy_close,
    gold_cot_net_spec
FROM quant_daily_features
WHERE trade_date >= '2015-01-01'
ORDER BY trade_date ASC;
```

### 2) คำนวณ Moving Average ของราคาทองคำ
```sql
SELECT 
    trade_date,
    close AS gold_price,
    AVG(close) OVER(ORDER BY trade_date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS ma20,
    AVG(close) OVER(ORDER BY trade_date ROWS BETWEEN 49 PRECEDING AND CURRENT ROW) AS ma50,
    AVG(close) OVER(ORDER BY trade_date ROWS BETWEEN 199 PRECEDING AND CURRENT ROW) AS ma200
FROM market_prices
WHERE symbol = 'GC=F' AND trade_date >= '2022-01-01'
ORDER BY trade_date ASC;
```

### 3) ตรวจสอบความสัมพันธ์ระหว่าง Real Yield กับราคาทองคำ
```sql
SELECT 
    f.trade_date,
    f.gold_close,
    f.real_yield_10y,
    f.dxy_close
FROM quant_daily_features f
WHERE f.real_yield_10y IS NOT NULL
ORDER BY f.trade_date DESC
LIMIT 100;
```
