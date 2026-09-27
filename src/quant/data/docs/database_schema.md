# PostgreSQL warehouse: current schema and usage

Warehouse service: `postgres-warehouse` ใน `docker-compose.yml`; host จากเครื่องนี้ `127.0.0.1:5433`, database/user/password ใช้ค่า `WAREHOUSE_DB`, `WAREHOUSE_USER`, `WAREHOUSE_PASSWORD` ใน `.env`. เปิดเฉพาะ warehouse ด้วย `docker compose up -d --no-build postgres-warehouse`.

`src/quant/data/pipeline/db_loader.py` โหลด 4 CSV ใน `src/quant/data/cleaned/` ลง staging tables, ตรวจ schema/count/key/null แล้วสลับ 4 ตาราง active ภายใน PostgreSQL transaction เดียว หากตรวจไม่ผ่านจะ rollback โดยไม่เผยแพร่ตารางใหม่.

| Table | PK | CSV | Rows (snapshot) | Null policy / use |
| :--- | :--- | :--- | ---: | :--- |
| `market_prices` | `(symbol, trade_date)` | `cleaned_market_prices.csv` | 58,205 | Original OHLCV (5 assets: `XAUUSD` [Spot Gold], `XAGUSD` [Spot Silver], `^GSPC`, `^VIX`, `DX-Y.NYB`); quality flags |
| `macro_indicators` | `(series_id, obs_date)` | `cleaned_macro_indicators.csv` | 33,531 | FRED 3 series (`DFII10`, `DFF`, `CPIAUCSL`); `value` nullable: 255 source-missing cells |
| `cot_positioning` | `(commodity, report_date)` | `cleaned_cot_positioning.csv` | 456 | COT ทองคำรายสัปดาห์; Position counts nullable, no null in current snapshot |
| `quant_daily_features` | `trade_date` | `quant_daily_features.csv` | 2,528 | Complete-case EDA & feature table; 30 columns, 0 null cells |

---

## Field dictionary

### `market_prices`

- `trade_date DATE`, `symbol VARCHAR(32)`: Composite Primary Key
- `open`, `high`, `low`, `close`, `adj_close DOUBLE PRECISION`: ข้อมูลราคาตามหน่วยต้นทาง
- `volume BIGINT`: ปริมาณสัญญาซื้อขาย (หรือ unreported สำหรับ index)
- `price_status VARCHAR(32)`: สถานะราคา (`observed`, `invalid_close`)
- `ohlc_valid BOOLEAN`: ตรวจสอบ `high >= max(open, close)` และ `low <= min(open, close)`
- `volume_status VARCHAR(32)`: `observed`, `zero_reported`, `missing`, `index_volume_unreported`, `not_applicable`
- `source VARCHAR(32)`: แหล่งที่มาของข้อมูล (`tradingview`, `yfinance`)
- `source_timestamp_th VARCHAR(32)`: Raw UTC timestamp แปลงเป็นเวลาไทย (+07:00)
- `ingested_at VARCHAR(64)`: บันทึก Timestamp (UTC) ที่ดึงข้อมูลจาก API ต้นทาง

### `macro_indicators`

- `obs_date DATE`, `series_id VARCHAR(32)`: Composite Primary Key (`DFII10`, `DFF`, `CPIAUCSL`)
- `value DOUBLE PRECISION NULL`: ค่าตัวเลขตัวชี้วัดเศรษฐกิจ
- `value_status VARCHAR(32)`: `observed` หรือ `source_missing`
- `source VARCHAR(32)`: แหล่งที่มาของข้อมูล (`fred`)
- `ingested_at VARCHAR(64)`: บันทึก Timestamp (UTC) ที่ดึงข้อมูลจาก API ต้นทาง

### `cot_positioning`

- `commodity VARCHAR(32)`, `report_date DATE`: Composite Primary Key (`commodity = 'GOLD'`)
- `market_name VARCHAR(64)`: ชื่อตลาดอ้างอิงสัญญา (`GOLD - COMMODITY EXCHANGE INC.`)
- `source VARCHAR(32)`: แหล่งที่มาของข้อมูล (`cftc`)
- `ingested_at VARCHAR(64)`: บันทึก Timestamp (UTC) ที่ดึงข้อมูลจาก API ต้นทาง
- `open_interest`, `net_speculative_position`, `noncomm_long`, `noncomm_short`, `noncomm_spread`, `comm_long`, `comm_short`, `reportable_long`, `reportable_short`, `nonreportable_long`, `nonreportable_short BIGINT NULL`: สัญญาสถานะของกลุ่มผู้เล่นสถาบัน/รายย่อย

### `quant_daily_features` (30 Columns)

ตารางรวมฟีเจอร์รายวันยึดปฏิทินวันซื้อขายของ Spot Gold (`XAUUSD`) เป็นหลัก:
- **Keys & Core Measurements (8):**
  - `gold_close` (Target Gold Price), `silver_close`, `sp500_close`, `vix_close`, `dxy_close`
  - `fed_funds_rate`, `real_yield_10y`, `cpi`
- **Returns (2):**
  - `gold_return_1d`, `sp500_return_1d`
- **Quality & Availability Metadata (6):**
  - `gold_volume_status`, `gold_ohlc_valid`, `market_availability_status`, `outlier_review_status`, `feature_status`
- **FRED Provenance & Lag Columns (14):**
  - `<prefix>_obs_date DATE`, `<prefix>_age_days BIGINT`, `<prefix>_is_carried BOOLEAN`, `<prefix>_availability_status VARCHAR` สำหรับ `fed_funds_rate`, `real_yield_10y`, `cpi`
  - `cpi_skipped_null_period BOOLEAN`, `cpi_observation_month_lag BIGINT`

---

## Database Optimizations & Performance Indexes

เพื่อให้การเรียกดูข้อมูลสำหรับงาน EDA และ Time-Series Slicing ทำงานได้รวดเร็วระดับ Millisecond ตารางทั้งหมดได้รับการสร้าง B-Tree Indexes และ Analytical View:

```sql
-- Secondary Indexes สำหรับ Query กรองช่วงเวลาและสินทรัพย์
CREATE INDEX IF NOT EXISTS idx_market_prices_sym_date ON market_prices (symbol, trade_date);
CREATE INDEX IF NOT EXISTS idx_market_prices_date ON market_prices (trade_date);
CREATE INDEX IF NOT EXISTS idx_macro_indicators_series_date ON macro_indicators (series_id, obs_date);
CREATE INDEX IF NOT EXISTS idx_cot_positioning_rep_date ON cot_positioning (report_date);
CREATE INDEX IF NOT EXISTS idx_features_trade_date ON quant_daily_features (trade_date);

-- Analytical View สำหรับรัน EDA ครบวงจรในคำสั่งเดียว
CREATE OR REPLACE VIEW view_gold_eda_daily AS
SELECT
    f.trade_date,
    f.gold_close AS spot_gold_close,
    f.silver_close AS spot_silver_close,
    ROUND((f.gold_close / NULLIF(f.silver_close, 0))::numeric, 4) AS gold_silver_ratio,
    f.sp500_close,
    f.vix_close,
    f.dxy_close,
    f.fed_funds_rate,
    f.real_yield_10y,
    f.cpi,
    f.gold_return_1d,
    f.sp500_return_1d
FROM quant_daily_features f;
```

---

## Query ตรวจสอบความถูกต้องหลังโหลดเข้า Database

```sql
SELECT COUNT(*) AS market_rows, COUNT(DISTINCT symbol) AS symbols FROM market_prices;
-- Expect: 58,205 rows, 5 symbols (XAUUSD, XAGUSD, ^GSPC, ^VIX, DX-Y.NYB)

SELECT COUNT(*) AS macro_rows, COUNT(*) FILTER (WHERE value IS NULL) AS missing_values FROM macro_indicators;
-- Expect: 33,531 rows, 255 missing values

SELECT COUNT(*) AS cot_rows FROM cot_positioning;
-- Expect: 456 rows

SELECT COUNT(*) AS feature_rows, COUNT(*) FILTER (WHERE gold_close IS NULL) AS missing_gold_close FROM quant_daily_features;
-- Expect: 2,528 rows, 0 missing
```
