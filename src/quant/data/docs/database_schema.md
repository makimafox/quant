# PostgreSQL warehouse: current schema and usage

> Schema below is the **active loader contract**, verified in PostgreSQL on 2026-09-27 after transactional replacement. Before replacement the warehouse held an older 32-source schema (features 74 columns/2,522 rows; market 92,227; macro 176,810; COT 455). `gold_model_ready` remains a separate legacy table and is **not** refreshed by this load.

Warehouse service: `postgres-warehouse` ใน `docker-compose.yml`; host จากเครื่องนี้ `127.0.0.1:5433`, database/user/password ใช้ค่า `WAREHOUSE_DB`, `WAREHOUSE_USER`, `WAREHOUSE_PASSWORD` ใน `.env`. เปิดเฉพาะ warehouse ด้วย `docker compose up -d --no-build postgres-warehouse`.

`src/quant/data/pipeline/db_loader.py` โหลด 4 CSV ใน `src/quant/data/cleaned/` ลง staging tables, ตรวจ schema/count/key/null แล้วสลับ 4 ตาราง active ภายใน PostgreSQL transaction เดียว พร้อมสร้าง analytical view ใหม่ หากตรวจไม่ผ่านจะ rollback โดยไม่เผยแพร่ตารางใหม่. หลัง commit รอบนี้ตรวจ schema/count/null/date range/key set และ **ค่าทุกคอลัมน์ทุกแถว** เทียบ CSV ซ้ำและผ่านทั้ง 4 ตาราง

| Table | PK | CSV | Rows (snapshot) | Null policy / use |
| :--- | :--- | :--- | ---: | :--- |
| `market_prices` | `(symbol, trade_date)` | `cleaned_market_prices.csv` | manifest | Original OHLCV 5 assets: `XAUUSD`, `XAGUSD`, `^GSPC`, `^VIX`, `DX-Y.NYB`; quality flags; 0 null |
| `macro_indicators` | `(series_id, obs_date)` | `cleaned_macro_indicators.csv` | 6,381 | FRED 3 series; all native rows; 111 source-null `value` cells |
| `cot_positioning` | `(commodity, report_date)` | `cleaned_cot_positioning.csv` | manifest | COT ทองคำรายสัปดาห์; 0 null |
| `quant_daily_features` | `trade_date` | `quant_daily_features.csv` | 2,581 | Gold-session bounded-as-of EDA table; 45 columns, 0 null |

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
- `value DOUBLE PRECISION NULL`: ค่าที่รายงานจริง หรือ SQL `NULL` เมื่อ FRED มี row แต่ไม่รายงานค่า; CSV ใช้ช่องว่างซึ่ง pandas อ่านเป็น `NaN`
- `value_status VARCHAR(32) NOT NULL`: `observed` เมื่อ `value` มีตัวเลข, `source_missing` เมื่อ `value IS NULL`; 111 แถวยังอยู่ใน `quality/macro_source_missing.csv` เพื่อดูบริบทก่อน/หลัง
- `source VARCHAR(32)`, `ingested_at VARCHAR(64)`: source lineage และเวลาที่ ingest
- `source_obs_date DATE NOT NULL`: เท่ากับ `obs_date` ทุกแถวใน native-grain macro รวมแถว source-null; เป็นวันอ้างอิงของแถว ไม่ได้หมายความว่าแถวนั้นมีตัวเลขจริง ไม่เก็บ `age_days` ที่เป็น 0 ทุกแถวในตารางนี้; อายุของ feature ที่ reuse ดูใน wide
- `chk_macro_source_missing`: DB บังคับให้ `value IS NULL` ก็ต่อเมื่อ `value_status='source_missing'`; สถานะอื่นที่ยอมรับมีเพียง `observed`

### `cot_positioning`

- `commodity VARCHAR(32)`, `report_date DATE`: Composite Primary Key (`commodity = 'GOLD'`)
- `market_name VARCHAR(64)`: ชื่อตลาดอ้างอิงสัญญา (`GOLD - COMMODITY EXCHANGE INC.`)
- `source VARCHAR(32)`: แหล่งที่มาของข้อมูล (`cftc`)
- `ingested_at VARCHAR(64)`: บันทึก Timestamp (UTC) ที่ดึงข้อมูลจาก API ต้นทาง
- `open_interest`, `net_speculative_position`, `noncomm_long`, `noncomm_short`, `noncomm_spread`, `comm_long`, `comm_short`, `reportable_long`, `reportable_short`, `nonreportable_long`, `nonreportable_short BIGINT NOT NULL`: สัญญาสถานะของกลุ่มผู้เล่นสถาบัน/รายย่อย

### `quant_daily_features` (45 Columns)

ตารางรวมฟีเจอร์รายวันยึดปฏิทินวันซื้อขายของ Spot Gold (`XAUUSD`) เป็นหลัก:
- **Keys & Core Measurements (8):**
  - `gold_close` เป็น gold price จริงของ `trade_date` (ยังไม่ได้กำหนด target/horizon); `silver_close`, `sp500_close`, `vix_close`, `dxy_close` เป็น close ของ source session ล่าสุดที่ผ่าน cap ไม่จำเป็นต้องเป็น session วันเดียวกัน
  - `fed_funds_rate`, `real_yield_10y`, `cpi`
- **Returns (2):**
  - `gold_return_1d` คำนวณบน gold sessions; `sp500_return_1d` คำนวณบน S&P sessions และในวัน S&P ปิดหมายถึง return ของ session ล่าสุด ไม่ใช่ zero return ของวันนั้น
- **Quality & Availability Metadata (5):**
  - `gold_volume_status`, `gold_ohlc_valid`, `market_availability_status`, `outlier_review_status`, `feature_status`
- **FRED Provenance Columns (13):**
  - `<prefix>_obs_date DATE`, `<prefix>_age_days BIGINT`, `<prefix>_is_carried BOOLEAN`, `<prefix>_availability_status VARCHAR` สำหรับ `fed_funds_rate`, `real_yield_10y`, `cpi`
  - `cpi_skipped_null_period BOOLEAN`; month lag ยังคำนวณภายใน pipeline เพื่อบังคับ cap ≤2 เดือน แต่ไม่เก็บเป็นคอลัมน์ในตารางนี้
- **Market Provenance (16):** `<feature>_obs_date DATE`, `<feature>_age_days BIGINT`, `<feature>_is_carried BOOLEAN`, `<feature>_availability_status VARCHAR` สำหรับ `silver_close`, `sp500_close`, `vix_close`, `dxy_close`; ทุกรายการ carry ตรวจได้ใน `quality/market_asof_uses.csv`

`market_availability_status`/`*_availability_status` และ `feature_status` ระบุชัดว่าข้อมูลยังไม่ผ่านการยืนยันเวลา bar close, publication time หรือ vintage; ตารางนี้ใช้ทำ EDA ไม่ใช่ PIT-safe backtest

---

## Database Optimizations & Performance Indexes

เพื่อช่วย query แบบช่วงเวลาและสินทรัพย์ loader สร้าง B-Tree Indexes และ Analytical View (ยังไม่มี benchmark latency ของเครื่องนี้):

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
    f.sp500_close, f.sp500_close_obs_date, f.sp500_close_age_days, f.sp500_close_is_carried,
    f.vix_close, f.vix_close_obs_date, f.vix_close_is_carried,
    f.dxy_close, f.dxy_close_obs_date, f.dxy_close_is_carried,
    f.fed_funds_rate,
    f.real_yield_10y, f.real_yield_10y_obs_date, f.real_yield_10y_is_carried,
    f.cpi, f.cpi_obs_date, f.cpi_skipped_null_period,
    f.gold_return_1d, f.sp500_return_1d, f.feature_status
FROM quant_daily_features f;
```

---

## Query ตรวจสอบความถูกต้องหลังโหลดเข้า Database

```sql
SELECT COUNT(*) AS market_rows, COUNT(DISTINCT symbol) AS symbols FROM market_prices;
-- Expect: 5 symbols (XAUUSD, XAGUSD, ^GSPC, ^VIX, DX-Y.NYB); row count from manifest

SELECT COUNT(*) AS macro_rows, COUNT(*) FILTER (WHERE value IS NULL) AS missing_values,
       COUNT(*) FILTER (WHERE value_status <> 'observed') AS non_observed_rows
FROM macro_indicators;
-- Expect after reload: 6,381 rows, 111 missing, 111 non-observed; all missing rows must have value_status='source_missing'

SELECT COUNT(*) AS cot_rows FROM cot_positioning;
-- Expect: 522 rows for 2026-09-27 snapshot; confirm against manifest after rerun

SELECT COUNT(*) AS feature_rows, COUNT(*) FILTER (WHERE gold_close IS NULL) AS missing_gold_close,
       COUNT(*) FILTER (WHERE sp500_close_is_carried) AS sp500_asof_days
FROM quant_daily_features;
-- Verified: 2,581 rows, 0 missing gold close, 68 S&P as-of days
```
