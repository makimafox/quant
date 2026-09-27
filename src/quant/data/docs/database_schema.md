# PostgreSQL warehouse: current schema and usage

Warehouse service: `postgres-warehouse` ใน `docker-compose.yml`; host จากเครื่องนี้ `127.0.0.1:5433`, database/user/password ใช้ค่า `WAREHOUSE_DB`, `WAREHOUSE_USER`, `WAREHOUSE_PASSWORD` ใน `.env`. เปิดเฉพาะ warehouse ด้วย `docker compose up -d --no-build postgres-warehouse`.

`src/quant/data/pipeline/db_loader.py` โหลด 4 CSV ใน `src/quant/data/cleaned/` ลง staging tables, ตรวจ schema/count/key/null แล้วสลับ 4 ตาราง active ภายใน PostgreSQL transaction เดียว หากตรวจไม่ผ่านจะ rollback โดยไม่เผยแพร่ตารางใหม่.

| Table | PK | CSV | Rows (snapshot) | Null policy / use |
| :--- | :--- | :--- | ---: | :--- |
| `market_prices` | `(symbol, trade_date)` | `cleaned_market_prices.csv` | 61,267 | Original OHLCV (5 assets: `GC=F`, `SI=F`, `^GSPC`, `^VIX`, `DX-Y.NYB`); quality flags |
| `macro_indicators` | `(series_id, obs_date)` | `cleaned_macro_indicators.csv` | 33,519 | FRED 3 series (`DFII10`, `DFF`, `CPIAUCSL`); `value` nullable: 255 source-missing cells |
| `cot_positioning` | `(commodity, report_date)` | `cleaned_cot_positioning.csv` | 455 | COT ทองคำรายสัปดาห์; Position counts nullable, no null in current snapshot |
| `quant_daily_features` | `trade_date` | `quant_daily_features.csv` | 2,522 | Complete-case EDA & feature table; 30 columns, 0 null cells |

---

## Field dictionary

### `market_prices`

- `trade_date DATE`, `symbol VARCHAR(32)`: Composite Primary Key
- `open`, `high`, `low`, `close`, `adj_close DOUBLE PRECISION`: ข้อมูลราคาตามหน่วยต้นทาง
- `volume BIGINT`: ปริมาณสัญญาซื้อขาย (หรือ unreported สำหรับ index)
- `price_status VARCHAR(32)`: สถานะราคา (`observed`, `invalid_close`)
- `ohlc_valid BOOLEAN`: ตรวจสอบ `high >= max(open, close)` และ `low <= min(open, close)`
- `volume_status VARCHAR(32)`: `observed`, `zero_reported`, `missing`, `index_volume_unreported`, `not_applicable`
- `source_timestamp_th VARCHAR(32)`: Raw UTC timestamp แปลงเป็นเวลาไทย (+07:00)

### `macro_indicators`

- `obs_date DATE`, `series_id VARCHAR(32)`: Composite Primary Key (`DFII10`, `DFF`, `CPIAUCSL`)
- `value DOUBLE PRECISION NULL`: ค่าตัวเลขตัวชี้วัดเศรษฐกิจ
- `value_status VARCHAR(32)`: `observed` หรือ `source_missing`

### `cot_positioning`

- `commodity VARCHAR(32)`, `report_date DATE`: Composite Primary Key (`commodity = 'GOLD'`)
- `open_interest`, `net_speculative_position`, `noncomm_long`, `noncomm_short`, `noncomm_spread`, `comm_long`, `comm_short`, `reportable_long`, `reportable_short`, `nonreportable_long`, `nonreportable_short BIGINT NULL`: สัญญาสถานะของกลุ่มผู้เล่นสถาบัน/รายย่อย

### `quant_daily_features` (30 Columns)

ตารางรวมฟีเจอร์รายวันยึดปฏิทินวันซื้อขายของ Gold Futures (`GC=F`) เป็นหลัก:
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

## Query ตรวจสอบความถูกต้องหลังโหลดเข้า Database

```sql
SELECT COUNT(*) AS market_rows, COUNT(DISTINCT symbol) AS symbols FROM market_prices;
-- Expect: 61,267 rows, 5 symbols

SELECT COUNT(*) AS macro_rows, COUNT(*) FILTER (WHERE value IS NULL) AS missing_values FROM macro_indicators;
-- Expect: 33,519 rows, 255 missing values

SELECT COUNT(*) AS cot_rows FROM cot_positioning;
-- Expect: 455 rows

SELECT COUNT(*) AS feature_rows, COUNT(*) FILTER (WHERE gold_close IS NULL) AS missing_gold_close FROM quant_daily_features;
-- Expect: 2,522 rows, 0 missing
```
