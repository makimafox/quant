# PostgreSQL warehouse: current schema and usage

Warehouse service: `postgres-warehouse` ใน `docker-compose.yml`; host จากเครื่องนี้ `127.0.0.1:5433`, database/user/password ใช้ค่า `WAREHOUSE_DB`, `WAREHOUSE_USER`, `WAREHOUSE_PASSWORD` ใน `.env`. อย่าใส่รหัสผ่านจริงลงเอกสารหรือ commit. เปิดเฉพาะ warehouse ด้วย `docker compose up -d --no-build postgres-warehouse`; Airflow ใช้ service `postgres` อีกตัวหนึ่ง คนละ DB/volume

`src/quant/data/pipeline/db_loader.py` โหลด 4 CSV ใน `src/quant/data/cleaned/` ลง staging tables, ตรวจ schema/count/key/null แล้วสลับ 4 ตาราง active ภายใน PostgreSQL transaction เดียว หากตรวจไม่ผ่านจะ rollback โดยไม่เผยแพร่ตารางใหม่. ตาราง active มี primary key ตามด้านล่าง; loader ไม่โหลด audit CSV. ยังไม่มี snapshot-version registry หรือ PIT availability registry ใน DB

| Table | PK | CSV | Rows (snapshot 2026-09-27) | Null policy / use |
| :--- | :--- | :--- | ---: | :--- |
| `market_prices` | `(symbol, trade_date)` | `cleaned_market_prices.csv` | 92,227 | Original OHLCV; quality flags |
| `macro_indicators` | `(series_id, obs_date)` | `cleaned_macro_indicators.csv` | 176,810 | `value` nullable: 7,204 source-missing cells |
| `cot_positioning` | `(commodity, report_date)` | `cleaned_cot_positioning.csv` | 455 | Position counts nullable, no null in current snapshot |
| `quant_daily_features` | `trade_date` | `quant_daily_features.csv` | 2,522 | EDA-only; 74 columns, 0 null cells; availability unverified |

## Field dictionary

### `market_prices`

`trade_date DATE`, `symbol VARCHAR(32)` เป็น session/key; `source_timestamp_th VARCHAR(32)` แสดง raw UTC timestamp ในเวลาไทย โดย **ไม่** เปลี่ยน session date หรืออ้างว่าเป็นเวลาปิดแท่ง; `open`, `high`, `low`, `close`, `adj_close DOUBLE PRECISION` เป็นหน่วยราคาต้นทางตาม symbol; `volume BIGINT` เป็นหน่วยต้นทาง (futures contracts หรือ source-specific index volume). `price_status VARCHAR(32)` ระบุ close ที่ใช้ได้หรือไม่ได้; `ohlc_valid BOOLEAN` ตรวจ high/low เทียบ OHLC เดิมโดยไม่แก้ราคา; `volume_status VARCHAR(32)` แยก observed, zero_reported, missing, invalid_negative. WTI close ติดลบอาจเป็น observed ได้

### `macro_indicators`

`obs_date DATE`, `series_id VARCHAR(32)` เป็น key; `value DOUBLE PRECISION NULL`, `value_status VARCHAR(32)` เป็น observed/source_missing. วันที่นี้เป็น observation period/date **ไม่ใช่** historical release timestamp. หน่วยของแต่ละ FRED series ต่างกัน; ตรวจ series metadata ก่อนนำมาเทียบ/รวม. ไม่มี `available_at` หรือ vintage ใน raw ปัจจุบัน; จึงยังไม่รองรับ revision-safe backtest

### `cot_positioning`

`commodity VARCHAR(32)`, `report_date DATE` เป็น key; `open_interest`, `net_speculative_position`, `noncomm_long`, `noncomm_short`, `noncomm_spread`, `comm_long`, `comm_short`, `reportable_long`, `reportable_short`, `nonreportable_long`, `nonreportable_short BIGINT NULL` เป็นจำนวนสัญญา. Net = noncomm long − short; negative net ถูกต้องได้. `report_date` ไม่ใช่ publication time

### `quant_daily_features`

`trade_date DATE` เป็น gold session label. Market close columns: `gold_close`, `sp500_close`, `silver_close`, `copper_close`, `crude_oil_close`, `brent_oil_close`, `natgas_close`, `vix_close`, `dxy_close`. Daily FRED: `fed_funds_rate`, `treasury_2y`, `treasury_10y`, `real_yield_10y`. Weekly/monthly FRED: `financial_stress_index`, `cpi`, `pce_price_index`, `unemployment_rate`, `m2_money_supply`. รวม 18 measurements. Derived: `yield_curve_10y_2y`, `gold_return_1d`, `sp500_return_1d`. Numeric columns เป็น `DOUBLE PRECISION NOT NULL` ในตารางนี้ (ไม่เปลี่ยนหน่วยหรือเติมเลข 0)

สำหรับ FRED ที่เลือก ทุก feature มี `<prefix>_obs_date DATE`, `<prefix>_age_days BIGINT`, `<prefix>_is_carried BOOLEAN`, `<prefix>_availability_status VARCHAR`; weekly/monthly มี `<prefix>_skipped_null_period BOOLEAN`; monthly มี `<prefix>_observation_month_lag BIGINT`. Treasury ใช้ carry ได้เฉพาะหนึ่ง gold session, อายุ ≤5 วัน และมี co-missing; weekly อายุ ≤14 วัน; monthly เดือนของ observation lag ≤2. มี `yield_curve_10y_2y_is_carried BOOLEAN` และ `_age_days BIGINT`, `gold_volume_status`, `gold_ohlc_valid`, `market_availability_status`, `outlier_review_status`, `feature_status`. ทุกคอลัมน์ของ wide เป็น `NOT NULL`; วันที่ไม่ผ่านถูกบันทึกใน `cleaned/quality/quant_daily_features_exclusions.csv` ไม่ใช่เติมค่าปลอม. ไม่มี historical release time/vintage จึง **ห้าม** ใช้การจัดแนวนี้เป็นหลักฐานว่า feature รู้ได้ทันเวลาจริง. `gold_model_ready` หากยังอยู่เป็นตาราง legacy ที่ไม่ได้โหลดหรืออัปเดตในรอบนี้

ฐานข้อมูลที่เคยรัน pipeline เก่าอาจยังมี `gold_model_ready` แต่ตารางนี้ไม่ได้สร้างหรือโหลดใน pipeline ปัจจุบัน; อย่านำจำนวนแถวเก่าไปตีความว่าเป็น snapshot ล่าสุด

## Query ตรวจหลัง load

```sql
SELECT COUNT(*) AS market_rows, COUNT(DISTINCT symbol) AS symbols FROM market_prices;
SELECT COUNT(*) AS macro_rows, COUNT(*) FILTER (WHERE value IS NULL) AS missing_values FROM macro_indicators;
SELECT COUNT(*) AS cot_rows FROM cot_positioning;
SELECT COUNT(*) AS exploratory_rows,
       COUNT(*) FILTER (WHERE gold_close IS NULL) AS missing_gold_close
FROM quant_daily_features;
```

Python client: `from quant.data import load_daily_features` อ่าน wide table แต่ไม่ควรใช้ทำ backtest แบบ PIT. กฎ cleaning, missing และข้อจำกัดเพิ่มเติมอยู่ใน [cleaning_policy_and_validation.md](cleaning_policy_and_validation.md)
