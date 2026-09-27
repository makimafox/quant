# Data Sources และ Data Lineage

เอกสารนี้อธิบายว่าโปรเจกต์ดึงข้อมูลอะไรจากที่ไหน เก็บข้อมูลไว้ที่ใด ผ่านการ clean อย่างไร และข้อมูลชุดใดเหมาะสำหรับใช้ทำ EDA/Modeling

## สรุปสั้น ๆ ก่อนอ่านรายละเอียด

คำว่า **32 ชุด** หมายถึงข้อมูลต้นทาง 32 series ที่อยู่ใน runtime catalog ไม่ได้หมายความว่าจะต้องมี cleaned table 32 ตาราง

```text
External APIs
    │
    ├── yfinance 10 series
    ├── FRED     21 series
    └── CFTC      1 series
          = 32 source series
    │
    ▼
Layer 1: 32 raw CSV files
    src/quant/data/raw/
    │
    ▼
Layer 2: 3 source-clean datasets + 1 exploratory join
    src/quant/data/cleaned/
    │
    ▼
PostgreSQL Warehouse: 4 actively loaded tables
```

### ทำไมมี 32 series แต่ cleaned มี 4 ไฟล์/4 ตารางที่โหลดอยู่

ข้อมูลที่มีโครงสร้างเหมือนกันจะถูกรวมเป็น long table เดียวเพื่อให้ query และนำไปวิเคราะห์ง่ายขึ้น

| กลุ่มข้อมูล | จำนวน source series | Cleaned file | PostgreSQL table |
| :--- | :---: | :--- | :--- |
| ราคาตลาดจาก yfinance | 10 | `cleaned_market_prices.csv` | `market_prices` |
| เศรษฐกิจมหภาคจาก FRED | 21 | `cleaned_macro_indicators.csv` | `macro_indicators` |
| COT ทองคำจาก CFTC | 1 | `cleaned_cot_positioning.csv` | `cot_positioning` |
| ตาราง feature ที่สร้างจากหลายกลุ่ม | ไม่ใช่ source ใหม่ | `quant_daily_features.csv` | `quant_daily_features` |

`quant_daily_features` เป็นตาราง derived ไม่ใช่ source ใหม่. ตาราง `gold_model_ready` จากการรันครั้งเก่าอาจยังอยู่ใน DB เดิม แต่ไม่ได้สร้าง CSV หรือโหลดซ้ำใน pipeline นี้

## 27 รายการในเอกสารเดิมคืออะไร

ตัวเลข 27 มาจากจำนวนแถวแบบ “รายการเชิงแนวคิด” ในเอกสารเดิม ไม่ใช่จำนวน series ที่ pipeline รันจริง โดยมีการรวมและซ้ำดังนี้

- `GC=F` ถูกเขียนซ้ำเป็น Gold Price และ Gold Futures ทั้งที่เป็น ticker/file เดียวกัน
- `DFEDTARU` กับ `DFEDTARL` ถูกเขียนรวมเป็น 1 แถว แต่จริง ๆ เป็น 2 FRED series
- Treasury yield curve ถูกเขียนรวมเป็น 1 แถว แต่จริง ๆ มี 7 series ได้แก่ `DGS1MO`, `DGS3MO`, `DGS6MO`, `DGS1`, `DGS5`, `DGS20`, `DGS30`
- `GOLD_COT` ถูกเขียนซ้ำเป็น Open Interest และ COT Positioning ทั้งที่เป็นไฟล์เดียวกัน

เอกสารฉบับนี้จึงแสดง **32 รายการตาม `CATALOG` ใน `raw_ingestion.py`** เพื่อให้ตรวจสอบกับการรันจริงได้ตรงกัน

## 1. รายการข้อมูลต้นทางทั้งหมด 32 series

### 1.1 yfinance: ราคาตลาดและสินค้าโภคภัณฑ์ 10 series

ทุก series ในกลุ่มนี้เป็นข้อมูลรายวัน และถูกบันทึกเป็น OHLCV raw data

| # | ชื่อข้อมูล | Ticker | ความถี่ | Raw file |
| :-: | :--- | :--- | :---: | :--- |
| 1 | Gold Futures | `GC=F` | Daily | `GC_F_raw.csv` |
| 2 | S&P 500 Index | `^GSPC` | Daily | `GSPC_raw.csv` |
| 3 | S&P 500 Futures | `ES=F` | Daily | `ES_F_raw.csv` |
| 4 | Silver Futures | `SI=F` | Daily | `SI_F_raw.csv` |
| 5 | Copper Futures | `HG=F` | Daily | `HG_F_raw.csv` |
| 6 | WTI Crude Oil Futures | `CL=F` | Daily | `CL_F_raw.csv` |
| 7 | Brent Crude Oil Futures | `BZ=F` | Daily | `BZ_F_raw.csv` |
| 8 | Natural Gas Futures | `NG=F` | Daily | `NG_F_raw.csv` |
| 9 | CBOE Volatility Index | `^VIX` | Daily | `VIX_raw.csv` |
| 10 | U.S. Dollar Index | `DX-Y.NYB` | Daily | `DX-Y_NYB_raw.csv` |

**หมายเหตุ:** ชื่อไฟล์ถูกทำให้ปลอดภัยสำหรับชื่อไฟล์ เช่น `GC=F` กลายเป็น `GC_F_raw.csv` และ `^GSPC` กลายเป็น `GSPC_raw.csv` แต่ค่า `symbol` ใน cleaned table ยังเก็บ ticker เดิมไว้

### 1.2 FRED: เศรษฐกิจ ดอกเบี้ย Yield และ Credit Spread 21 series

| # | ชื่อข้อมูล | FRED Series ID | ความถี่ | Raw file |
| :-: | :--- | :--- | :---: | :--- |
| 11 | Federal Funds Effective Rate | `DFF` | Daily | `DFF_raw.csv` |
| 12 | Fed Funds Target Rate Upper | `DFEDTARU` | Daily | `DFEDTARU_raw.csv` |
| 13 | Fed Funds Target Rate Lower | `DFEDTARL` | Daily | `DFEDTARL_raw.csv` |
| 14 | 2-Year Treasury Yield | `DGS2` | Daily | `DGS2_raw.csv` |
| 15 | 10-Year Treasury Yield | `DGS10` | Daily | `DGS10_raw.csv` |
| 16 | 10-Year Real Yield (TIPS) | `DFII10` | Daily | `DFII10_raw.csv` |
| 17 | Treasury 1-Month Yield | `DGS1MO` | Daily | `DGS1MO_raw.csv` |
| 18 | Treasury 3-Month Yield | `DGS3MO` | Daily | `DGS3MO_raw.csv` |
| 19 | Treasury 6-Month Yield | `DGS6MO` | Daily | `DGS6MO_raw.csv` |
| 20 | Treasury 1-Year Yield | `DGS1` | Daily | `DGS1_raw.csv` |
| 21 | Treasury 5-Year Yield | `DGS5` | Daily | `DGS5_raw.csv` |
| 22 | Treasury 20-Year Yield | `DGS20` | Daily | `DGS20_raw.csv` |
| 23 | Treasury 30-Year Yield | `DGS30` | Daily | `DGS30_raw.csv` |
| 24 | Consumer Price Index | `CPIAUCSL` | Monthly | `CPIAUCSL_raw.csv` |
| 25 | PCE Price Index | `PCEPI` | Monthly | `PCEPI_raw.csv` |
| 26 | Unemployment Rate | `UNRATE` | Monthly | `UNRATE_raw.csv` |
| 27 | M2 Money Supply | `M2SL` | Monthly | `M2SL_raw.csv` |
| 28 | Financial Stress Index | `STLFSI4` | Weekly | `STLFSI4_raw.csv` |
| 29 | U.S. Corporate Bond Spread | `BAMLC0A0CM` | Daily | `BAMLC0A0CM_raw.csv` |
| 30 | U.S. High-Yield Spread | `BAMLH0A0HYM2` | Daily | `BAMLH0A0HYM2_raw.csv` |
| 31 | U.S. BBB Corporate Bond Spread | `BAMLC0A4CBBB` | Daily | `BAMLC0A4CBBB_raw.csv` |

### 1.3 CFTC: Commitment of Traders 1 series

| # | ชื่อข้อมูล | Series ID | ความถี่ | Raw file |
| :-: | :--- | :--- | :---: | :--- |
| 32 | Gold COT Positioning และ Open Interest | `GOLD_COT` | Weekly | `GOLD_COT_raw.csv` |

ไฟล์นี้มีทั้ง Open Interest และสถานะของกลุ่ม Commercial/Non-Commercial จึงไม่ควรนับเป็น 2 source series

## 2. ขั้นตอนของ pipeline

คำสั่งหลักคือ

```bash
uv run python src/quant/data/pipeline/run_pipeline.py --max-retries 2
```

คำสั่งนี้ทำ 3 stage ตามลำดับ

### Stage 1: Ingest — ดึงข้อมูลดิบ

ไฟล์ที่ทำงาน: `src/quant/data/pipeline/raw_ingestion.py`

1. อ่านรายการ 32 รายการจาก `CATALOG`
2. เรียก source connector ตามกลุ่มข้อมูล
   - `yfinance_fetch.py` สำหรับราคาตลาด
   - `fred_fetch.py` สำหรับ FRED
   - `cftc_fetch.py` สำหรับ CFTC
3. บันทึกผลลง `src/quant/data/raw/` เป็นไฟล์ `*_raw.csv`
4. เขียนไฟล์แบบ atomic และ retry เมื่อ API ล้มเหลว

Raw layer มีไว้เก็บข้อมูลต้นฉบับที่ดึงมาได้ จึงยังไม่ใช่ dataset สำหรับ modeling โดยตรง และไม่ได้โหลด raw files เข้า PostgreSQL โดยตรง

### Stage 2: Clean — แปลงและรวมข้อมูล

ไฟล์ที่ทำงาน: `src/quant/data/pipeline/clean_pipeline.py`

#### 2.1 Market prices

Input: raw market 10 ไฟล์ → Output: `cleaned_market_prices.csv`

สิ่งที่ทำ:

- แปลงวันที่เป็น `trade_date` รูปแบบ `YYYY-MM-DD`
- แปลง OHLC และ `adj_close` เป็นตัวเลข
- เก็บ `volume` ตาม raw; ค่า 0 ที่ source รายงานยังเป็น 0 และมี `volume_status`
- กำหนด `symbol` จาก catalog ให้ตรงกับ ticker
- เก็บ WTI close ติดลบตาม raw; แถว close ที่ไม่ผ่านกฎมี `price_status`
- ไม่แก้ `high`/`low` เงียบ ๆ; บันทึก `ohlc_valid`
- ปฏิเสธ source ที่วันที่ซ้ำหรือ parse ไม่ได้ แล้วเรียงตามวัน

ผลลัพธ์เป็น **granular long table** คือหนึ่งแถวแทนหนึ่งสินทรัพย์ในหนึ่งวัน ไม่ได้รวมทุกสินทรัพย์เป็นคอลัมน์กว้างในไฟล์นี้

#### 2.2 Macro indicators

Input: FRED 21 ไฟล์ → Output: `cleaned_macro_indicators.csv`

สิ่งที่ทำ:

- แปลงวันที่เป็น `obs_date`
- แปลงค่าตัวชี้วัดเป็นตัวเลข
- เติม `series_id` จากชื่อไฟล์ เช่น `DGS10_raw.csv` → `DGS10`
- ปฏิเสธ source ที่ observation date ซ้ำ/เสีย
- เก็บ missing จริงทุกค่า รวมช่วง DGS20 ที่หายยาว; `value_status=source_missing` ไม่เติมย้อนหลัง

ผลลัพธ์เป็น **long table** โดยมี schema หลักคือ `(obs_date, series_id, value)` ดังนั้น FRED ทั้ง 21 series จึงอยู่ในตารางเดียวกัน แต่ยังแยกกันด้วย `series_id`

#### 2.3 CFTC COT

Input: `GOLD_COT_raw.csv` → Output: `cleaned_cot_positioning.csv`

สิ่งที่ทำ:

- แปลง `date` เป็น `report_date`
- เพิ่ม `commodity = GOLD`
- แปลงจำนวนสัญญาเป็น integer แบบ nullable; ไม่แทนค่าว่างด้วย 0
- คำนวณ `net_speculative_position = noncomm_long - noncomm_short`
- ปฏิเสธ source ที่ report date ซ้ำ/เสีย

#### 2.4 Master daily features

Input: source-clean 3 กลุ่ม → Output: `quant_daily_features.csv`

ตารางนี้ใช้ปฏิทินของ Gold Futures (`GC=F`) เป็นแกนหลัก แล้วค่อยนำข้อมูลอื่นมา join ตามวันที่

ข้อมูลที่ถูกเลือกเข้า EDA projection ปัจจุบันมีดังนี้ (ต้นทางทั้ง 32 ชุดยังอยู่ในตาราง long)

| กลุ่ม | ข้อมูลที่ถูกนำเข้า master |
| :--- | :--- |
| Market | `GC=F`, `^GSPC`, `SI=F`, `HG=F`, `CL=F`, `BZ=F`, `NG=F`, `^VIX`, `DX-Y.NYB` |
| Same-date macro | `DFF` ต้องมีค่าจริงในวันนั้น; `DGS2`, `DGS10`, `DFII10` ใช้ค่าจริงก่อน หากขาดและผ่านเงื่อนไข co-missing จึง carry ได้ไม่เกินหนึ่ง gold session / 5 วัน พร้อม provenance |
| Weekly/monthly macro | `STLFSI4`, `CPIAUCSL`, `PCEPI`, `UNRATE`, `M2SL` ใช้ observation ล่าสุดที่ไม่เป็น null; weekly ≤14 วัน, monthly lag ≤2 เดือน พร้อมวันต้นทาง อายุ และธงข้าม null |
| COT/credit spread | เก็บใน long table เท่านั้น; coverage/availability ยังไม่เหมาะสำหรับ wide EDA สิบปี |

จากนั้น pipeline จะ:

- ใช้ as-of ตาม observation date สำหรับ exploratory EDA เท่านั้น; ไม่อ้างว่าเป็นวันเผยแพร่จริง; null period อาจข้ามได้เฉพาะตามขอบเขต weekly/monthly ที่ระบุ และต้องเก็บ provenance
- ไม่ forward-fill ราคาต่างตลาดหรือข้ามช่วงหลายปี; วันที่ขาด feature จำเป็นถูกตัดจาก wide และบันทึกใน `cleaned/quality/quant_daily_features_exclusions.csv`
- คำนวณ `yield_curve_10y_2y = treasury_10y - treasury_2y`
- คำนวณ `gold_return_1d` และ `sp500_return_1d` บนวันซื้อขายจริงของแต่ละ asset ก่อน join

**สิ่งที่ควรรู้:** ข้อมูลบางชุดยังอยู่ใน `macro_indicators`/`market_prices`/`cot_positioning` แต่ไม่ได้ถูก promote เข้า wide โดยตรง ได้แก่ `ES=F`, credit spread, COT, `DFEDTARU`, `DFEDTARL` และ Treasury maturities อื่น ๆ (`DGS1MO`, `DGS3MO`, `DGS6MO`, `DGS1`, `DGS5`, `DGS20`, `DGS30`) หากต้องการใช้ชุดเหล่านี้ใน modeling ต้องตรวจ coverage และเวลาที่รู้ข้อมูลจริงก่อน

**สำคัญ:** wide table นี้ไม่มี null ใน 74 คอลัมน์ที่เลือก แต่ `feature_status=exploratory_observation_date_aligned_not_pit`; ไม่ใช่ point-in-time verified modeling table. ก่อนทำ backtest ต้องตรวจ release/vintage, bar availability และ contract roll จริง ดู [cleaning policy](cleaning_policy_and_validation.md)

## 3. ตารางใน PostgreSQL Warehouse

หลัง Stage 2 จะโหลด cleaned CSV ทั้ง 4 ไฟล์เข้า warehouse โดย `db_loader.py`

| PostgreSQL table | Primary key | ใช้ทำอะไร |
| :--- | :--- | :--- |
| `market_prices` | `(symbol, trade_date)` | ราคาตลาด OHLCV แบบละเอียดของ 10 assets |
| `macro_indicators` | `(series_id, obs_date)` | FRED ทั้ง 21 series ในรูปแบบ long table |
| `cot_positioning` | `(commodity, report_date)` | รายงาน COT ทองคำรายสัปดาห์ |
| `quant_daily_features` | `trade_date` | ตารางกว้างสำหรับ EDA เท่านั้น; 2,522 แถว / 0 null ใน snapshot นี้ |

ถ้าต้องการข้อมูลครบตามต้นทาง ให้ใช้ `market_prices`, `macro_indicators` และ `cot_positioning` ส่วน `quant_daily_features` เป็น exploratory join ที่เลือกเพียงบาง feature และคัดแถวที่ไม่ครบออก ไม่ใช่สำเนาของข้อมูลครบทุกคอลัมน์

ดูชนิดข้อมูลและ data dictionary ของแต่ละตารางเพิ่มเติมได้ที่ [database_schema.md](./database_schema.md)

## 4. วิธีรันตามกรณีใช้งาน

### รันครบ: ดึง → clean → load

```bash
uv run python src/quant/data/pipeline/run_pipeline.py --max-retries 2
```

ต้องเปิด warehouse container ก่อน:

```bash
docker compose up -d postgres-warehouse
```

### ใช้ raw files เดิม ไม่เรียก API ใหม่

```bash
uv run python src/quant/data/pipeline/run_pipeline.py --skip-ingest
```

### โหลด cleaned files ที่มีอยู่แล้วเข้า DB อย่างเดียว

```bash
uv run python src/quant/data/pipeline/run_pipeline.py --load-only
```

### ตรวจการเชื่อมต่อ DB

```bash
uv run python src/quant/data/pipeline/run_pipeline.py --check-db
```

## 5. Checklist ตรวจว่าข้อมูลครบก่อนทำ EDA

ในปัจจุบัน clean code จะหยุดเมื่อ raw file ที่จำเป็นหายไป หรือ schema/date/key ไม่ผ่าน ไม่ข้าม source เงียบ ๆ

### ตรวจจำนวน raw/cleaned files

```bash
find src/quant/data/raw -maxdepth 1 -name '*_raw.csv' | wc -l
find src/quant/data/cleaned -maxdepth 1 -name '*.csv' | wc -l
```

ค่าที่คาดหวังคือ raw 32 ไฟล์ และ cleaned 4 ไฟล์

### ตรวจใน PostgreSQL

```bash
docker compose exec postgres-warehouse \
  sh -lc 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
```

จากนั้นรันใน `psql`

```sql
SELECT COUNT(DISTINCT symbol) AS market_series FROM market_prices;
SELECT COUNT(DISTINCT series_id) AS fred_series FROM macro_indicators;
SELECT COUNT(*) AS cot_rows FROM cot_positioning;
SELECT COUNT(*) AS feature_rows FROM quant_daily_features;
SELECT COUNT(*) AS missing_fred_values FROM macro_indicators WHERE value IS NULL;
```

ค่าขั้นต่ำที่ควรได้คือ market 10 series และ FRED 21 series. จำนวนตารางที่โหลดอยู่เป็น 4 เพราะรวม source ตาม schema และสร้างหนึ่งตาราง derived; DB เดิมอาจมีตาราง `gold_model_ready` ที่ไม่ได้อัปเดตแล้ว

## 6. กฎการเลือก dataset ไปใช้ต่อ

- ทำ EDA ราคาของสินทรัพย์ตัวใดตัวหนึ่ง: ใช้ `market_prices` แล้ว filter ด้วย `symbol`
- ทำ EDA macro รายตัว: ใช้ `macro_indicators` แล้ว filter ด้วย `series_id`
- วิเคราะห์ positioning ทองคำ: ใช้ `cot_positioning`
- ทำ EDA ข้าม source: ใช้ `quant_daily_features` โดยตรวจ missing และ timing status
- สร้าง target ราคาทองวันซื้อขายถัดไปในขั้น modeling ภายหลังจาก gold sessions โดยกำหนด cutoff และตรวจ availability ก่อน
- ต้องใช้ series ที่ยังไม่อยู่ใน master: ดึงจาก granular table แล้ว join โดยระวังความถี่และวันที่ประกาศ

สรุปคือ pipeline ปัจจุบันใช้ **32 source series → 32 raw files → 4 cleaned/actively loaded datasets** โดย source missing ยังอยู่ตามจริงใน long tables และ EDA join; ยังไม่มี model-ready dataset ใหม่
