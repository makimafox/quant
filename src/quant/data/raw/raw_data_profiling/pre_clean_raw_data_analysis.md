# Pre-Clean Raw Data Analysis

เอกสารนี้สรุปผลการตรวจสอบข้อมูลใน `src/quant/data/raw/` ก่อนเข้าสู่ cleaning pipeline โดยเน้น missing values, ความสัมพันธ์ระหว่าง series และประเด็นที่ต้องตัดสินใจก่อนทำ EDA หรือ modeling

การตรวจนี้เป็น read-only analysis: raw CSV จะไม่ถูกแก้ไข เติมค่า หรือลบแถวใด ๆ

## 1. สรุปผลจาก raw data

- Raw data ทั้งหมดมี 32 files
- พบ missing values ใน 15 files
- ทั้ง 15 files เป็นข้อมูลจาก FRED
- ข้อมูลจาก yfinance ทั้ง 10 files ไม่มี missing values
- ข้อมูลจาก CFTC (`GOLD_COT_raw.csv`) ไม่มี missing values
- Missing ที่พบอยู่ใน column `value` ของ FRED files
- Missing cells รวมทั้งหมด 7,204 cells

คำว่า missing ในการตรวจนี้หมายถึงค่าที่ถูกอ่านเป็น `NaN` หลังจากโหลด raw CSV โดยยังคงเก็บ raw CSV ต้นฉบับไว้เหมือนเดิม

## 2. Treasury yield curve และ real yield

กลุ่มนี้เป็นอัตราผลตอบแทนพันธบัตรรัฐบาลสหรัฐฯ คนละช่วงอายุ และใช้ปฏิทินการสังเกตข้อมูลของตลาด Treasury ที่เกี่ยวข้องกัน

| File | Meaning | Frequency | Missing cells |
| :--- | :--- | :---: | ---: |
| `DGS1MO_raw.csv` | Treasury yield อายุ 1 เดือน | Daily | 273 |
| `DGS3MO_raw.csv` | Treasury yield อายุ 3 เดือน | Daily | 492 |
| `DGS6MO_raw.csv` | Treasury yield อายุ 6 เดือน | Daily | 492 |
| `DGS1_raw.csv` | Treasury yield อายุ 1 ปี | Daily | 720 |
| `DGS2_raw.csv` | Treasury yield อายุ 2 ปี | Daily | 552 |
| `DGS5_raw.csv` | Treasury yield อายุ 5 ปี | Daily | 720 |
| `DGS10_raw.csv` | Treasury yield อายุ 10 ปี | Daily | 720 |
| `DGS20_raw.csv` | Treasury yield อายุ 20 ปี | Daily | 2,409 |
| `DGS30_raw.csv` | Treasury yield อายุ 30 ปี | Daily | 545 |
| `DFII10_raw.csv` | Real yield อายุ 10 ปีจาก TIPS | Daily | 254 |

`DGS` คือ nominal Treasury yield ส่วน `DFII10` คือ real yield จาก Treasury Inflation-Protected Securities (TIPS)

### ความสัมพันธ์ที่พบในกลุ่ม Treasury

- `DGS10`, `DGS1` และ `DGS5` มี missing dates ชุดเดียวกันทั้งหมด 720 วัน
- `DGS3MO` และ `DGS6MO` มี missing dates ชุดเดียวกันทั้งหมด 492 วัน
- Treasury-related series 10 files มี missing dates ร่วมกัน 246 วัน
- ตัวอย่างวันที่ที่หลาย series หายพร้อมกัน ได้แก่ `2023-12-25`, `2024-01-01`, `2024-03-29`, `2024-12-25`, `2025-01-01` และ `2025-04-18`
- วันที่เหล่านี้ส่วนใหญ่สอดคล้องกับวันหยุดตลาดสหรัฐฯ หรือวันที่ไม่มีการประกาศ Treasury observation

### ประเด็นสำคัญของ `DGS20`

`DGS20_raw.csv` มี missing สูงสุด 2,409 cells และไม่ได้เป็น missing แบบสุ่มทั้งหมด โดยพบช่วง missing ต่อเนื่องประมาณ 1,761 rows ตั้งแต่ `1987-01-01` ถึง `1993-09-30`

ดังนั้นห้ามสรุปว่า missing ของ DGS20 ทั้งหมดเป็น holiday gap ระยะสั้น และห้าม forward-fill ข้ามช่วงหลายปีโดยอัตโนมัติ

## 3. Credit spread

กลุ่มนี้เป็นส่วนชดเชยความเสี่ยงเครดิตของตราสารหนี้เมื่อเทียบกับ Treasury

| File | Meaning | Frequency | Missing cells |
| :--- | :--- | :---: | ---: |
| `BAMLC0A0CM_raw.csv` | US Corporate Bond Spread | Daily | 9 |
| `BAMLC0A4CBBB_raw.csv` | US BBB Corporate Bond Spread | Daily | 8 |
| `BAMLH0A0HYM2_raw.csv` | US High-Yield Bond Spread | Daily | 8 |

ทั้งสาม files มี missing ในช่วงวันเดียวกันเกือบทั้งหมด เนื่องจากเกี่ยวข้องกับตลาดตราสารหนี้และปฏิทินการซื้อขายเดียวกัน โดย `BAMLC0A0CM` มี missing เพิ่มอีกหนึ่งวัน คือ `2024-12-24`

## 4. Monthly macroeconomic data

| File | Meaning | Frequency | Missing cells |
| :--- | :--- | :---: | ---: |
| `CPIAUCSL_raw.csv` | Consumer Price Index หรือดัชนีเงินเฟ้อ | Monthly | 1 |
| `UNRATE_raw.csv` | อัตราการว่างงาน | Monthly | 1 |

ทั้งสอง files missing ตรงกันที่ `2025-10-01` ซึ่งไม่ใช่ weekend หรือ market holiday และเดือนก่อนหน้า/เดือนถัดไปมีค่าอยู่

รูปแบบนี้ควรถูกจัดเป็น shared source/release gap หรือ ingestion anomaly จนกว่าจะตรวจสอบ response จาก FRED เพิ่ม ไม่ควรเติมค่าทันทีแล้วลบหลักฐานว่า raw เคย missing

## 5. Date range, cadence และ temporal gaps

ใน `raw_data_quality_profile.ipynb` เพิ่มการดูช่วงวันที่และความถี่แยกจาก missingness แล้ว เพราะการมีวันที่อยู่ในไฟล์ไม่ได้แปลว่าค่า numeric ในวันนั้นมีอยู่เสมอ

- Raw files มีช่วงประวัติและความถี่ไม่เท่ากัน จึงไม่ควรบังคับให้ทุก series มีวันเริ่มต้น/วันสิ้นสุดเดียวกันก่อนตรวจสอบ source และ expected frequency
- `GC_F_raw.csv` ซึ่งเป็น market series หลักมีข้อมูลประมาณ `2000-08-30` ถึง `2026-09-18` รวม 6,538 observations ขณะที่ macro series บางชุดเป็น monthly และบาง series มีประวัติย้อนหลังยาวกว่ามาก
- Calendar gap ที่ใหญ่ที่สุดจากวันที่มี observation อยู่ประมาณ 31 วัน และเกิดกับ monthly series จึงเป็น cadence ที่คาดหมายได้ ไม่ควรถูกลบหรือเติมเหมือน daily gap
- ต้องแยก calendar gap ออกจาก value-missing run: calendar gap คือไม่มีแถวในช่วงนั้น ส่วน value-missing run คือมีแถวและมีวันที่ แต่ค่า numeric หาย
- Value-missing run ที่ยาวที่สุดคือ `DGS20_raw.csv` จำนวน 1,761 rows ตั้งแต่ `1987-01-01` ถึง `1993-09-30` โดยมีแถวและวันที่อยู่ครบ แต่ `value` หายต่อเนื่อง จึงไม่ใช่ holiday gap ปกติ

ผลนี้ทำให้กฎ cleaning ต้องพิจารณา `expected_frequency`, จุดเริ่มต้นของ series และความยาวของ missing run แยกกัน ไม่ใช่ใช้ `ffill()` กับทุกไฟล์ด้วยกฎเดียว

## 6. Numeric ranges, zero values และ domain signals

Numeric profiling แสดง `count`, `unique`, `min`, `p25`, `median`, `p75`, `max`, `range`, จำนวน/สัดส่วนศูนย์, จำนวนค่าติดลบ, ค่า infinite และจำนวน IQR flags ของทุก numeric column เพื่อให้เห็น scale และค่าที่ต้อง review ก่อนแปลง feature

### Zero volume ต้องตีความตามประเภทของ instrument

พบ zero volume ในหลาย market files ไม่ได้มีความหมายเดียวกัน:

- `GC_F_raw.csv`: 418 rows หรือ 6.39% และมี zero กระจุกตัวในช่วงปี 2000–2007 จำนวน 378 rows; raw source มีค่า `0` อยู่แล้ว ไม่ได้เกิดจากการเติมค่าใน feature table
- `GSPC_raw.csv`: 5,497 rows หรือ 22.17% และ `VIX_raw.csv`: 9,248 rows หรือ 100%; index series เหล่านี้อาจไม่มี volume ที่มีความหมายแบบ futures/หุ้น
- `DX-Y_NYB_raw.csv` มี zero เกือบทั้งหมด และ silver/industrial/energy futures มี zero ในสัดส่วนต่างกัน จึงต้องกำหนด policy ตาม instrument ก่อนใช้ volume เป็น feature

ข้อเสนอคือเก็บค่า raw เดิมไว้ และสร้าง flag เช่น `volume_is_zero` หรือ `volume_is_available` ใน clean/feature layer แทนการเปลี่ยนศูนย์เป็น missing ทันที ส่วน series ที่ volume ไม่ใช่ข้อมูลที่ meaningful ควร exclude volume-based features โดยตรง

### Negative values และ range ที่อาจเป็นเหตุการณ์จริง

- `CL_F_raw.csv` มีราคาติดลบในช่วงเหตุการณ์น้ำมันเดือนเมษายน 2020; ไม่ควรลบทิ้งเพียงเพราะราคาติดลบ แต่ต้องระวัง transformation ที่ใช้ `log(price)` ซึ่งใช้กับค่าติดลบไม่ได้
- `DFII10` และ `STLFSI4` มีค่าติดลบได้ตามความหมายของ real yield และ financial stress index
- `GOLD_COT` มี `net_speculative_position` ติดลบได้ เพราะเป็นผลต่างระหว่าง long และ short position ไม่ใช่ invalid record
- IQR flags และช่วง `min`/`max` เป็น review signals เท่านั้น ไม่ใช่หลักฐานว่าต้อง winsorize หรือลบข้อมูล เพราะ financial series มี genuine extreme events และ regime changes

### OHLC consistency ต้องตรวจแยกจาก numeric outlier

Domain validation พบแถวที่ `high` ต่ำกว่าค่าใดค่าหนึ่งใน `open/close/low` หรือ `low` สูงกว่าค่าใดค่าหนึ่งใน `open/close/high` หลายไฟล์ ได้แก่:

- `GC_F_raw.csv`: high 236 rows, low 228 rows
- `SI_F_raw.csv`: high 129 rows, low 115 rows
- `HG_F_raw.csv`: high 170 rows, low 134 rows
- `BZ_F_raw.csv`: high 34 rows, low 42 rows
- `NG_F_raw.csv`: high 19 rows, low 13 rows
- `ES_F_raw.csv`: high 8 rows, low 2 rows
- `CL_F_raw.csv`: high 4 rows, low 4 rows

ยังไม่ควรแก้ค่าเหล่านี้ใน raw layer ต้องตรวจว่าเกิดจาก source adjustment, rounding, column semantics หรือคุณภาพของ historical data ก่อน จากนั้นจึงเลือกว่าจะ flag, exclude เฉพาะ feature ที่ได้รับผลกระทบ หรือใช้ price field อื่น

### สิ่งที่ผ่านจากการตรวจระดับโครงสร้าง

จาก raw snapshot ปัจจุบันไม่พบ duplicate full rows, duplicate date keys หรือค่า `+/-inf` ในการตรวจชุดนี้ แต่ยังต้องคง automated validation ไว้ เพราะผลนี้ขึ้นกับไฟล์ raw ณ วันที่รัน

## 7. ทำไมหลาย files จึง missing วันเดียวกัน

การที่หลาย series หายพร้อมกันไม่ได้แปลว่าไฟล์เสียทีละไฟล์เสมอไป สาเหตุที่เป็นไปได้ตาม pattern ของ raw data คือ:

1. **Common market calendar** — Treasury yield และ credit spread ไม่มี observation ในวันหยุดตลาดเดียวกัน
2. **Common publication schedule** — ข้อมูลบางชุดประกาศเฉพาะวันทำการหรือวันที่มีการสังเกตจริง
3. **Different series history** — แต่ละ maturity เริ่มมีข้อมูลและมีช่วงประวัติไม่เท่ากัน
4. **Shared source/release gap** — เช่น CPI และ UNRATE หายตรงกันในเดือนเดียวกัน
5. **Series-specific long gap** — เช่น DGS20 มีช่วงหายต่อเนื่องหลายปี ซึ่งไม่ควรถูกจัดเป็น holiday gap ปกติ

## 8. การตีความ missing ก่อน cleaning

ควรแยก missing ออกเป็นประเภทก่อนเลือกวิธีจัดการ:

| Missing type | ตัวอย่าง | แนวทางเบื้องต้น |
| :--- | :--- | :--- |
| Market holiday / non-observation | Treasury yield หายหนึ่งวันในวันหยุด | เก็บไว้ใน raw; เติมได้เฉพาะตอนสร้าง daily feature และต้องติด flag |
| ก่อน series เริ่มมีข้อมูล | Series ที่มีประวัติเริ่มช้ากว่า base calendar | ห้าม backward-fill; ใช้เป็น structural missing |
| Short source gap | หายหนึ่งหรือสองวันระหว่างค่าที่มี | ตรวจ gap length และพิจารณา bounded forward-fill |
| Long historical gap | DGS20 ช่วง 1987–1993 | ไม่ควรเติมอัตโนมัติ; อาจกำหนด series start date หรือคงเป็น NaN |
| Monthly release gap | CPI/UNRATE วันที่ `2025-10-01` | ตรวจ source/API ก่อน; อย่าเติมใน raw หรือ cleaned source โดยไม่มี provenance |

## 9. สิ่งที่ต้องระวังก่อนเข้าสู่ EDA และ modeling

- Raw layer ควรเก็บ missing ไว้เหมือนเดิมเพื่อให้ตรวจสอบย้อนหลังได้
- ไม่ควรใช้ `ffill()` กับ FRED ทุก frequency ด้วยกฎเดียวกัน
- Daily series ควรกำหนด maximum gap length ที่อนุญาตให้เติม เช่น จำนวน trading days ที่สั้นและมีเหตุผล
- Monthly และ weekly series ควร align แบบ as-of โดยแยก observation date ออกจาก release date หากต้องการป้องกัน look-ahead bias
- ทุกการเติมค่าควรมี metadata เช่น `is_imputed`, `imputation_method` และ `gap_length`
- ไม่ควรเติม CFTC position เป็นศูนย์โดยอัตโนมัติ เพราะ missing ไม่ได้หมายความว่า position เป็นศูนย์
- Master feature table ควรแยก structural missing ออกจาก missing ที่เกิดจากวันหยุด และควรตรวจ null หลัง feature-building อีกครั้ง

## 10. ข้อสรุป

Missing values ใน raw data ส่วนใหญ่มีรูปแบบที่อธิบายได้จากกลุ่มข้อมูลและปฏิทินตลาด ไม่ได้หมายความว่าข้อมูลเสียทั้งหมด แต่ก็ไม่ควรเติมทุกค่าแบบเหมารวม

ลำดับที่เหมาะสมคือ:

```text
Raw profiling
    -> classify missing pattern
    -> define group-specific cleaning rule
    -> clean with imputation flags
    -> validate gap length and remaining nulls
    -> EDA
    -> modeling
```

โดยเฉพาะ `DGS20` และ `CPIAUCSL`/`UNRATE` ควรถูก review เป็นพิเศษก่อนให้ cleaning pipeline เติมค่า
