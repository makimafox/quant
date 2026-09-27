# Pre-Clean Raw Data Analysis

เอกสารนี้สรุปผลการตรวจสอบข้อมูลใน `src/quant/data/raw/` ก่อนเข้าสู่ cleaning pipeline โดยเน้น missing values, ความสัมพันธ์ระหว่าง series, ช่วงปีที่ใช้ได้จริง, ปฏิทิน/เวลาที่ตลาดเปิด และประเด็นที่ต้องตัดสินใจก่อนทำ EDA หรือ modeling

การตรวจนี้เป็น read-only analysis: raw CSV จะไม่ถูกแก้ไข เติมค่า หรือลบแถวใด ๆ

> Implementation update (2026-09-27): ข้อเสนอ cleaning ในส่วนท้ายของเอกสารนี้เป็นบันทึกการวิเคราะห์ **ก่อนแก้ pipeline** จึงมีข้อความว่า “ยังไม่ได้แก้” ตามบริบทเดิม ปัจจุบันกฎที่ลงมือทำ ผลรัน และข้อจำกัดที่ยังเหลืออยู่บันทึกไว้ใน [cleaning policy and validation](../../docs/cleaning_policy_and_validation.md); ไม่ควรตีความข้อความเก่าเป็นสถานะโค้ดปัจจุบัน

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

`DGS20_raw.csv` มี missing สูงสุด 2,409 cells และไม่ได้เป็น missing แบบสุ่มทั้งหมด โดยพบช่วง missing ต่อเนื่อง 1,761 rows ตั้งแต่ `1987-01-01` ถึง `1993-09-30`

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

## 10. สิ่งที่ EDA เพิ่มเติมบอกเกี่ยวกับการรวมข้อมูล

Notebook ส่วนที่ 8–13 แสดงผลจาก raw snapshot ปัจจุบันทีละประเด็น: daily join บนปฏิทิน gold, ความพร้อมใช้ร่วมกันของ series, weekly/monthly timing, ผลของ `ffill()`, ผลของกฎ market cleaning และ coverage ของ feature table ที่บันทึกไว้

### Daily: ต้องแยกช่วงก่อน series เริ่มออกจาก missing ในช่วงที่มีข้อมูล

Gold base calendar มี 6,538 trading dates ตั้งแต่ `2000-08-30` ถึง `2026-09-18` สำหรับ series ที่ใช้ใน master:

| Source | Gold dates ก่อนเริ่ม source | Missing date ภายในช่วง source | ผลต่อ feature |
| :--- | ---: | ---: | :--- |
| Credit spreads ทั้ง 3 ชุด | 5,782 ต่อชุด | 0 | ไม่มีข้อมูลก่อน `2023-09-19`; ห้ามเติมย้อนหลัง |
| Gold COT | 4,346 (จาก saved master) | รายงานรายสัปดาห์ | เริ่ม `2018-01-02`; ต้อง align ตามวันที่เผยแพร่ |
| Brent futures | 1,722 | 53 | เริ่มช้ากว่า gold และมีบางวันที่ gold เทรดแต่ Brent ไม่มีแถว |
| Real yield (`DFII10`) | 581 | 0 ในช่วง overlap | ต้องแยกช่วงก่อนเริ่มจาก 44 แถวที่มีวันที่แต่ value หายบน gold calendar |
| S&P 500 index | 0 | 6 | `ffill()` อาจสร้าง close ค้างและผลตอบแทน 0 ในวัน gold เทรดแต่ S&P 500 ไม่มีแถว |

Raw DGS2 กับ DGS10 มีวันที่ร่วมกัน 13,123 แถว และมีค่าพร้อมกัน 12,571 แถว; missing ร่วมกัน 552 แถว ไม่มีกรณีที่ค่าหายเพียงข้างเดียวในช่วงวันที่ทับกัน จึงควรคำนวณ yield curve จากค่าที่พร้อมในวันเดียวกัน และติด flag ถ้าวันนั้นใช้ค่าที่ carry มาแทน observation ใหม่

Credit spreads มีประวัติสั้นกว่ากลุ่ม Treasury มาก จึงเป็นตัวกำหนดช่วง modeling หากบังคับใช้ทุก feature พร้อมกัน ส่วนความสัมพันธ์ของ missing ระหว่าง series ช่วยตั้งกฎตามกลุ่ม แต่ไม่พิสูจน์ว่าเติมค่าด้วยวิธีเดียวกันได้ทุกกรณี

### Weekly: COT และ financial stress มีจังหวะต่างจาก daily

`GOLD_COT_raw.csv` มี 455 รายงานตั้งแต่ `2018-01-02` ถึง `2026-09-15` ส่วนใหญ่ลงวันที่อังคาร (450 แถว; อีก 5 แถวเป็นวันจันทร์) ขณะที่ `STLFSI4_raw.csv` มี 1,707 แถว ลงวันที่ศุกร์ทั้งหมดและห่างกัน 7 วันทุกคู่

ไฟล์ COT มี `date` ซึ่งเป็น observation date และ `ingested_at` ของการดึงข้อมูลครั้งนี้ แต่ไม่มี historical publication timestamp ปัจจุบัน `merge_asof(..., direction="backward")` จึงให้ค่า COT ของสัปดาห์นั้นตั้งแต่วันอังคาร หากลองเลื่อน available date ออกไป 3 วันปฏิทินเป็น **scenario เท่านั้น** ค่า COT ที่จับคู่กับ gold trading date จะต่างจากปัจจุบัน 1,343 วัน ผลนี้แสดงว่าการใช้วันอ้างอิงแทนวันเผยแพร่มีผลมาก; ยังไม่ใช่หลักฐานว่าวันเผยแพร่จริงคือ 3 วันถัดมา

`STLFSI4` ถูกจัดใน `macro_daily_mapping` ทั้งที่ catalog ระบุ Weekly และ raw ลงวันที่ศุกร์ ค่าเดียวจะถูก carry ไปหลาย gold trading dates ควรระบุ `observation_date`, `available_at`, age และ cadence เป็น weekly อย่างชัดเจนก่อนใช้เป็น feature

### Monthly: observation date ไม่ใช่วันที่ตลาดรู้ค่า

`CPIAUCSL`, `PCEPI`, `UNRATE`, `M2SL` ทุกแถวลงวันที่ 1 ของเดือน และ raw ไม่มี historical release date ในการ join ปัจจุบันค่าของเดือนเดียวกันถูกกำหนดให้ gold trading dates 6,502–6,504 วันจากทั้งหมด 6,538 วัน (ประมาณ 99.4–99.5%) ตัวเลขนี้เป็น **การจับคู่ตาม observation date** ไม่ได้ยืนยันว่าข้อมูลถูกเผยแพร่แล้วในวันเหล่านั้น

ก่อน modeling ต้องหาวันเผยแพร่จริงหรือ vintage ที่ใช้ย้อนหลังได้ แล้ว align ด้วย `available_at <= เวลาที่ตัดสินใจเทรด` หากหาวันเผยแพร่ไม่ได้ ให้ระบุ assumption ของ lag อย่างโปร่งใส หรือไม่ใช้ monthly feature ใน backtest ที่ต้อง point-in-time ถูกต้อง Missing ของ CPI/UNRATE วันที่ `2025-10-01` ต้องยังเป็นเหตุการณ์ที่ตรวจสอบได้

### ผลของ cleaning pipeline ปัจจุบันที่วัดจากข้อมูลจริง

- `clean_macro_indicators()` ใช้ `ffill()` กับ FRED 21 ชุด รวมถึง daily และ monthly: raw missing ทั้ง 7,204 cells ถูกเติมทั้งหมดใน snapshot นี้; ไม่มี leading missing ที่ถูก drop
- `DGS20` มีค่าเก่าถูก carry ไปถึง 2,465 calendar days นับจาก observation ที่มีค่าครั้งสุดท้าย ข้าม missing run 1,761 แถวในช่วง 1987–1993
- `CPIAUCSL` และ `UNRATE` วันที่ `2025-10-01` ถูกเติมด้วยค่าจากเดือนก่อน (อายุ 30 วัน) ทำให้ cleaned macro ดูเหมือนไม่มี missing
- `clean_market_prices()` จะเปลี่ยน high ของ gold 236 แถวและ low 228 แถวเพื่อบังคับ OHLC consistency; ตัวเลขนี้ยังไม่อธิบายสาเหตุของความต่างต้นทาง
- WTI (`CL_F_raw.csv`) วันที่ `2020-04-20` มี close ประมาณ `-37.63`: clean market table ไม่มีแถวนี้เพราะกฎ `close > 0` แต่ saved `quant_daily_features.csv` ยังมี `crude_oil_close` ประมาณ `-37.63` ในวันเดียวกัน เพราะ master กลับไปอ่าน raw โดยตรง
- Raw gold volume เท่ากับศูนย์ 418 แถวอยู่แล้ว และมี 378 แถวในปี 2000–2007; VIX volume เป็นศูนย์ทุกแถวใน snapshot นี้ จึงไม่ควรใช้กฎ volume เดียวกันกับ futures และ index
- Saved master มี missing 28,345 cells; credit spread แต่ละตัวหาย 5,782 gold dates, COT แต่ละตัวหาย 4,346 dates และ Brent หาย 1,722 dates มีเพียง 756 แถวที่ทุก feature ปัจจุบันมีค่า เริ่ม `2023-09-19` ถึง `2026-09-18`

ผลของ saved CSV เป็น snapshot ณ วันที่สร้างไฟล์; หลัง ingestion ใหม่ต้องรัน pipeline และตรวจ coverage ซ้ำก่อนใช้ตัวเลขเป็นเกณฑ์ตัดสินใจ

## 11. เทียบกฎปัจจุบันกับแนวทางที่จะปรับเมื่อได้รับอนุมัติ

| เรื่อง | Cleaning pipeline ปัจจุบัน | แนวทางแก้ที่เสนอ | สิ่งที่ต้องยืนยันก่อนลงมือ |
| :--- | :--- | :--- | :--- |
| FRED missing | `clean_macro_indicators()` เติมทุก series โดยไม่จำกัดความเก่า แล้วลบ leading NaN | เก็บ original value และ missing/imputed flag; daily ใช้ calendar และ maximum staleness เฉพาะกรณี; monthly/weekly ใช้กฎของตัวเอง; DGS20 ช่วงยาวคง missing | ขอบเขต carry ที่ยอมรับได้ต่อ series และการจัดการวันหยุด |
| Monthly macro | `merge_asof` จาก observation date วันที่ 1 ของเดือน | เพิ่ม `available_at`/vintage และ join ตามวันข้อมูลพร้อมใช้; อาจใช้ lag ชั่วคราวที่ระบุ assumption ชัด | Historical release calendar หรือแหล่งข้อมูล point-in-time |
| Weekly COT | `merge_asof` จาก report date และเติมตัวเลข null เป็น 0 | จับคู่ตาม publication/available date, จำกัดอายุค่า และรักษา missing เป็น missing | วัน/เวลาประกาศจริง, holiday delays และเวลาตัดสินใจเทรด |
| Weekly stress | รวมใน daily mapping แล้ว `ffill()` master ทั้งตาราง | แยกเป็น weekly feature มี observation/available date และ age | วันเผยแพร่และ maximum age ที่ใช้ได้ |
| Cross-source calendar | Gold เป็น base, left join วันเดียวกัน แล้ว `master.ffill()` ทุกคอลัมน์ | ใช้ปฏิทินรายตลาดและราย instrument; ติด flag source absent / source missing / carried; จำกัดการ carry ราย feature; คำนวณ return ตามนิยามวันที่มีราคาเทรดจริง | ความหมายของ daily return, เวลาตัดสินใจ และตลาดที่ถือว่าเปิดในแต่ละวัน |
| Market price | ลบ close <= 0 และเขียน high/low ทับด้วย extrema | รักษาราคาดิบกับ quality flag; review OHLC ราย instrument; กำหนด negative-price policy เฉพาะสินทรัพย์ | จะใช้ close, adjusted close หรือ continuous futures อย่างไร |
| Volume | บางจุด `.fillna(0)` และใช้ volume ใน master จาก raw | แยก zero, missing, unavailable และ not applicable; ตัด volume feature ของ index ที่ไม่มีความหมาย | volume definition ของแต่ละ ticker/แหล่ง |
| Master lineage | Clean 3 ตารางก่อน แต่ master อ่าน raw ใหม่ | ให้ master ใช้ standardized/validated layer เดียวกัน หรือแชร์ transformation เดียว; เพิ่ม reconciliation test | เลือก policy ของ negative WTI และ OHLC ที่จะใช้ทั้งสอง output |
| Modeling window | Master มี pre-history null จำนวนมาก แม้คำอธิบายระบุ zero NaNs | เลือกช่วงที่ feature พร้อมตามโจทย์ หรือเลือก feature subset ให้ได้ประวัติยาวขึ้น; รายงาน completeness หลังเลือก | target, forecast horizon และ feature ที่จำเป็นจริง |

ลำดับการแก้ที่แนะนำ: (1) กำหนด target/เวลาตัดสินใจและข้อมูลที่มี ณ เวลานั้น, (2) แก้ release alignment ของ monthly/weekly, (3) กำหนดกฎ missing และ staleness รายกลุ่ม, (4) ทำ market cleaning กับ master ให้ใช้ policy เดียวกัน, (5) เลือก feature window และเพิ่ม validation/report ก่อน EDA/modeling

เอกสารนี้เป็นข้อเสนอเพื่อ review; ยังไม่ได้เปลี่ยน cleaning pipeline ปัจจุบัน

## 12. Snapshot, ปีที่วิเคราะห์ได้ และการเลือกชุด feature

Notebook section 14–15 เพิ่ม audit เรื่องวันที่ดึงข้อมูลและ coverage รายปีจาก raw จริง: ไฟล์ที่ตรวจมี `ingested_at` เหมือนกันทุก observation ภายในไฟล์ โดยชุดนี้ดึงราว `2026-09-20 17:11–17:12 UTC`; gold raw จบ `2026-09-18`, COT จบ `2026-09-15` และ CPI จบ observation month `2026-08-01` การดึงย้อนหลังในวันเดียวกัน **ไม่ใช่** เวลาที่ observation แต่ละแถวเผยแพร่ และไม่ใช่หลักฐานว่า series ต่าง frequency ต้องจบวันเดียวกัน รายงาน freshness ควรใช้ snapshot time + ความถี่ + publication calendar แยกกัน ไม่ใช้เพียง `max(date)` เทียบกับวันนี้

ภาพ heatmap ใน notebook แสดงสัดส่วนวันที่ series daily มี **ค่าจริงใน raw** บน gold calendar แยกรายปี ขอบเขตสี 0–100% จึงเผยทั้งช่วงก่อน source เริ่มและวันไม่มีค่า แต่ไม่ได้พิสูจน์ว่า observation นั้นพร้อมใช้ก่อนเวลาตัดสินใจซื้อขาย Weekly/monthly audit นับ report/observation จริงแทนการนับค่าที่ carry บน gold dates: ปี 2025 CPI และ UNRATE มีค่า 11 เดือน (จากช่องว่างเดือนตุลาคมที่พบก่อนหน้า), PCE และ M2 มี 12 เดือน; ปี 2026 ยังเป็นปีไม่ครบ โดย weekly COT/STLFSI4 มี 37 observations และ monthly แต่ละชุดมี 7–8 observations ตาม series ตารางชุด feature ต่อไปนี้วัดเพียง non-null ใน **saved master ปัจจุบัน** ไม่ใช่ point-in-time-safe modeling window:

| Feature bundle ใน notebook | Non-null gold dates | วันแรก | Calendar years ที่ปรากฏ |
| :--- | ---: | :--- | ---: |
| Gold + S&P 500 + Treasury 2Y/10Y | 6,538 | 2000-08-30 | 27 |
| ข้างต้น + real yield | 5,957 | 2003-01-02 | 24 |
| ข้างต้น + Brent | 4,816 | 2007-07-30 | 20 |
| ข้างต้น + COT net | 2,192 | 2018-01-02 | 9 |
| ทุก 31 features ใน saved master | 756 | 2023-09-19 | 4 |

All-feature window มี 73 วันในปี 2023, 252 วันในปี 2024, 252 วันในปี 2025 และ 179 วันในปี 2026 ถึง 18 กันยายน จึงไม่ควรตีความว่าเป็นข้อมูลเต็มสี่ปีหรือพอสำหรับ model ทุกประเภท แม้ bundle หลักมีประวัติ 27 calendar years ก็ยังอาจรั่วข้อมูล macro ผ่าน observation-date join และ daily close ผ่าน cutoff ที่ไม่ชัด ควรเลือก feature subset หลังตั้ง target/horizon และวัดประวัติใหม่ภายใต้กฎ availability ที่ถูกต้อง; แยก train/validation/test ตามเวลาและพิจารณาช่วง regime เปลี่ยนโดยไม่แอบเลือกช่วงจากผล test

## 13. ตลาดเปิด/ปิด, early close และเวลาใช้ข้อมูล

Notebook section 16 พบ **6 gold raw dates ที่ไม่มี S&P 500 raw row**: `2001-09-14`, `2006-09-04`, `2007-01-02`, `2023-11-23`, `2025-01-09`, `2025-07-04` ขณะที่ saved master ให้ `sp500_return_1d = 0` ทั้ง 6 วันหลัง `ffill()` นี่คือ **artificial flat return จากการ carry ราคา** ไม่ใช่หลักฐานว่า S&P 500 ซื้อขายแล้วราคาไม่เปลี่ยน ตัวอย่าง 2025-01-09 เป็นวันปิดตลาดหุ้นสหรัฐฯ แบบพิเศษ; บางวันที่ gold มี bar แต่ S&P ไม่มีอาจเป็นวันหยุดปกติ, special closure หรือ vendor/source gap ต้องตรวจเหตุผลรายวันก่อนติดสถานะ ข้อมูล ES, WTI และ VIX ก็มี/ไม่มี row ไม่พร้อมกัน จึงห้ามใช้ปฏิทิน NYSE หรือ Gold เดียวทับทุก instrument

ทั้ง 10 yfinance raw files มี local `timestamp` เป็น `00:00:00` ครบทุกแถวและมี UTC offset 2 แบบตาม DST; `date`/`timestamp` ในชุดนี้จึงเป็น **bar/session label** ไม่ใช่เวลาปิด bar, เวลาที่ vendor ส่ง หรือเวลาที่เทรดได้ ควรตรวจ metadata ของ ticker/source รวมถึง contract roll และ adjusted/unadjusted price ก่อนใช้ราคาข้ามปี

กฎที่เสนอให้ตัดสินใจก่อนแก้ pipeline:

| กรณี | แนวทางข้อมูลสำหรับ gold-date feature | เหตุผล/สถานะที่ควรบันทึก |
| :--- | :--- | :--- |
| ตลาดต้นทางเปิดและมี bar ที่ปิดแล้วก่อน decision cutoff | ใช้ observation ล่าสุดที่ `available_at_utc <= decision_at_utc`; สร้าง return บน **วันซื้อขายจริงของสินทรัพย์นั้น** แล้วค่อย align เข้าปฏิทิน gold | `observed`, source session date, bar end, value age |
| Gold เปิด แต่ NYSE/VIX หรือสินทรัพย์อื่นปิด | คง close ล่าสุดได้เฉพาะ feature แบบ *last known level* ถ้ากำหนด maximum age ไว้; ให้ return ของสินทรัพย์ที่ปิดเป็น `NaN` / not applicable ไม่ใช่ 0; ห้ามนับเป็น observation ใหม่ | `market_closed`, `carried`, age; ไม่เติม volume เป็น 0 โดยปริยาย |
| วันตลาดเปิดแต่ raw ไม่มี row หรือมี row ค่าเสีย | แยก `vendor_gap` กับ `invalid_value`; ตรวจ vendor/ปฏิทินก่อนใช้ fallback, จำกัด age และ flag | ห้ามสรุปว่าเป็น holiday จาก weekday หรือจากการไม่มี row อย่างเดียว |
| Early close / session ย่อ | ใช้เวลา **ปิดจริงของวันและผลิตภัณฑ์นั้น**; ถ้า cutoff ก่อน bar ปิด ต้องใช้ bar ก่อนหน้า | `early_close`, session end, vendor available time; ระวัง DST |
| Gold ปิด แต่ตลาดอื่นเปิด | ไม่มีแถวใน gold-base master ตามนิยามปัจจุบัน; เก็บ event/observation ใน source table เพื่อให้มีผลใน gold session ถัดไปหลัง availability | อย่าทิ้งข้อมูลต้นทางหรือกำหนดว่าเป็น missing ของ gold โดยอัตโนมัติ |
| Monthly/weekly macro และ COT | Align ตาม historical publication/availability time และ vintage; เลือก latest known ภายใน cutoff, จำกัด staleness ตามความถี่ | observation period/report date ไม่ใช่ release time |

NYSE ระบุ normal core session 09:30–16:00 Eastern และ early-close/holiday แยกต่างหาก ขณะที่ CME ระบุ schedule ตามผลิตภัณฑ์และเปลี่ยนแปลงได้ ดังนั้นต้องใช้ venue/product calendar ที่ระบุ version และ exception ไม่ใช่เพียง `weekday < 5` หรือกฎ `+3 days` ตายตัว แหล่งตรวจ: [NYSE hours and holidays](https://www.nyse.com/trade/hours-calendars), [CME holiday/trading hours](https://www.cmegroup.com/trading-hours.html) และ [NYSE special closure 2025-01-09](https://www.nyse.com/publicdocs/nyse/markets/american-options/rule-interpretations/2025/National_Day_of_Mourning_20250102.pdf)

CFTC ระบุโดยทั่วไป COT อ้างอิงวันอังคารและออกวันศุกร์ 15:30 Eastern แต่ holiday เปลี่ยนกำหนดได้; ขณะเดียวกัน CFTC ระบุว่าหน้าเว็บมี release dates ย้อนหลังเพียงช่วงจำกัด จึง **ยังไม่ควรอ้างว่าเรามี historical release calendar ครบ** ([CFTC COT FAQ](https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm)) FRED รองรับแนวคิด real-time period/vintage เพื่อทบทวนค่าที่ทราบ ณ เวลานั้น แต่ raw CSV ปัจจุบันไม่มี vintage/release field และต้องตรวจความครอบคลุมของข้อมูลที่ดึงได้จริงก่อนอ้างว่า backtest ป้องกัน revisions แล้ว ([FRED real-time periods](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html), [FRED observations API](https://fred.stlouisfed.org/docs/api/fred/series_observations.html))

## 14. Database ปัจจุบัน: ใช้ทำ DE ได้ แต่ยังไม่เก็บ point-in-time lineage

ตรวจจาก DDL และ loader ใน `src/quant/data/pipeline/db_loader.py` (ยัง **ไม่ได้ยืนยัน live PostgreSQL schema**):

| ตาราง | คีย์/ข้อมูลปัจจุบัน | สิ่งที่ขาดสำหรับข้อเสนอ cleaning/EDA/modeling |
| :--- | :--- | :--- |
| `market_prices` | `(symbol, trade_date)` และ OHLCV | session/bar-end UTC, venue/product calendar, adjustment/roll method, closure/quality flags, source snapshot |
| `macro_indicators` | `(series_id, obs_date)` และ value เดียว | release/available time, vintage/realtime range, original vs imputed value, age, missing reason; PK ปัจจุบันทับ revision |
| `cot_positioning` | `(commodity, report_date)` และ position | published/available time, holiday delay, report revision, missing policy |
| `quant_daily_features` | `trade_date` เป็น PK และ `updated_at` | decision cutoff, feature-set/policy version, run/snapshot ID, source-observation lineage, quality flags/age; upsert ทับค่าของ version เดิม |

`load_table()` ใช้ staging + upsert เท่านั้น; หากกฎใหม่ตัดแถวเดิมออก แถวค้างใน DB **ไม่ถูกลบเอง** และ `CREATE TABLE IF NOT EXISTS` ไม่เปลี่ยน schema ของตารางที่มีอยู่ ต้องวาง migration/backfill/reconciliation แบบ transaction พร้อมตรวจ row count และ source-to-feature mapping ก่อน release ใหม่ ไม่ควรแก้ DB ด้วยการล้างข้อมูลเดิมทันที

ข้อเสนอเป็นสองชั้นเพื่อไม่ทำ warehouse ปัจจุบันพัง: (1) คง 4 ตารางเดิมสำหรับ exploration/compatibility, เพิ่ม raw snapshot/run metadata และตาราง observation-version ที่เก็บ `obs_date`, `available_at_utc`, `ingested_at_utc`, vintage/source, original value, status; (2) สร้าง feature run/lineage ที่อ้าง `trade_date`, `decision_at_utc`, policy version, source observation/version, age และ imputation flags แล้วเผยแพร่ current-view ให้ consumer เดิม ตารางกว้างตัวเดียวที่มีแต่ `trade_date` ใช้เป็น exploratory snapshot ได้ แต่ไม่ควรถูกเรียกว่า point-in-time-safe backtest จนกว่าจะทำข้างต้น

## 15. แผนแก้ตามลำดับและ decision gate

1. ระบุโจทย์ prediction: target ของ gold คืออะไร, forecast horizon, เวลาตัดสินใจซื้อขาย (พร้อม timezone), ราคาไหนเป็น completed bar/label และจะใช้ gold session เป็น base หรือไม่
2. เก็บ/ตรวจ version ของปฏิทิน NYSE, CME product และ exception/early close; เทียบกับ raw presence โดยแยก venue closure, unexpected source gap และ pre-history; อย่าลบ raw
3. หา historical `available_at` และ vintage ของ COT/FRED เท่าที่พิสูจน์ได้; หากหาไม่ได้ ให้แยก exploratory feature จาก backtest-safe feature หรือทำ lag scenario พร้อม disclaimer ไม่อ้างว่า leakage-free
4. กำหนด cleaning policy ราย instrument/frequency และ maximum staleness, preserve original, เพิ่ม flags; สร้าง return ก่อน calendar alignment และทำ clean market/master ให้ใช้ validated source เดียวกัน
5. เลือก feature bundle ที่ได้ช่วงข้อมูลเหมาะกับโจทย์; ทำ data quality tests (closure vs gap, freshness, max age, duplicate key, negative/zero/OHLC, no future available_at, reconciliation, stale DB rows) และทดสอบ split ตามเวลา
6. ออกแบบ DB migration/versioning + backfill ที่ตรวจนับได้ แล้วค่อยปรับ pipeline และ warehouse **หลังได้รับความเห็นชอบ**; ตรวจผล notebook และ EDA อีกครั้งก่อน modeling

สิ่งที่ต้องตัดสินจากผู้ใช้ก่อนแก้จริง: **target/horizon และ decision cutoff**, ต้องการ feature bundle ยาวหรือทุก 31 features, และยอมรับ feature ที่ไม่มี historical release/vintage ในงาน EDA เท่านั้นหรือจะหา source เพิ่มสำหรับ backtest

## 16. ข้อสรุป

Missing ใน raw data ส่วนใหญ่มีรูปแบบที่สัมพันธ์กับปฏิทินตลาดและประวัติของแต่ละ series แต่ EDA ยังพบความเสี่ยงที่กระทบ modeling มากกว่า missing count เพียงอย่างเดียว: วันสังเกตข้อมูลถูกใช้แทนวันเผยแพร่, การ carry ค่าเก่าข้ามช่วงยาว, master อ่าน raw ต่างจาก clean market และ feature history ของแต่ละกลุ่มเริ่มไม่พร้อมกัน

ลำดับที่เหมาะสมคือ:

```text
Raw profiling and cadence review
    -> define observation and availability time
    -> choose feature set and research window
    -> group-specific cleaning with provenance flags
    -> reconcile clean tables with master features
    -> validate completeness and staleness
    -> EDA on prepared features
    -> time-aware modeling
```

ควรตัดสินใจเรื่อง release alignment และ feature window ก่อนปรับ pipeline แล้วจึงกำหนดกฎเฉพาะสำหรับ `DGS20`, `CPIAUCSL`/`UNRATE`, COT, market OHLC และ volume ตามผลข้างต้น
