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

## 5. ทำไมหลาย files จึง missing วันเดียวกัน

การที่หลาย series หายพร้อมกันไม่ได้แปลว่าไฟล์เสียทีละไฟล์เสมอไป สาเหตุที่เป็นไปได้ตาม pattern ของ raw data คือ:

1. **Common market calendar** — Treasury yield และ credit spread ไม่มี observation ในวันหยุดตลาดเดียวกัน
2. **Common publication schedule** — ข้อมูลบางชุดประกาศเฉพาะวันทำการหรือวันที่มีการสังเกตจริง
3. **Different series history** — แต่ละ maturity เริ่มมีข้อมูลและมีช่วงประวัติไม่เท่ากัน
4. **Shared source/release gap** — เช่น CPI และ UNRATE หายตรงกันในเดือนเดียวกัน
5. **Series-specific long gap** — เช่น DGS20 มีช่วงหายต่อเนื่องหลายปี ซึ่งไม่ควรถูกจัดเป็น holiday gap ปกติ

## 6. การตีความ missing ก่อน cleaning

ควรแยก missing ออกเป็นประเภทก่อนเลือกวิธีจัดการ:

| Missing type | ตัวอย่าง | แนวทางเบื้องต้น |
| :--- | :--- | :--- |
| Market holiday / non-observation | Treasury yield หายหนึ่งวันในวันหยุด | เก็บไว้ใน raw; เติมได้เฉพาะตอนสร้าง daily feature และต้องติด flag |
| ก่อน series เริ่มมีข้อมูล | Series ที่มีประวัติเริ่มช้ากว่า base calendar | ห้าม backward-fill; ใช้เป็น structural missing |
| Short source gap | หายหนึ่งหรือสองวันระหว่างค่าที่มี | ตรวจ gap length และพิจารณา bounded forward-fill |
| Long historical gap | DGS20 ช่วง 1987–1993 | ไม่ควรเติมอัตโนมัติ; อาจกำหนด series start date หรือคงเป็น NaN |
| Monthly release gap | CPI/UNRATE วันที่ `2025-10-01` | ตรวจ source/API ก่อน; อย่าเติมใน raw หรือ cleaned source โดยไม่มี provenance |

## 7. สิ่งที่ต้องระวังก่อนเข้าสู่ EDA และ modeling

- Raw layer ควรเก็บ missing ไว้เหมือนเดิมเพื่อให้ตรวจสอบย้อนหลังได้
- ไม่ควรใช้ `ffill()` กับ FRED ทุก frequency ด้วยกฎเดียวกัน
- Daily series ควรกำหนด maximum gap length ที่อนุญาตให้เติม เช่น จำนวน trading days ที่สั้นและมีเหตุผล
- Monthly และ weekly series ควร align แบบ as-of โดยแยก observation date ออกจาก release date หากต้องการป้องกัน look-ahead bias
- ทุกการเติมค่าควรมี metadata เช่น `is_imputed`, `imputation_method` และ `gap_length`
- ไม่ควรเติม CFTC position เป็นศูนย์โดยอัตโนมัติ เพราะ missing ไม่ได้หมายความว่า position เป็นศูนย์
- Master feature table ควรแยก structural missing ออกจาก missing ที่เกิดจากวันหยุด และควรตรวจ null หลัง feature-building อีกครั้ง

## 8. ข้อสรุป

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
