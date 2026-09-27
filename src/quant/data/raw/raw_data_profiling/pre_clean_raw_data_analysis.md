# วิเคราะห์ raw data ก่อนคลีน — snapshot ของ branch `re-ingestion`

ปรับปรุงจากผลที่รันจริงใน [raw_data_quality_profile.ipynb](raw_data_quality_profile.ipynb), โค้ด [clean_pipeline.py](../../pipeline/clean_pipeline.py) และ [clean_run_manifest.json](../../cleaned/quality/clean_run_manifest.json) ณ 2026-09-27 ข้อมูลนี้เป็นผลจาก raw snapshot **9 ชุด** ที่ดึงใหม่ (`ingested_at` ในไฟล์อยู่ระหว่าง `2026-09-27T15:51:06`–`15:51:35` UTC) ไม่ใช่ raw 32 ชุดของรอบก่อน Snapshot SHA-256 ที่ notebook คำนวณและตรงกับ manifest คือ `c70629b302c3b1c7053a34ba50cd23b11c6c0efd808b1eefd0ffe1e8c3493c23`; หาก hash เปลี่ยนต้องรัน notebook/clean pipeline และทบทวนตัวเลขในเอกสารนี้ใหม่

ข้อสรุป: ปัญหาหลักคือ **coverage และความถี่ไม่เท่ากัน** (daily market, daily FRED, monthly CPI, weekly COT) ไม่ใช่ class imbalance ของ target ที่ยังไม่ได้กำหนด Pipeline คงทุก FRED observation row ใน macro long table; source-null มี `value=NaN`, `value_status=source_missing` และ audit แยก จากนั้นสร้าง feature ด้วยค่าจริงล่าสุดตาม observation date พร้อม provenance/อายุ/flag โดยยึดวันทองเป็นแกน หน้าต่าง 10 ปี `2016-09-24`–`2026-09-24` มี gold wide **2,581 วัน, null = 0** (วันแรกจริง `2016-09-26`) Raw COT ย้อนถึง `2015-01-06` แต่ยังแยกเป็น weekly table เพราะ report date ไม่ใช่ release/available date

คำถามที่ EDA นี้ช่วยตั้งสมมติฐานคือ “ผลตอบแทนทองคำรายวันสัมพันธ์กับเงิน, ดอลลาร์, หุ้น/ความผันผวน, real yield และดอกเบี้ยอย่างไรภายในวันที่สังเกตตรงกัน?” ส่วน CPI/COT ตรวจความสัมพันธ์ที่ native monthly/weekly grain แยกต่างหากเพื่อหลีกเลี่ยงการสมมติว่าเป็นค่ารายวัน โจทย์พยากรณ์, horizon, เวลาเทรด และการประเมินโมเดลยังต้องกำหนดเป็นขั้นถัดไป; ผลสหสัมพันธ์ใน notebook ไม่ใช่หลักฐานเชิงเหตุ–ผลหรือผล backtest

## 1. Data collection, grain และช่วงที่มีจริง

| Raw file / ตัวแปรหลัก | ผู้ให้ข้อมูล; ความถี่ของ observation | shape (แถว × คอลัมน์) | วันแรก–วันสุดท้าย | source null ในตัวแปรหลัก |
| :--- | :--- | ---: | :--- | ---: |
| `XAUUSD_raw.csv` / gold close | TradingView OANDA; วันซื้อขาย | 5,000 × 14 | 2007-06-06–2026-09-25 | 0 |
| `XAGUSD_raw.csv` / silver close | TradingView OANDA; วันซื้อขาย | 5,000 × 14 | 2007-06-06–2026-09-25 | 0 |
| `GSPC_raw.csv` / S&P 500 close | yfinance; วันซื้อขาย | 24,801 × 14 | 1927-12-30–2026-09-25 | 0 |
| `VIX_raw.csv` / VIX close | yfinance; วันซื้อขาย | 9,253 × 14 | 1990-01-02–2026-09-25 | 0 |
| `DX-Y_NYB_raw.csv` / DXY close | yfinance; วันซื้อขาย | 14,151 × 14 | 1971-01-04–2026-09-25 | 0 |
| `DFII10_raw.csv` / real yield 10Y | FRED; วันสังเกตของ Treasury | 6,191 × 5 | 2003-01-02–2026-09-24 | 254 |
| `DFF_raw.csv` / effective fed funds | FRED; daily observation รวมวันหยุด | 26,384 × 5 | 1954-07-01–2026-09-24 | 0 |
| `CPIAUCSL_raw.csv` / CPI | FRED; รายเดือน | 956 × 5 | 1947-01-01–2026-08-01 | 1 |
| `GOLD_COT_raw.csv` / gold positioning | CFTC; รายสัปดาห์ | 612 × 16 | 2015-01-06–2026-09-22 | 0 |

ความยาวประวัติของแต่ละ source ไม่ใช่จำนวนวันที่ join กันได้: `^GSPC` ย้อนหลังไกลแต่มีวันหยุดต่างจาก Spot; COT มีข้อมูลตั้งแต่ปี 2015 แต่เป็นรายงานรายสัปดาห์; CPI แถวหนึ่งแทนเดือน ไม่ใช่ทุกวัน การเติมย้อนหลังไปก่อนวันแรกของ source หรือสร้างแถวสำหรับวันที่ตลาดปิดจะทำให้ coverage ดูดีเกินจริง ทั้ง raw และ cleaned แบบ long ควรเก็บ native grain ไว้

Raw เก็บ `ingested_at`/session label เพื่อบอกการเก็บและวันที่อ้างอิง แต่ไม่ใช่ historical publication timestamp หรือเวลาที่ bar ปิด ตัวอย่าง TradingView แรกมี timestamp `2007-06-06 04:00:00+00:00` ซึ่งยืนยันได้เพียง timestamp ของแท่ง/label ไม่ยืนยันว่าแท่งปิด 17:00 New York; `volume` ก็เป็นค่าที่ feed รายงาน ไม่ยืนยันหน่วยว่าเป็น contracts หรือ tick volume FRED observation date และ COT report date ไม่ยืนยันว่าข้อมูลเผยแพร่ทันก่อนเวลาตัดสินใจเทรด เงื่อนไขสิทธิ์การใช้/เผยแพร่ซ้ำของแต่ละ provider ก็ไม่ได้อยู่ใน CSV

## 2. Data understanding: shape, missing, ค่ากลางและความผิดปกติ

Notebook มี inventory/ตัวอย่างแถว/dtype, นับ missing และ parse failure, ตรวจ key/date/source, วัด min–Q1–median–mean–Q3–max/std/skewness, ตรวจช่วงและ cadence, ดู distribution/return outlier, COT balance และความสัมพันธ์ระหว่าง series ตารางนี้เลือกตัวแปรหลักเพื่อสรุปในหน่วยต้นฉบับ **ตลอดช่วง raw ของแต่ละ series** จึงไม่ควรเทียบขนาดตัวเลขข้ามหน่วยหรือใช้ median ทั้งประวัติแทนวันปัจจุบัน

| ตัวแปร (หน่วย) | min | median | max |
| :--- | ---: | ---: | ---: |
| Gold close (USD/troy oz) | 641.450 | 1,386.044 | 5,418.545 |
| Silver close (USD/troy oz) | 9.050 | 19.767 | 116.850 |
| S&P 500 close (index points) | 4.400 | 103.940 | 7,798.990 |
| VIX close (index points) | 9.140 | 17.580 | 82.690 |
| DXY close (index points) | 71.330 | 96.000 | 164.720 |
| DFII10 (ร้อยละ) | -1.190 | 1.060 | 3.150 |
| DFF (ร้อยละ) | 0.040 | 4.260 | 22.360 |
| CPIAUCSL (index) | 21.480 | 110.200 | 334.131 |
| COT open interest (contracts) | 326,052 | 483,996.5 | 796,883 |

พบ source null ที่ `value` ของ FRED รวม **255 cells**: DFII10 254 (ประมาณ 4.10% ของแถว) และ CPI 1 ที่ observation month `2025-10-01`; DFF ไม่มี null รอบนี้ Notebook ไม่พบ invalid date, duplicate date, numeric parse failure หรือ source/symbol mismatch ใน 9 ชุดนี้ แต่การผ่าน validation เชิงรูปแบบไม่รับรองว่าราคาต้นทางถูกต้องทางเศรษฐศาสตร์

Scorecard จาก notebook §8.1 ครบหกมิติของ data quality: **Q1 completeness** ผ่านระดับ inventory 9/9 ไฟล์ แต่ไม่ใช่ cell completeness 100% เพราะ FRED ยังมี 255 source-null; **Q2 uniqueness** duplicate/invalid date 0; **Q3 consistency** symbol/source ผิด 0; **Q4 validity** numeric parse failure 0; **Q5 validity** market close ที่ว่างหรือไม่เป็นบวก 0; **Q6 accuracy proxy** COT net และ open-interest balance mismatch 0; **Q7 consistency proxy** OHLC ordering ผิด 0; **Q8 timeliness** observation date หลังวัน ingest 0. Q6–Q8 ไม่พิสูจน์ราคาจริงเทียบแหล่งภายนอกหรือเวลาที่ข้อมูลเผยแพร่จริง จึงไม่ใช้เป็นคำรับรอง PIT

การตรวจ cadence และแถวข้างเคียงจาก raw ก่อนตั้งกฎเติม: null ของ DFII10 ทั้ง 254 แถวเป็นวันจันทร์–ศุกร์ และห่างจาก **ค่าจริงก่อนหน้า 1 วัน (106 แถว) หรือ 3 วัน (148 แถว)**; ไม่มีช่วง null ติดต่อกันเกินหนึ่ง source row ใน snapshot นี้ ภายใน 10 ปีที่ใช้มี null 110 แถว จังหวะนี้สนับสนุนการใช้ค่า Treasury ล่าสุดแบบจำกัดอายุใน feature วันที่ไม่มี observation แต่ **ไม่ได้พิสูจน์จาก CSV เพียงอย่างเดียว** ว่าทุกวันเป็นวันหยุดทางการ ส่วน CPI เป็นรายเดือน: ก.ย. 2025 = `324.245`, ต.ค. ไม่มีค่า, พ.ย. = `325.063` ถ้าดูย้อนหลังแล้ว interpolation ได้ `324.654` แต่ต้องใช้ค่าพฤศจิกายนซึ่งเป็นอนาคตของเดือนตุลาคม จึงไม่ใช้ใน pipeline; wide ใช้ **324.245 จาก ก.ย.** เป็น last-known level ตาม observation date พร้อม `cpi_obs_date=2025-09-01` และ flag ข้ามเดือน null ขณะที่ macro long คงแถว CPI ของ ต.ค. ด้วย `value=NaN` ไม่สร้างค่า official ที่ไม่เคยรายงาน ไฟล์ CPI มีเพียง `date`/`value` เป็นเนื้อหาวัดจริง; `symbol`, `source`, `ingested_at` เป็น metadata ไม่ใช่ตัวแปรช่วยพยากรณ์ และความสัมพันธ์ CPI YoY กับ gold YoY ตลอดช่วง observation month ที่ทับซ้อนกันใน notebook มีเพียง `r=0.037` (218 คู่) จึงไม่รองรับการเติม CPI จากราคาทอง

Notebook วัดความถี่และ exact-date overlap ตลอด raw history ใน §5, FRED missing ใน §7, COT รายสัปดาห์ใน §8, ความสัมพันธ์ CPI รายเดือนใน §10 และตรวจซ้ำทุกคอลัมน์เฉพาะ 10 ปีใน §11. DFII10 มี 110 source-null rows ภายในช่วงนี้: อายุจากค่าจริงก่อนหน้า 1 วัน 45 แถว และ 3 วัน 65 แถว; ตารางแสดงวันและค่าจริงข้างเคียง ไม่ใช้ค่าถัดไปเป็นตัวเติม. Raw มี DFF ครบทุกวันปฏิทิน, DFII10 ครบทุกวันจันทร์–ศุกร์ (วันหยุดบางวันเป็น row ที่ value null), CPI ครบทุก observation month และ COT ห่างระหว่างรายงาน 6–8 วัน Pipeline ตรวจ native cadence แล้วหยุดหากแถวตามความถี่หายไปทั้งแถว; weekly COT ไม่ถูกแปลงเป็น daily feature

OHLC ของ XAUUSD และ XAGUSD ไม่พบแถวที่ไม่สอดคล้องกับ open/close ใน snapshot นี้ และ market series อื่นก็ไม่พบเช่นกัน. Volume เท่ากับศูนย์มี gold 0, silver 0, S&P 500 5,497, VIX 9,253 และ DXY 14,149 แถว; gold volume ที่ feed รายงานมีช่วง **4–2,759,675** และ null 0 จึงไม่ใช่ศูนย์ทั้งชุดใน raw ล่าสุด ศูนย์ในดัชนีไม่เท่ากับไม่มีการซื้อขาย จึงไม่ควรแปลงเป็น missing หรือเติม volume เดียวกันทุก ticker. Gold/Silver feed ใหม่จะถูกปฏิเสธก่อนบันทึกหาก volume ว่าง/ผิดรูปแบบ/ติดลบ/ศูนย์ทั้งชุด แต่ยังต้องตรวจความหมายหน่วย volume จากผู้ให้ข้อมูลก่อนใช้วิเคราะห์เชิงปริมาณ

Notebook คำนวณผลตอบแทนบน native market sessions แล้วใช้ Q1 ± 1.5×IQR เป็น **candidate ให้ review**: XAUUSD มี 260 จาก 4,999 ผลตอบแทนตลอด raw (ขอบประมาณ -2.161% และ +2.284%; ค่าสุดโต่งจริง -9.128% ถึง +10.857%). ภายใน 10 ปีมี 121 candidates จาก 2,581 returns. ผลตอบแทนสุดโต่งอาจเป็นเหตุการณ์ตลาดจริง ไม่ใช่ข้อมูลผิดโดยอัตโนมัติ; ดูวันที่, OHLC และ volume คู่กัน. `outlier_review_status` ใน wide จะติด `unresolved` ตาม IQR ของช่วงวิจัยแทนรายชื่อวันที่ hard-code เพื่อให้มนุษย์ตรวจ ไม่ลบ/เติมอัตโนมัติ

กราฟ temporal volatility ใน §6.3 ช่วยตีความ outlier: annualized std ของ gold native-session return ปี 2008 ประมาณ **31.09%**, ปี 2017 **9.99%**, ปี 2026 ถึง 25 ก.ย. **29.67%** แต่ปี 2026 ยังไม่ครบปี ความผันผวนเปลี่ยนตามช่วงตลาด จึงไม่ควรตัดค่าที่เกิน IQR ทิ้งอัตโนมัติหรือใช้ median ของทั้งประวัติแทนราคาวันใดวันหนึ่ง

ใน notebook การดูความสัมพันธ์แบบวันสังเกตเดียวกันพบ gold/silver return ประมาณ +0.786, gold/DXY return ประมาณ -0.410, gold/การเปลี่ยน real yield ประมาณ -0.261, และ S&P 500/VIX return ประมาณ -0.723 เป็น EDA เพื่อเลือกสมมติฐาน ไม่ใช่เหตุ–ผลหรือหลักฐานเชิงพยากรณ์; pair มีวันครบต่างกัน และ release-time ยังไม่พิสูจน์

เมื่อแยก native grain ใน §10, ความเปลี่ยนแปลง COT net positions กับผลตอบแทนทองระหว่าง report-date labels มี Pearson `r=0.550` จาก 611 คู่; CPI YoY กับ gold YoY บน observation-month labels มี `r=0.037` จาก 218 คู่ ค่าของ COT ยังไม่ใช่ข้อมูลที่ผู้ลงทุนรู้ ณ report date และความสัมพันธ์เหล่านี้ **ไม่ใช่สูตรเติม source-null**: CPI เดือน ต.ค. 2025 จึงใช้ค่าจริงก่อนหน้าแบบระบุที่มา ไม่อนุมานจากทองหรือ COT

### 2.1 Dtype ที่เหมาะกับข้อมูลแต่ละคอลัมน์และหน่วยความจำ

ใน notebook ใช้ `pd.read_csv(..., keep_default_na=False, low_memory=False)` โดย **ไม่บังคับ dtype** ให้ pandas อนุมานจากค่าทุกคอลัมน์ใน raw CSV; `keep_default_na=False` ยังทำให้เห็น `.`/ช่องว่างเพื่อแยก source missing และ parse failure คอลัมน์ตัวเลขที่มี `.` จึงอาจถูกอนุมานเป็น `object` แม้ค่าที่เหลือเป็นตัวเลข ตัว CSV ไม่มี dtype ติดไฟล์; dtype เป็นคุณสมบัติของ DataFrame หลังอ่าน ปัจจุบัน pipeline แปลงราคา/FRED เป็น `float64`, จำนวนสัญญาและ volume เป็น pandas nullable `Int64`, แต่เก็บคีย์วันที่/สถานะหลายตัวเป็นข้อความ แล้ว `to_csv` ก็ไม่ได้บันทึก dtype ไว้ให้รอบที่อ่านใหม่

ข้อเสนอต่อไปนี้เป็น **schema ของ DataFrame สำหรับ EDA ที่ประหยัด memory หลัง validation** ไม่ใช่การเปลี่ยน raw CSV หรือ pipeline ในรอบนี้ ชนิดจำนวนเต็มอ้างอิงช่วงค่าที่วัดจาก snapshot นี้; ทุกครั้งที่ ingest ใหม่ต้องตรวจ min/max/null ก่อน downcast

| คอลัมน์ใน raw market ทั้ง 5 ไฟล์ | dtype สำหรับ EDA | เหตุผล/เงื่อนไข |
| :--- | :--- | :--- |
| `timestamp` | `datetime64[ns, UTC]` | parse offset ด้วย `utc=True`; instant ตรงกับ `timestamp_utc` ทุกแถวรอบนี้ เก็บเพียงหนึ่งตัวใน clean ได้หลังตรวจซ้ำ |
| `open` | `float32` | ราคา; ใช้ `float64` หากต้องรักษาค่าต้นทาง/คำนวณที่ต้องการความละเอียดสูง |
| `high` | `float32` | เช่นเดียวกับ `open` |
| `low` | `float32` | เช่นเดียวกับ `open` |
| `close` | `float32` | เช่นเดียวกับ `open`; คำนวณ return/ทดสอบความคลาดเคลื่อนก่อนใช้จริง |
| `adj_close` | `float32` | รอบนี้เท่ากับ `close` ทุกแถว แต่ยังคงชื่อ/ความหมายแยกไว้และตรวจใหม่เมื่อ ingest |
| `volume` | `int64` สำหรับ GSPC; `int32`/nullable integer สำหรับ XAUUSD, XAGUSD, VIX, DX-Y_NYB ตามค่าที่ตรวจ | GSPC สูงสุด **11,456,230,000** เกิน `int32`; หากรวม 5 market เป็นคอลัมน์เดียวต้องใช้ `int64` |
| `dividends` | `float32` | รอบนี้เป็น 0 ทุกแถว; pipeline ไม่ใช้ ควรตัดจาก clean ได้หลังตรวจว่าไม่มีเหตุการณ์จริง |
| `stock_splits` | `float32` | เช่นเดียวกับ `dividends`; อย่าบังคับเป็นศูนย์สำหรับ snapshot ใหม่ |
| `timestamp_utc` | `datetime64[ns, UTC]` | เก็บ instant มาตรฐานสำหรับแปลงโซนเวลา; ไม่ใช่เวลา bar ปิด |
| `date` | `datetime64[ns]` | วันอ้างอิง/session label ไม่ใช่ instant UTC |
| `symbol` | `category` | ค่าซ้ำมาก; 1 ค่า/ไฟล์และ 5 ค่าเมื่อรวม market |
| `source` | `category` | 1 ค่า/ไฟล์; validate แล้วอาจเก็บเป็น metadata แทนคอลัมน์รายแถว |
| `ingested_at` | `datetime64[ns, UTC]` | รอบนี้ 1 ค่า/ไฟล์; หลังตรวจความสม่ำเสมอเก็บใน manifest/snapshot metadata ครั้งเดียวได้ |

| คอลัมน์ใน raw FRED ทั้ง 3 ไฟล์ | dtype สำหรับ EDA | เหตุผล/เงื่อนไข |
| :--- | :--- | :--- |
| `date` | `datetime64[ns]` | วัน observation; CPI มี grain รายเดือนแม้ใช้ dtype วัน |
| `value` | `float32` พร้อม `NaN` | แปลง `.`/ช่องว่างเป็น null **ก่อน** cast; ห้ามทำ missing ให้เป็น 0; ถ้าต้องรักษาค่าทศนิยมต้นทางมากกว่า memory ใช้ `float64` |
| `symbol` | `category` | ระบุ series 3 ค่าเมื่อรวมไฟล์ |
| `source` | `category` | ค่า `fred` ซ้ำทุกแถว; ยังต้อง validate ก่อนลดรูป |
| `ingested_at` | `datetime64[ns, UTC]` | metadata ระดับ snapshot หลังตรวจว่าไฟล์มีค่าเดียว |

| คอลัมน์ใน raw COT | dtype สำหรับ EDA | เหตุผล/เงื่อนไข |
| :--- | :--- | :--- |
| `date` | `datetime64[ns]` | report/observation date รายสัปดาห์ ไม่ใช่ verified release time |
| `market_name` | `category` | รอบนี้มีชื่อเดียว |
| `open_interest` | `int32` | จำนวน contracts; ช่วงที่พบ 326,052–796,883 |
| `noncomm_long` | `int32` | จำนวนเต็ม ไม่มี null ใน snapshot |
| `noncomm_short` | `int32` | เช่นเดียวกัน |
| `noncomm_spread` | `int32` | เช่นเดียวกัน |
| `comm_long` | `int32` | เช่นเดียวกัน |
| `comm_short` | `int32` | เช่นเดียวกัน |
| `reportable_long` | `int32` | เช่นเดียวกัน |
| `reportable_short` | `int32` | เช่นเดียวกัน |
| `nonreportable_long` | `int32` | เช่นเดียวกัน |
| `nonreportable_short` | `int32` | เช่นเดียวกัน |
| `net_speculative_position` | `int32` แบบมีเครื่องหมาย | อาจติดลบ (ต่ำสุด -38,175); ห้ามใช้ unsigned integer; ตรวจเทียบ long−short |
| `symbol` | `category` | ค่า `GOLD_COT` ซ้ำ |
| `source` | `category` | ค่า `cftc` ซ้ำ |
| `ingested_at` | `datetime64[ns, UTC]` | metadata ระดับ snapshot หลัง validation |

Notebook §12 ทดลอง cast สำเนาของทุกคอลัมน์ใน raw 9 ไฟล์โดยยังไม่ตัดคอลัมน์ แล้ววัด `DataFrame.memory_usage(deep=True)` เทียบกับ pandas dtype inference ของ §2: **34.38 MiB → 4.50 MiB** (ลดประมาณ **86.9%**). เป็น RAM ใน pandas ไม่ใช่ขนาด CSV; baseline ที่บังคับอ่านเป็น string เป็นคนละกรณี. ค่า float32 มี absolute rounding error สูงสุด `0.000234375` ใน snapshot นี้ จึงยังใช้ `float64` ในชั้นคำนวณหลักจนกว่าจะกำหนด precision tolerance

ก่อน cast ให้ตรวจ invalid token ด้วย `errors="raise"`, แยก source null ตามกฎเดิม, ยืนยันช่วงค่า/จำนวนเต็ม/ไม่ล้น dtype และตรวจ key/date อีกครั้ง หากจำนวนเต็มมี null ใน snapshot ใหม่ให้ใช้ pandas nullable `Int32`/`Int64` ตามช่วงค่า ไม่ปล่อยให้กลายเป็น `float64` หรือเติมศูนย์เพื่อบังคับ dtype คอลัมน์ที่ไม่ใช้จริง เช่น `dividends`, `stock_splits`, `timestamp` ที่ซ้ำ instant หรือ `ingested_at` ที่คงที่ต่อไฟล์ จะลด memory ได้อีกใน clean layer **หลัง** ตรวจเงื่อนไข แต่ raw ต้องคงไว้สำหรับ audit หากต้องการรักษา schema ข้ามการบันทึก/อ่าน ควรใช้ Parquet หรือกำหนด `dtype`/`parse_dates` ตอนอ่าน CSV อีกครั้ง

## 3. กฎการคลีนที่ทำอยู่จริงใน pipeline

| ชั้น / สิ่งที่ตรวจ | กฎปัจจุบัน | ทำไม / ข้อจำกัด |
| :--- | :--- | :--- |
| Raw validation | รายชื่อ `*_raw.csv` ต้องตรง catalog ทั้ง 9 ไฟล์พอดี ไม่มีไฟล์เก่าค้าง, required columns, ไม่ว่าง, วัน parse ได้และไม่ซ้ำใน series, `symbol`/`source` ตรง; ตัวเลขที่ไม่ใช่ null token ต้อง parse ได้และ finite; จำนวนสัญญาเป็นจำนวนเต็ม; ตรวจ native cadence ของ DFF/DFII10/CPI/COT | หยุด pipeline เมื่อ inventory/schema/key/source หรือแถวตามความถี่ต้นทางผิด ไม่แอบแทนตัวเลขผิดด้วย median |
| Market long table | รักษา OHLCV ต้นทาง; ราคาปิดไม่เป็นบวกถูก flag `invalid_close`; ตรวจ `ohlc_valid`, แยก `volume_status` เป็น zero/missing/negative/not-applicable; แปลง UTC session-label เป็นเวลาไทย | ไม่ปรับ high/low เพื่อบังคับ consistency และไม่ใช้ volume ศูนย์เป็นข้อมูลเดียวกันทุกสินทรัพย์; market long table ยังเก็บแถวที่ OHLC flag ไม่ผ่าน |
| FRED long table | parse `.`/ช่องว่างเป็น source null; คงทุก observation row โดย `value=NaN`, `value_status=source_missing` เมื่อค่าต้นทางว่าง มิฉะนั้น `observed`; `source_obs_date=obs_date`; ไม่ส่ง `age_days` ที่เป็น 0 ทุกแถว; บันทึก audit เพิ่ม | แถว CPI ต.ค. 2025 ยังอยู่แต่ไม่มีตัวเลข ไม่แอบใช้ Sep เป็นค่า official ของ Oct; audit เก็บวันที่ก่อน/หลังและอายุ gap แยกต่างหาก |
| COT long table | ตรวจ schema/วันที่/จำนวนเต็ม แล้วคำนวณ `net_speculative_position=noncomm_long−noncomm_short`; ปฏิเสธแถวที่สมการ net/open-interest ไม่สมดุล | Notebook ไม่พบ mismatch ใน snapshot นี้; ให้ accounting check เป็น validation gate ก่อนเข้า DB |
| Gold-session wide EDA | คำนวณ gold return จาก native gold sessions; ราคาตลาดอื่นใช้ค่าตรงวันถ้ามี มิฉะนั้นใช้ราคาปิด **ล่าสุดที่มีจริง** เฉพาะแถวที่ไม่มี source session, มี observation ถัดไปยืนยันว่าไม่ใช่ขอบ snapshot และอายุ ≤3 วัน; เก็บ `<feature>_obs_date`, `_age_days`, `_is_carried` | ราคาของวันปิดไม่ถูกแต่งขึ้น: คอลัมน์ราคาตลาดอื่นใน wide หมายถึง latest-known close; `sp500_return_1d` บนวันปิดหมายถึง return ของ S&P session ล่าสุด ไม่ใช่ผลตอบแทน 0 ของวันนั้น; flag/บันทึก 202 market as-of uses |
| Outlier review ใน wide | คำนวณ Tukey 1.5×IQR จาก gold native-session returns ภายใน 10 ปี; ติด `unresolved` ให้วันที่เป็น candidate และเก็บจำนวนใน manifest | ไม่ลบหรือปรับราคาสุดโต่งอัตโนมัติ; threshold เป็น descriptive EDA ไม่ใช่ feature ที่ปลอด leakage สำหรับ backtest |
| DFF/DFII10 ใน wide EDA | exact observation ถ้ามี; ถ้าเป็น source-null แถวเดี่ยวภายใน snapshot ใช้ค่าจริงก่อนหน้าอายุ ≤3 วันสำหรับทั้งสอง series ตามช่วง 1–3 วันที่ EDA พบ; ไม่มีค่าทันขอบท้ายให้กันวันออกพร้อมเหตุผล | DFII10 110 source-null **ไม่ถูกเติมใน macro** แต่ 85 วันทองใน wide ใช้ latest-known yield; cap เป็นกฎ feature ไม่ใช่หลักฐานว่าค่าที่ carry เป็น yield จริงของวันนั้น |
| CPI ใน wide EDA | ใช้ observation **ที่มีค่าจริงล่าสุด** ตามวันที่อ้างอิง ไม่เกิน 2 observation months; คำนวณ month lag ภายในเพื่อบังคับ cap แต่ไม่ส่งคอลัมน์ `cpi_observation_month_lag`; คง `cpi_obs_date`, `cpi_age_days` และ flag `skipped_null_period` | เดือน ต.ค. 2025 ไม่มีค่า official; `cpi_is_carried=23` หมายถึง 23 gold dates ที่ข้ามเดือน null ใน wide ไม่ใช่ CPI ที่วัดใหม่ ไม่ใช้ Nov ย้อนเติม Oct |
| Output/audit | เลือกปลายช่วงจาก gold date ล่าสุดที่ผ่านกฎ daily-source edge, นับถอย 10 ปีแล้วครอป 4 ตาราง; เมื่อไม่มีค่าที่ใช้ได้จึง exclude พร้อมเหตุผล; ยอม null เฉพาะ `macro.value` ที่มี status `source_missing`; wide/market/COT ยัง 0 null | `macro_source_missing.csv` แสดง 111 source-null, `market_asof_uses.csv` แสดง 202 ครั้งที่ใช้ close ก่อนหน้า, exclusions ภายในช่วงว่าง; raw ไม่ถูกแก้ และ wide ยังไม่รับประกัน point-in-time |

ผลรันที่ตรวจหลังเผยแพร่: `cleaned_market_prices.csv` **12,703 แถว/0 null**, `cleaned_macro_indicators.csv` **6,381/111 null เฉพาะ value**, `cleaned_cot_positioning.csv` **522/0**, `quant_daily_features.csv` **2,581/0**. Gold sessions ในหน้าต่างครบ 2,581 วัน; 70 วันที่เคยถูกตัดกลับมาอยู่ใน wide โดยไม่มีราคาวันตลาดปิดที่แต่งขึ้น และไม่มี exclusion ภายในหน้าต่าง `2026-09-25` อยู่นอกปลายหน้าต่างเพราะ DFF/DFII10 ยังไม่มาถึง ดู [macro source-missing audit](../../cleaned/quality/macro_source_missing.csv), [market as-of audit](../../cleaned/quality/market_asof_uses.csv), [gold-date exclusions](../../cleaned/quality/quant_daily_features_exclusions.csv) และ SHA-256 ใน manifest ล่าสุด

## 4. จะจัดการ missing ตาม daily / weekly / monthly อย่างไร

หลักคือ **แยก “ไม่มีแถวเพราะปฏิทิน”, “มีแถวแต่ source null”, “ยังไม่เริ่มเก็บ”, และ “snapshot ยังมาไม่ถึง”** ก่อนเลือกกฎ เป้าหมาย 0 null ใช้กับ gold-session wide ไม่ใช่ source-clean macro: (1) คง source-null row ใน macro ด้วย `value=NaN` และ audit, (2) ใช้ค่าจริงล่าสุดใน gold-session feature พร้อม source date/age/flag และจำกัดอายุ, (3) กันเฉพาะวันที่ไม่มี feature ที่ใช้ได้ออกจาก wide โดยไม่ลบแถว raw/long, (4) ไม่เติม 0, median, ค่าถัดไป หรือ `ffill()` ไร้ขอบเขต Raw ยังเก็บช่องว่างดั้งเดิม

- **Daily market:** เลือก gold trading sessions เท่านั้น; หากตลาดอื่นไม่มี row ตรงวันและมีค่าก่อนหน้าอายุ ≤3 วันพร้อม observation ภายหลังยืนยันว่าไม่ใช่ขอบ snapshot ให้ wide ใช้ close ของ session ก่อนหน้าเป็น last-known feature พร้อมวันที่/อายุ/flag และ audit แยก หากมี row แต่ close ผิด ไม่ carry ทับโดยไม่ตรวจ; ไม่มีการสร้าง 0 return ของวันตลาดปิด วันซึ่งทองปิดไม่ต้องสร้างแถว all-null
- **Daily FRED:** long macro คง source-null 110 DFII10 ในสิบปีเป็นแถว `value=NaN` และบันทึก audit. Wide ใช้ latest-known yield สำหรับช่องว่าง source row เดี่ยวอายุ ≤3 วัน; รอบนี้ใช้ 85 วันทอง (รวมวันที่เคยถูกตัด) DFF raw มีค่าในทุกวันในหน้าต่าง; ถ้า snapshot ใหม่มี source-null แถวเดี่ยวใช้ prior อายุ ≤3 วันพร้อม flag; gap ยาว/ไม่มี prior/ขอบ snapshot ให้กันวันออก ไม่แอบใช้ค่าถัดไป
- **Monthly CPI:** long macro คงแถว ต.ค. 2025 แต่ `value=NaN`, `value_status=source_missing`; raw/audit ยังบอกเดือนที่ขาด Wide ใช้ค่า Sep 2025 เป็น **latest observed CPI ตาม observation date** เฉพาะเมื่อ month lag ≤2 พร้อม flag ข้ามเดือน null; ไม่เรียกว่า CPI ต.ค. และไม่เอา Nov ย้อนเติม ก่อนใช้พยากรณ์ต้องจัดแนวตามวันเผยแพร่จริง—เช่น Sep 2025 เพิ่งเผยแพร่ 24 ต.ค. 2025 ไม่ใช่ 1 ก.ย. [BLS](https://www.bls.gov/cpi/additional-resources/2025-federal-government-shutdown-impact-cpi-faq.htm)
- **Weekly COT:** ตอนนี้อยู่ใน long table แยก **ยังไม่รวมใน `quant_daily_features.csv`** แม้มีค่าครบใน native weekly rows การจะใส่รายวันต้องรู้ publication/available date จริง แล้ว as-of join เฉพาะหลังเผยแพร่และกำหนด max age ตามรอบรายงาน; ห้ามถือ `report_date` (วันอ้างอิง) เป็นวันตลาดรู้ค่า ปัจจุบันยัง **ไม่มีกฎ carry COT ลง daily wide**
- **Outlier/OHLC:** ไม่ใช่ missing โดยนิยาม แยกคิว review/quality flag จาก imputation; หาก OHLC ใช้ทำ target หรือ feature ต้องตัดสินใจเป็นรายกรณีหรือใช้ close-only พร้อมข้อจำกัด ไม่แก้ high/low แบบไม่มีหลักฐาน

ผลที่ได้คือ macro long คง 111 source-null rows อย่างซื่อสัตย์ ส่วน wide/market/COT ยัง 0 null โดย **ไม่ต้องลบ 70 gold sessions ภายในหน้าต่าง** และไม่สร้าง official observation ที่ไม่มีจริง ตัวเลขบางตัวใน wide คือ latest-known feature ไม่ใช่ค่าวัดใหม่ในวันนั้น; คำว่า null-free ของ wide จึงเป็นผลของ schema/policy ไม่ใช่หลักฐานว่า point-in-time ถูกต้อง วันหยุดที่ไม่มี raw row ไม่ใช่ null ที่ต้องสร้างแถวใหม่

Post-clean audit จากการรันล่าสุดด้วย policy `observation_date_eda_v6_compact_macro_and_wide_10y`: macro มี 7 คอลัมน์และ 111 null เฉพาะ `value`; wide มี 45 คอลัมน์/0 null, 2,581 วันเท่ากับ gold sessions ในหน้าต่างและ exclusion 0. Raw 10-year gold return IQR พบ 121 candidates และ wide ติด `outlier_review_status=unresolved` **121** วัน. Market as-of audit มี 202 ครั้งใน 70 unique dates (`^GSPC` 68, `^VIX` 66, `DX-Y.NYB` 68); นี่คือการ reuse ค่า session ล่าสุดอย่างเปิดเผย ไม่ใช่การวัดราคาของวันตลาดปิด

## 5. เลือกช่วง 9–10 ปีที่ครบได้หรือไม่

**ได้ และ pipeline ทำแล้ว** หากนิยาม wide ว่าทองมีราคาจริงทุกวัน และตลาดอื่น/FRED มีค่าตรงวันหรือ latest-known ที่ผ่าน cap โดยไม่บังคับ COT Pipeline นับถอยจาก **วันล่าสุดที่ผ่านกฎ 2026-09-24** ไม่ใช่จาก raw gold ล่าสุด 2026-09-25 หรือวันที่รันเครื่อง เพื่อไม่ให้ snapshot edge ถูกเติมเงียบ ๆ

| ทางเลือก | cutoff ปฏิทินถึง 2026-09-24 | วันซื้อขายทองแรกที่อยู่ในช่วง | candidate gold sessions | retained ครบค่า | วันที่ถูกตัดในช่วง |
| :--- | :--- | :--- | ---: | ---: | :--- |
| ย้อน 10 ปี (pipeline ปัจจุบัน) | 2016-09-24 | 2016-09-26 | 2,581 | **2,581**, null 0 | 0 วัน; 70 วันเดิมใช้ market as-of |
| ย้อน 9 ปี (subset ของ output) | 2017-09-24 | 2017-09-25 | 2,324 | **2,324**, null 0 | 0 วันใน snapshot นี้ |

Notebook §11 ตรวจ raw ทุกคอลัมน์ซ้ำในช่วง 10 ปี: XAUUSD/XAGUSD มี 2,581 แถวต่อไฟล์, GSPC 2,513, VIX 2,515, DXY 2,513, DFII10 2,609, DFF 3,653, CPI 119 เดือน, COT 522 สัปดาห์. ทุกชุดมี duplicate date/full row, invalid date, wrong symbol/source และ numeric parse failure = **0**; source-null cells เหลือ DFII10 **110**, CPI **1**. Gold-session wide รุ่นใหม่ครอบคลุม **2,581/2,581 = 100%** ของ candidate sessions ในหน้าต่าง; การครบนี้หมายถึงใช้ last-known feature ตามกฎ ไม่ใช่ราคาจริงตรงวันของทุกตลาด. §11 ยังวัด min/p01/Q1/median/mean/Q3/p99/max/std ทุก numeric field ในช่วงนี้และ pair-count ของความสัมพันธ์บนวันเดียวกัน

### 5.1 ค่ากลางและช่วงค่าเฉพาะสิบปี (raw ก่อนเติมค่า)

| ตัวแปรและหน่วยต้นทาง | valid rows | min | median | max |
| :--- | ---: | ---: | ---: | ---: |
| Gold close (USD/troy oz) | 2,581 | 1,128.164 | 1,809.900 | 5,418.545 |
| Silver close (USD/troy oz) | 2,581 | 11.986 | 22.804 | 116.850 |
| S&P 500 close (index points) | 2,513 | 2,085.180 | 3,969.610 | 7,798.990 |
| VIX close (index points) | 2,515 | 9.140 | 16.930 | 82.690 |
| DXY close (index points) | 2,513 | 88.590 | 98.370 | 114.110 |
| DFII10 (percent) | 2,499 | -1.190 | 0.740 | 2.850 |
| DFF (percent) | 3,653 | 0.040 | 2.180 | 5.330 |
| CPIAUCSL (index) | 118 | 241.741 | 273.293 | 334.131 |
| COT open interest (contracts) | 522 | 326,052 | 489,302 | 796,883 |
| COT net speculative position (contracts) | 522 | -38,175 | 193,684 | 353,649 |

Notebook ยังรายงาน p01/Q1/mean/Q3/p99/std ของ **ทุก** numeric field ไม่ใช่เฉพาะตัวแปรในตารางนี้ ตัวเลขใช้หน่วยต่างกันจึงเทียบระดับกันตรง ๆ ไม่ได้ และเป็นค่า raw ที่ยังไม่ได้เติม source null. ตัวอย่าง S&P median ตลอดประวัติ 1927–2026 เท่ากับ 103.940 แต่ median ในสิบปีเท่ากับ 3,969.610; จึงไม่สมเหตุผลที่จะใช้ median ทั้งประวัติเติมราคาตลาดรายวันหรืออธิบายตลาดช่วงวิจัย

### 5.2 ความครอบคลุมและความสัมพันธ์หลังเลือกช่วง

เทียบกับ gold 2,581 sessions, จำนวนวันที่ **ไม่มีค่าจริงตรงวัน** แยกตาม raw daily source คือ S&P 500 68, VIX 66, DXY 68, DFII10 85, DFF 0. จำนวนเหล่านี้ซ้อนวันกันได้และไม่ใช่ 70 วันที่เคยถูกตัดแบบบวกตรง ๆ; DFII10 มีทั้ง source-null row และวันที่ gold เปิดแต่ Treasury ไม่มี observation. CPI/COT เป็น monthly/weekly จึง **ไม่คาดหวัง** ให้มีค่าตรงทุกวันทอง. แถว 10 ปีทุกไฟล์ไม่มี duplicate/full-row duplicate/invalid date/source mismatch และ FRED ยังมี native rows ครบตาม daily weekday/monthly cadence แม้บาง `value` ว่าง

Correlation บน exact observation dates ในสิบปี: gold–silver daily return `r=0.782` (2,581 คู่), gold–DXY `r=-0.447` (2,513 คู่), gold–การเปลี่ยน DFII10 `r=-0.352` (2,496 คู่), S&P–VIX daily return `r=-0.711` (2,513 คู่), gold–การเปลี่ยน DFF `r=-0.011` (2,581 คู่). Pair count ต่างกันเพราะปฏิทินและ source null; association ที่แรงขึ้น/อ่อนลงเมื่อเทียบ full history แสดงความไวต่อช่วงเวลาที่เลือก ไม่ใช่เหตุผลให้เดาค่าของ series ที่ขาดจากอีก series หนึ่ง

ใช้ **10-year lookback 2016-09-24 ถึง 2026-09-24** (แถว gold แรกจริง 2016-09-26) เพื่อมีตัวอย่างมากกว่า 9 ปีและครอบคลุมหลายสภาวะตลาด ในขั้น map ใช้ observation ก่อน cutoff เป็น seed ได้เมื่อจำเป็น เช่น CPI `2016-09-01` สำหรับ gold วันที่ `2016-09-26`, แล้วครอป CSV ทั้ง 4 ที่เผยแพร่ให้อยู่ในหน้าต่าง; provenance ยังคงบอก source date จริง เมื่อ ingest ใหม่ pipeline จะคำนวณปลายช่วงและ cutoff ใหม่และตรวจ null/count อีกครั้ง

**COT มี raw history ครอบคลุมช่วง 10 ปีแล้ว:** archive ปัจจุบันเริ่ม `2015-01-06` และ cleaned COT ที่ crop ตาม window เริ่ม `2016-09-27` ถึง `2026-09-22`. อย่างไรก็ตาม COT ยังควรแยกเป็น weekly analysis/source-clean table จนกว่าจะมี verified release/available time; ไม่ควรสร้าง daily rows หรือเติมย้อนหลังนอกช่วงที่ archive มีจริง

## 6. สิ่งที่ยังต้องตัดสินใจก่อนใช้เป็น model/backtest

1. กำหนด target, forecast horizon และเวลาตัดสินใจ (ก่อน/หลัง market close) ให้ชัด; session label ใน raw ยังไม่ใช่ bar-end timestamp
2. หา historical release/available timestamps และ vintage สำหรับ FRED/COT; `availability_mode=exploratory_observation_date_aligned_not_pit` ปัจจุบันจึงใช้วิเคราะห์/สอนเรื่อง data quality ได้ แต่ **ยังไม่ใช่ point-in-time-safe model dataset** โดยเฉพาะ CPI ที่ monthly observation date เป็นวันที่ 1 ของเดือน
3. ตรวจความหมาย adjusted close, OHLC ที่ flag ผิด และวัน outlier สำคัญก่อนใช้เป็น feature/target; Spot Gold ที่ใช้อยู่ไม่ใช่ futures ที่ต้อง rollover
4. ถ้าจะรวม COT หรือเปลี่ยนชุด feature ให้คำนวณ overlap, staleness, retained-row count และ null audit ใหม่; อย่าใช้ตัวเลข 2,581 แถวอ้างว่า “ครบทุก 9 raw sources ในวันเดียวกัน” เพราะ market as-of ใช้ค่าก่อนหน้าและ COT ยังไม่ได้อยู่ใน daily wide
5. แยก train/validation/test ตามเวลา และเลือกช่วงโดยความพร้อมใช้ข้อมูลกับโจทย์วิจัย ไม่เลือกย้อนหลังจากผลทดสอบที่ดีที่สุด

เอกสารนี้สรุปสิ่งที่ **pipeline ทำแล้ว** กับ **ข้อเสนอสำหรับขั้น model** แยกกัน และสอดคล้องกับ notebook ที่รันบน raw snapshot เดียวกัน การใช้ alignment ตาม observation date ใน EDA เป็นข้อจำกัดที่ต้องรายงาน ไม่ใช่ข้อสรุปว่าข้อมูลนั้นทราบได้จริง ณ วันซื้อขาย

## 7. เชื่อมกับข้อกำหนด Project DS-DN Description 2569

Data Requirements: มีข้อมูลจริง 4 provider/9 series, บอกวิธีดึง, grain, หน่วย, ช่วงเวลาและข้อจำกัด; **license/สิทธิ์เผยแพร่ซ้ำยังต้องตรวจจากผู้ให้บริการ** เพราะ raw CSV ไม่บันทึกเงื่อนไขนี้. Data Quality: notebook §3–8 และ §11 ตรวจ completeness, validity, uniqueness, consistency, timeliness และ accounting/OHLC เป็น accuracy proxy พร้อมกฎ Q1–Q8; ไม่อ้างว่าพิสูจน์ค่าตลาดจริงจากภายนอกแล้ว. EDA: distribution, missing, temporal pattern, outlier, relationships และช่วง 10 ปีครบใน notebook. Data Engineering: ingestion script, clean 4 ตาราง, manifest/audits และ PostgreSQL loader ครอบคลุม ingestion/cleaning/transformation/integration/storage; ต้องสาธิตรันซ้ำและยืนยัน DB จริง. ส่วนคำถามวิจัย, baseline model, time-split evaluation, error analysis และ interpretation เชิงพยากรณ์ยังเป็นงานขั้น Data Science ไม่ใช่ผลของ raw EDA นี้

ตำแหน่งผลวิเคราะห์จาก notebook ทุกส่วนในเอกสารนี้:

| Notebook section | สิ่งที่นำมาใช้ตัดสินใจ | เอกสารนี้ |
| :--- | :--- | :--- |
| §1–2 setup, catalog, inventory/info/examples/provenance | ยืนยัน 9 ไฟล์, shape, hash, grain, วิธีดึงและข้อจำกัด | §1 และ §2.1 |
| §3–4 missing/statistics/keys | source null 255, min/median/max, duplicate/parse failure | §2 |
| §5 coverage/cadence | แยก native row, วันตลาดปิดและ same-date overlap | §1, §4–5 |
| §6 distribution/outlier/temporal | return IQR เป็นคิว review; volume zero ตาม symbol และความผันผวนเปลี่ยนตามปี | §2–3 |
| §7–8 FRED/COT/accounting/quality rules | source-null audit, bounded last-known feature, COT balance, Q1–Q8 และความเสี่ยงจาก report date | §2–4 |
| §9–10 daily/monthly/weekly relationships | ดู correlation พร้อม grain/pair count แต่ไม่ใช้เป็นสูตรเติมค่า | §2 และ §5.2 |
| §11 raw 10-year recheck | ทุกฟิลด์/คีย์/สถิติ/วันขาด/outlier/retention ในช่วงที่จะใช้จริง | §5 |
| §12 dtypes/memory | ทดลอง downcast สำเนาและวัด precision/RAM | §2.1 |
| §13–14 decisions/project brief | กฎคลีนที่ทำจริง, สิ่งที่ยังไม่เป็น PIT และข้อกำหนดโปรเจคที่ยังรอ | §3–4 และ §6–7 |
