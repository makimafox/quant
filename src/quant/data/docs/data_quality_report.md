# Data quality report — re-ingestion snapshot, 2026-09-27

รายงานนี้สรุปผลจาก [raw EDA notebook](../raw/raw_data_profiling/raw_data_quality_profile.ipynb), [pre-clean analysis](../raw/raw_data_profiling/pre_clean_raw_data_analysis.md) และ `src/quant/data/cleaned/quality/clean_run_manifest.json` ของ raw 9 ไฟล์ปัจจุบัน ไม่ใช่ 32 ไฟล์ในเอกสาร archive ตัวเลขเปลี่ยนได้เมื่อ ingest ใหม่; ตรวจ `raw_file_sha256` ใน manifest ก่อนนำรายงานนี้ไปอ้างอิง

## ขอบเขตและนิยามความครบ

ผู้ให้ข้อมูล 4 ทาง: TradingView/OANDA feed 2 series, Yahoo Finance ผ่าน yfinance 3 series, FRED 3 series และ CFTC 1 series. ความถี่มี market sessions, daily FRED, monthly CPI และ weekly COT การไม่มีแถวในวันที่ตลาดปิดไม่ใช่ source-null; การมีแถว DFII10/CPI แต่ `value` ว่างเป็น source-null จริง ส่วนวันที่ source ยังไม่เริ่มหรือ snapshot ยังมาไม่ถึงต้องแยกจากสองกรณีนี้

ปลายช่วง clean คือ gold date ล่าสุดที่ required daily sources ครบ `2026-09-24`; ย้อน 10 ปีได้ `2016-09-24`–`2026-09-24` (gold session แรก `2016-09-26`). Raw ทั้ง 9 series มี history ถึง cutoff นี้ รวม COT ที่เริ่ม `2015-01-06` แต่ COT เป็น weekly table แยก ไม่อ้างว่ามีค่ารายวันครบทุก gold session

## หกมิติและกฎตรวจคุณภาพ

| มิติ | กฎ/หลักฐานใน EDA และ pipeline | ผล raw snapshot | ผล clean |
| :--- | :--- | :--- | :--- |
| Completeness | Q1: 9/9 catalog files มีแถว; นับ source-null ทุกฟิลด์และ native cadence | DFII10 254, CPI 1 source-null; 10 ปีเหลือ 110+1 | macro long คง 111 null เฉพาะ `value` พร้อม status/audit; อีก 3 CSV null 0; wide เก็บ gold sessions 2,581/2,581 ด้วย bounded as-of |
| Accuracy | Q6: COT net/open-interest accounting เป็น proxy; ราคาจริงต้องเทียบแหล่งอิสระ | mismatch 0; ยังไม่พิสูจน์ external price accuracy | COT mismatch 0; gold outlier review 121 retained dates ไม่แก้ราคาเอง |
| Consistency | Q3/Q7: symbol/provider ตรง catalog, OHLC ordering ถูก | identity issue 0, OHLC issue 0 | market OHLC issue 0; provenance obs date ไม่หลัง trade date |
| Validity | Q4/Q5: numeric tokens parse ได้หรือเป็น source-null ที่รู้จัก; market close >0 | parse failure 0, invalid close 0 | wide close ไม่เป็นบวก 0; long price_status ทุกแถว `observed` |
| Uniqueness | Q2: one valid date per raw series; keys ใน cleaned ไม่ซ้ำ | invalid/duplicate dates 0 | duplicate keys 0 ทั้ง 4 ตาราง |
| Timeliness | Q8: observation label ไม่หลัง local ingest date; ดู latest observation เทียบ ingest โดย native frequency | future-label issue 0; CPI ล่าสุด `2026-08-01` | **ยังไม่ยืนยัน** historical publication/available time ของ FRED/COT หรือ bar close; wide เป็น EDA ไม่ใช่ PIT |

Q1–Q8 เป็นกฎที่รันใน notebook §8.1; การผ่าน format/internal consistency ไม่ได้พิสูจน์ความถูกต้องเชิงเศรษฐศาสตร์หรือสิทธิ์ใช้ข้อมูลจาก provider. เงื่อนไข license/redistribution ต้องตรวจจาก provider ก่อนเผยแพร่ raw CSV

## การคลีน missing และการสูญเสีย coverage

- DFII10: source-null เป็น single-row gaps อายุจากค่าจริงก่อนหน้า 1 หรือ 3 วันใน snapshot; macro long **คงแถว `value=NaN`, `value_status=source_missing`** และบันทึกใน `macro_source_missing.csv`. Wide ใช้ last-known observed yield เฉพาะ source-null แถวเดี่ยว อายุ ≤3 วันตามหลักฐาน EDA และไม่ใช่ snapshot edge พร้อม source date/age/flag; ไม่ใช้ median/interpolation จากอนาคต
- CPIAUCSL: ไม่มี official observation เดือน `2025-10-01`; macro long คงแถวเดือนนี้ด้วย `value=NaN` และ audit ยังคงระบุ source-null. Wide ใช้ Sep 2025 `324.245` เป็น last-known **observation-date-aligned** level ไม่อ้างว่าเป็น CPI ของ Oct; lag ≤2 เดือน ไม่ใช้ Nov ย้อนเติม. เวลาเผยแพร่ Sep จริงไม่ตรงกับ observation date จึงยังไม่ PIT-safe [BLS](https://www.bls.gov/cpi/additional-resources/2025-federal-government-shutdown-impact-cpi-faq.htm)
- DFF: snapshot นี้ source-null 0; ถ้าใหม่มี source-null แถวเดี่ยว wide อนุญาต prior อายุ ≤3 วันพร้อม flag ไม่ extrapolate ถึง snapshot edge. Weekly COT คง native report rows ในตารางแยกจนมี verified release time
- Market-closed/no-row days: ไม่สร้างแถวราคาปิดปลอมใน long table. Wide ใช้ close ของ session ก่อนหน้าอายุ ≤3 วันเฉพาะไม่มีแถวตรงวันและมี session ภายหลัง; เก็บ source date/age/flag และ `market_asof_uses.csv`. ชื่อวันหรือช่องว่างใน raw เพียงอย่างเดียวยังไม่รับรองว่าเป็นวันหยุดทางการ; ไม่สร้าง return 0

Raw gold sessions ในสิบปีมี 2,581 วัน; wide retain 2,581 (100%) และ exclude 0 วันในช่วงนี้. Market as-of ใช้ 202 feature-cells บน 70 gold dates (S&P 68, VIX 66, DXY 68); macro source-null 111 rows (DFII10 110, CPI 1) คงอยู่ทั้งใน macro long และ audit, **ไม่มี** source-level imputation; wide ใช้ real-yield prior 85 dates และ flag ข้าม CPI null 23 dates. ผลลัพธ์ 4 CSV: market 12,703/0 null, macro 6,381/111 null เฉพาะ `value`, COT 522/0, wide 2,581/0; key ซ้ำ 0. การไม่มี null ใน wide เป็นผลจาก policy ไม่ใช่หลักฐานว่าทุกแหล่งวัดใหม่ทุกวัน

## EDA และข้อจำกัดก่อนใช้โมเดล/warehouse

Notebook §2–5 สำรวจ shape/info, ตัวอย่าง, dtype inference, min/Q1/median/mean/Q3/max/std, missing/date keys/coverage; §6–8 ดู distribution, return outliers, temporal volatility, FRED cadence/COT balance และ Q1–Q8; §9–10 ดูความสัมพันธ์ exact-date daily กับ native monthly/weekly แยกกัน; §11 ตรวจทุกคอลัมน์/duplicate/missing/summary/outliers/correlation ในหน้าต่าง 10 ปี; §12 ทดลอง downcast สำเนาใน RAM โดยคง `float64` ใน authoritative cleaning calculations. กราฟอยู่ใน notebook ที่รันครบ 25 code cells บน raw hashes ของ manifest ล่าสุด

Warehouse loader ตรวจ CSV column/type/key/null contract และสลับ 4 active tables แบบ transaction; macro `value` เป็น nullable เฉพาะแถว `source_missing` ส่วนอีก 3 ตารางยังไม่อนุญาต null ดู [database schema](database_schema.md). `gold_model_ready` เก่าอยู่นอก 4-table contract และไม่ถูกแตะ สำหรับ model/backtest ต้องเพิ่ม target/horizon, time-based split และ historical release/vintage/bar-availability ก่อน; `quant_daily_features` ปัจจุบันเป็น observation-date-aligned EDA table ไม่ใช่ point-in-time-safe dataset
