# Data Ingestion Catalog & Schema Guide

> [!NOTE]
> **โครงสร้างจัดเก็บ 2 ระดับ:**
> - **Layer 1 (Raw):** `src/quant/data/raw/` เก็บไฟล์ดิบจาก API ทั้ง 32 ซีรีส์ (269,488 แถว)
> - **Layer 2 (Cleaned):** `src/quant/data/cleaned/` เก็บไฟล์สำเร็จรูปที่ผ่านการคลีนและพร้อมนำเข้า Database ให้ DS (4 ไฟล์)

---

## 1. รายการข้อมูลทั้งหมด (Data Ingestion List)

| # | Data Series | แหล่งข้อมูล | Ticker / ID | ความถี่ | ประวัติและจำนวนแถว | ไฟล์ CSV |
| :-: | :--- | :---: | :---: | :---: | :--- | :--- |
| 1 | **Gold Price (Futures)** | `yfinance` | `GC=F` | Daily | 2000–2026 (6,538 แถว) | `GC_F_raw.csv` |
| 2 | **Gold Futures** | `yfinance` | `GC=F` | Daily | 2000–2026 (ใช้ร่วมกับ #1) | `GC_F_raw.csv` |
| 3 | **S&P 500 Index** | `yfinance` | `^GSPC` | Daily | 1927–2026 (24,796 แถว) | `GSPC_raw.csv` |
| 4 | **S&P 500 Futures** | `yfinance` | `ES=F` | Daily | 2000–2026 (6,565 แถว) | `ES_F_raw.csv` |
| 5 | **Silver Price** | `yfinance` | `SI=F` | Daily | 2000–2026 (6,539 แถว) | `SI_F_raw.csv` |
| 6 | **Copper Price** | `yfinance` | `HG=F` | Daily | 2000–2026 (6,542 แถว) | `HG_F_raw.csv` |
| 7 | **WTI Crude Oil** | `yfinance` | `CL=F` | Daily | 2000–2026 (6,546 แถว) | `CL_F_raw.csv` |
| 8 | **Brent Crude Oil** | `yfinance` | `BZ=F` | Daily | 2007–2026 (4,764 แถว) | `BZ_F_raw.csv` |
| 9 | **Natural Gas Price** | `yfinance` | `NG=F` | Daily | 2000–2026 (6,543 แถว) | `NG_F_raw.csv` |
| 10 | **VIX** | `yfinance` | `^VIX` | Daily | 1990–2026 (9,248 แถว) | `VIX_raw.csv` |
| 11 | **U.S. Dollar Broad Index** | `yfinance` | `DX-Y.NYB` | Daily | 1971–2026 (14,146 แถว) | `DX-Y_NYB_raw.csv` |
| 12 | **Federal Funds Effective Rate** | `FRED` | `DFF` | Daily | 1954–2026 (26,377 แถว) | `DFF_raw.csv` |
| 13 | **Federal Funds Target Rate** | `FRED` | `DFEDTARU` / `L` | Daily | 2008–2026 (6,486 แถว/ไฟล์) | `DFEDTARU/L_raw.csv` |
| 14 | **2-Year Treasury Yield** | `FRED` | `DGS2` | Daily | 1976–2026 (13,123 แถว) | `DGS2_raw.csv` |
| 15 | **10-Year Treasury Yield** | `FRED` | `DGS10` | Daily | 1962–2026 (16,883 แถว) | `DGS10_raw.csv` |
| 16 | **10-Year Real Yield** | `FRED` | `DFII10` | Daily | 2003–2026 (6,186 แถว) | `DFII10_raw.csv` |
| 17 | **Treasury Yield Curve** | `FRED` | `DGS1MO`–`DGS30` | Daily | 1962–2026 (86,651 แถว รวม 7 จุดอายุ) | 7 ไฟล์ย่อย (`DGS*`) |
| 18 | **CPI (Consumer Price Index)** | `FRED` | `CPIAUCSL` | Monthly | 1947–2026 (956 แถว) | `CPIAUCSL_raw.csv` |
| 19 | **PCE Price Index** | `FRED` | `PCEPI` | Monthly | 1959–2026 (811 แถว) | `PCEPI_raw.csv` |
| 20 | **Unemployment Rate** | `FRED` | `UNRATE` | Monthly | 1948–2026 (944 แถว) | `UNRATE_raw.csv` |
| 21 | **M2 Money Supply** | `FRED` | `M2SL` | Monthly | 1959–2026 (811 แถว) | `M2SL_raw.csv` |
| 22 | **Financial Stress Index** | `FRED` | `STLFSI4` | Weekly | 1993–2026 (1,707 แถว) | `STLFSI4_raw.csv` |
| 23 | **Corporate Bond Spread** | `FRED` | `BAMLC0A0CM` | Daily | 2023–2026 (795 แถว) | `BAMLC0A0CM_raw.csv` |
| 24 | **High-Yield Spread** | `FRED` | `BAMLH0A0HYM2` | Daily | 2023–2026 (795 แถว) | `BAMLH0A0HYM2_raw.csv` |
| 25 | **Investment-Grade Spread** | `FRED` | `BAMLC0A4CBBB` | Daily | 2023–2026 (795 แถว) | `BAMLC0A4CBBB_raw.csv` |
| 26 | **Gold Open Interest** | `CFTC` | `GOLD_COT` | Weekly | 2018–2026 (455 แถว) | `GOLD_COT_raw.csv` |
| 27 | **Gold COT Positioning** | `CFTC` | `GOLD_COT` | Weekly | 2018–2026 (455 แถว) | `GOLD_COT_raw.csv` |

---

## 2. ข้อมูลโครงสร้าง Data Schema

### 1) Market OHLCV Schema
> ใช้กับรายการ #1–11: หุ้น, ฟิวเจอร์ส, สินค้าโภคภัณฑ์, VIX, DXY (`yfinance`)

| Column | Type | Description | Example |
| :--- | :---: | :--- | :--- |
| `date` | `string` | วันที่ปฏิทิน (`YYYY-MM-DD`) — Primary Key สำหรับ Merge | `2026-09-18` |
| `open`, `high`, `low`, `close` | `float64` | ราคาเปิด สูงสุด ต่ำสุด ปิด (หน่วยตามสินทรัพย์ เช่น USD, Points) | `2610.70` |
| `adj_close` | `float64` | ราคาปิดปรับสิทธิ์เงินปันผลและการแตกพาร์ | `2610.70` |
| `volume` | `int64` | ปริมาณการซื้อขาย (จำนวนสัญญาฟิวเจอร์ส หรือจำนวนหุ้น) | `184,520` |
| `timestamp` / `timestamp_utc` | `string` | วันที่เวลาเดิมจากตลาด และเวลามาตรฐานสากล UTC | `2026-09-18 04:00:00+00:00` |
| `dividends`, `stock_splits` | `float64` | อัตราเงินปันผลและการแตกพาร์ | `0.0` |
| `symbol` / `source` / `ingested_at` | `string` | รหัสสินทรัพย์, แหล่งข้อมูล (`"yfinance"`), และเวลาบันทึก | `GC=F`, `yfinance` |

<br>

### 2) Macro Economic Time-Series Schema
> ใช้กับรายการ #12–25: ดอกเบี้ยนโยบาย, Yield Curve, เงินเฟ้อ, การจ้างงาน, ส่วนต่างผลตอบแทนหุ้นกู้ (`FRED`)

| Column | Type | Description | Example |
| :--- | :---: | :--- | :--- |
| `date` | `string` | วันที่ประกาศหรือสังเกตการณ์ (`YYYY-MM-DD`) — Primary Key | `2026-09-17` |
| `value` | `float64` | ค่าดัชนีหรืออัตราผลตอบแทน (%) *(เป็น Null เฉพาะวันหยุดตลาด)* | `3.88` |
| `symbol` | `string` | รหัส Series ID ของ FRED | `DFF` |
| `source` / `ingested_at` | `string` | แหล่งข้อมูล (`"fred"`) และเวลาบันทึกข้อมูล (UTC) | `fred` |

<br>

### 3) Futures COT Positioning Schema
> ใช้กับรายการ #26–27: รายงานสถานะสัญญาตลาดทองคำ (`CFTC`)

| Column | Type | Description | Example |
| :--- | :---: | :--- | :--- |
| `date` | `string` | วันที่รายงานสถานะ (ทุกวันอังคารของสัปดาห์) | `2026-09-15` |
| `open_interest` | `int64` | **Gold Open Interest:** จำนวนสัญญาคงค้างทั้งหมดในตลาด | `409,899` |
| `net_speculative_position` | `int64` | **สถานะเก็งกำไรสุทธิ** คำนวณจาก `noncomm_long - noncomm_short` | `230,338` |
| `noncomm_long` / `short` | `int64` | สัญญา Long / Short ของกลุ่มเก็งกำไรรายใหญ่ (Speculators / Funds) | `258,059` / `27,721` |
| `comm_long` / `short` | `int64` | สัญญา Long / Short ของกลุ่มผู้ผลิต/ผู้ค้าจริง (Hedgers / Producers) | `68,541` / `321,450` |
| `noncomm_spread` | `int64` | สัญญาเก็งกำไรแบบกระจายความเสี่ยง (Spreading) | `36,540` |
| `reportable_long` / `short` | `int64` | รวมสัญญาที่ต้องรายงานต่อสำนักงาน CFTC | `363,140` / `385,711` |
| `nonreportable_long` / `short` | `int64` | สัญญาของนักลงทุนรายย่อย (Retail Traders) | `46,759` / `24,188` |
| `market_name` | `string` | ชื่อตลาดซื้อขาย (`GOLD - COMMODITY EXCHANGE INC.`) | `GOLD - COMEX` |
| `symbol` / `source` / `ingested_at` | `string` | รหัสสัญลักษณ์ (`"GOLD_COT"`), แหล่งข้อมูล, และเวลาบันทึก | `cftc` |
