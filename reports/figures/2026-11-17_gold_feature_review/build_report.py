"""Build a self-contained Thai HTML explanation of Gold feature candidates."""

from __future__ import annotations

import html
import json
from pathlib import Path

import pandas as pd

from quant.features.gold import (
    GOLD_COT_FEATURES,
    GOLD_CROSS_ASSET_FEATURES,
    GOLD_INTERACTION_FEATURES,
    GOLD_MACRO_FEATURES,
    GOLD_PRICE_FEATURES,
    GOLD_RISK_FEATURES,
)


HERE = Path(__file__).resolve().parent
SUMMARY = json.loads((HERE / "summary.json").read_text(encoding="utf-8"))
COVERAGE = pd.read_csv(HERE / "feature_coverage.csv")
ASSOCIATIONS = pd.read_csv(HERE / "same_session_associations.csv")
REDUNDANCY = pd.read_csv(HERE / "feature_redundancy_abs_r_ge085.csv")


# Short, plain-language descriptions for every returned model-input column.
INFO = {
    "gold_log_return_1": ("ผลตอบแทนทอง 1 แท่ง", "log(ปิดวันนี้ ÷ ปิดแท่งก่อน)", "วัดการเปลี่ยนแปลงล่าสุด เป็นฐานเปรียบเทียบของสัญญาณอื่น"),
    "gold_momentum_5": ("แรงเคลื่อน 5 แท่ง", "log(ปิดวันนี้ ÷ ปิด 5 แท่งก่อน)", "ดูทิศทางระยะสั้นในจำนวนแท่งซื้อขาย ไม่ใช่ 5 วันปฏิทิน"),
    "gold_momentum_20": ("แรงเคลื่อน 20 แท่ง", "log(ปิดวันนี้ ÷ ปิด 20 แท่งก่อน)", "แทนแนวโน้มประมาณหนึ่งเดือนของแท่งซื้อขาย"),
    "gold_momentum_60": ("แรงเคลื่อน 60 แท่ง", "log(ปิดวันนี้ ÷ ปิด 60 แท่งก่อน)", "แทนแนวโน้มระยะกลาง"),
    "gold_momentum_accel_5v20": ("แรงระยะสั้นเทียบแนวโน้มยาว", "แรง 5 แท่ง − 1/4 ของแรง 20 แท่ง", "ดูว่าแรงช่วงล่าสุดกำลังเร่งหรืออ่อนกว่าภาพรวม"),
    "gold_ema20_distance": ("ราคาห่างเส้นเฉลี่ย 20 แท่ง", "ปิด ÷ EMA20 − 1", "ระบุว่าราคาอยู่เหนือหรือต่ำกว่าแนวเฉลี่ยระยะสั้น"),
    "gold_directional_balance_20": ("ความสม่ำเสมอของทิศทาง 20 แท่ง", "ผลตอบแทนสะสม ÷ ผลตอบแทนสัมบูรณ์สะสม", "ใกล้ +1 คือขึ้นค่อนข้างต่อเนื่อง; ใกล้ −1 คือลงต่อเนื่อง"),
    "gold_path_efficiency_20": ("ความตรงของเส้นทางราคา 20 แท่ง", "ค่าสัมบูรณ์ของการเปลี่ยนสุทธิ ÷ การแกว่งรวม", "ใกล้ 1 คือเคลื่อนไปทางเดียว; ใกล้ 0 คือแกว่งไปมา"),
    "gold_rsi_14": ("แรงซื้อเทียบแรงขาย 14 แท่ง", "ตัวชี้วัด RSI จากผลตอบแทน 14 แท่ง", "สรุปแรงขึ้น/ลงระยะสั้น; ไม่ใช่สัญญาณซื้อขายโดยตัวมันเอง"),
    "gold_drawdown_60": ("ระยะห่างจากจุดสูงสุด 60 แท่ง", "ปิด ÷ จุดสูงสุดย้อนหลัง 60 แท่ง − 1", "วัดการย่อตัวจากยอดช่วงล่าสุด"),
    "gold_sessions_since_rolling_peak_60": ("จำนวนแท่งนับจากยอดในกรอบ 60", "ตำแหน่งแท่งหลังจุดสูงสุดล่าสุด", "ดูว่าราคาห่างจากยอดในเชิงเวลาแค่ไหน"),
    "gold_failed_high_breakout_20": ("แทงทะลุยอดเดิมแต่ปิดไม่ผ่าน", "high วันนี้เกินยอดก่อนหน้า แต่ close ไม่ยืนเหนือ", "จับการทะลุแนวต้านที่ถูกขายกลับ; ใช้เมื่อ OHLC ผ่านตรวจ"),
    "gold_ohlc_gap_return": ("ช่องว่างราคาเปิด", "log(เปิดวันนี้ ÷ ปิดแท่งก่อน)", "แยกการกระโดดระหว่างแท่งออกจากการแกว่งในแท่ง"),
    "gold_ohlc_log_range": ("ช่วงสูงสุดถึงต่ำสุดในแท่ง", "log(high ÷ low)", "วัดขนาดการแกว่งของแท่งวันนั้น"),
    "gold_ohlc_close_location": ("ตำแหน่งราคาปิดในช่วงแท่ง", "(2×close − high − low) ÷ (high − low)", "ใกล้ +1 คือปิดใกล้ยอด; ใกล้ −1 คือปิดใกล้ก้นแท่ง"),
    "gold_ohlc_upper_wick_fraction": ("สัดส่วนไส้บน", "ระยะ high ถึง open/close ÷ ช่วงแท่ง", "บอกว่าราคาถูกดันขึ้นแล้วถอยกลับมากเพียงใด"),
    "gold_ohlc_lower_wick_fraction": ("สัดส่วนไส้ล่าง", "ระยะ low ถึง open/close ÷ ช่วงแท่ง", "บอกว่าราคาถูกกดลงแล้วเด้งกลับมากเพียงใด"),
    "gold_realized_volatility_5": ("ความผันผวนจากผลตอบแทน 5 แท่ง", "ส่วนเบี่ยงเบนมาตรฐาน × √252", "วัดความแรงการแกว่งระยะสั้น"),
    "gold_realized_volatility_20": ("ความผันผวนจากผลตอบแทน 20 แท่ง", "ส่วนเบี่ยงเบนมาตรฐาน × √252", "ใช้เป็นภาพความเสี่ยงระยะประมาณหนึ่งเดือน"),
    "gold_realized_volatility_60": ("ความผันผวนจากผลตอบแทน 60 แท่ง", "ส่วนเบี่ยงเบนมาตรฐาน × √252", "ใช้เทียบว่าความผันผวนปัจจุบันสูงกว่าฐานกลางหรือไม่"),
    "gold_volatility_ratio_5_60": ("ความผันผวนสั้นเทียบฐานกลาง", "ความผันผวน 5 ÷ ความผันผวน 60", "มากกว่า 1 หมายถึงช่วงสั้นแกว่งแรงกว่าฐาน 60 แท่ง"),
    "gold_downside_variance_share_20": ("สัดส่วนความแปรปรวนจากวันลง", "กำลังสองของผลตอบแทนขาลง ÷ กำลังสองทั้งหมด", "แยกความเสี่ยงฝั่งลงออกจากการแกว่งทั่วไป"),
    "gold_atr14_pct": ("ช่วงแกว่งเฉลี่ย 14 แท่งเทียบราคา", "ATR14 ÷ ราคาปิด", "ใช้ high/low ร่วมกับราคาปิดเพื่อจับช่วงแกว่งในแท่ง"),
    "gold_downside_shock_z": ("แรงกระแทกขาลงเทียบความผันผวนเดิม", "ผลตอบแทนวันนี้ ÷ ส่วนเบี่ยงเบน 60 แท่งก่อน; จำกัดไม่เกิน 0", "บอกวันลงแรงผิดปกติเมื่อเทียบกับช่วงก่อนหน้า"),
    "gold_return_past_q05": ("เส้นแบ่งหางล่างจากอดีต", "เปอร์เซ็นไทล์ 5% ของ 252 แท่งก่อนหน้า", "เป็นเกณฑ์อ้างอิงว่าผลตอบแทนวันนี้แย่ผิดปกติหรือไม่"),
    "gold_return_past_q95": ("เส้นแบ่งหางบนจากอดีต", "เปอร์เซ็นไทล์ 95% ของ 252 แท่งก่อนหน้า", "เป็นเกณฑ์อ้างอิงว่าผลตอบแทนวันนี้ดีผิดปกติหรือไม่"),
    "gold_is_downside_tail_252": ("วันนี้อยู่ในหางขาลงหรือไม่", "1 เมื่อผลตอบแทน ≤ เกณฑ์ 5% จากอดีต", "ทำเครื่องหมายวันที่ลงแรงเมื่อเทียบประวัติของตัวเอง"),
    "gold_is_upside_tail_252": ("วันนี้อยู่ในหางขาขึ้นหรือไม่", "1 เมื่อผลตอบแทน ≥ เกณฑ์ 95% จากอดีต", "ทำเครื่องหมายวันที่ขึ้นแรงเมื่อเทียบประวัติของตัวเอง"),
    "gold_silver_return_1_lagged": ("ผลตอบแทนเงินแท่งล่าสุดที่หน่วงแล้ว", "ผลตอบแทน XAGUSD 1 แท่ง; ใช้ข้อมูลที่ล่าช้าหนึ่งวัน", "ดูว่าโลหะเงินเพิ่งเคลื่อนไปทางใดก่อนทอง"),
    "gold_silver_momentum_5_lagged": ("แรงเคลื่อนเงิน 5 แท่งที่หน่วงแล้ว", "ผลตอบแทนสะสม XAGUSD 5 แท่ง", "เทียบทิศทางโลหะเงินระยะสั้นกับทอง"),
    "gold_silver_momentum_20_lagged": ("แรงเคลื่อนเงิน 20 แท่งที่หน่วงแล้ว", "ผลตอบแทนสะสม XAGUSD 20 แท่ง", "ดูแนวโน้มเงินระยะประมาณหนึ่งเดือน"),
    "gold_silver_relative_momentum_20_lagged": ("ทองเดินต่างจากเงินแค่ไหน", "แรงเคลื่อนทอง 20 แท่ง − แรงเคลื่อนเงิน 20 แท่ง", "จับช่วงที่ทองนำหรืออ่อนกว่าเงิน"),
    "gold_silver_ratio_z252_lagged": ("อัตราส่วนทองต่อเงินเทียบกรอบหนึ่งปี", "ค่าเบี่ยงเบนมาตรฐานของ log(ทอง/เงิน) เทียบอดีต", "แสดงว่าทองแพงหรือถูกเมื่อเทียบกับเงินตามประวัติ"),
    "gold_silver_return_correlation_60_lagged": ("ทองกับเงินเคลื่อนไปด้วยกันแค่ไหน", "ค่าสหสัมพันธ์ผลตอบแทนคู่ย้อนหลัง 60 คู่", "วัดว่าความสัมพันธ์สองโลหะเปลี่ยนตามช่วงหรือไม่"),
    "gold_silver_return_beta_120_lagged": ("ทองตอบสนองต่อผลตอบแทนเงินเท่าไร", "ความแปรปรวนร่วม ÷ ความแปรปรวนเงินย้อนหลัง 120 คู่", "ดูความไวสัมพัทธ์ ไม่ได้ยืนยันว่าเงินเป็นเหตุให้ทองขยับ"),
    "gold_dxy_return_1_lagged": ("ผลตอบแทนดอลลาร์แท่งล่าสุดที่หน่วงแล้ว", "ผลตอบแทน log ของ DX-Y.NYB 1 แท่ง", "ใช้ดูทิศดอลลาร์ก่อนวันอ้างอิงทอง"),
    "gold_dxy_momentum_5_lagged": ("แรงเคลื่อนดอลลาร์ 5 แท่ง", "ผลตอบแทน log สะสม 5 แท่ง", "บอกแรงดอลลาร์ระยะสั้น"),
    "gold_dxy_momentum_20_lagged": ("แรงเคลื่อนดอลลาร์ 20 แท่ง", "ผลตอบแทน log สะสม 20 แท่ง", "บอกแนวโน้มดอลลาร์ระยะกลาง"),
    "gold_sp500_return_1_lagged": ("ผลตอบแทน S&P 500 แท่งล่าสุดที่หน่วงแล้ว", "ผลตอบแทน log ของ ^GSPC 1 แท่ง", "บันทึกทิศหุ้นสหรัฐก่อนวันอ้างอิงทอง"),
    "gold_sp500_momentum_5_lagged": ("แรงเคลื่อน S&P 500 5 แท่ง", "ผลตอบแทน log สะสม 5 แท่ง", "จับความเสี่ยงจากทิศตลาดหุ้นระยะสั้น"),
    "gold_sp500_momentum_20_lagged": ("แรงเคลื่อน S&P 500 20 แท่ง", "ผลตอบแทน log สะสม 20 แท่ง", "จับภาพตลาดหุ้นระยะกลาง"),
    "gold_vix_change_1_lagged": ("VIX เปลี่ยนไปกี่จุด", "ระดับ VIX วันนี้ลบระดับก่อนหน้า", "ชี้ว่าความกังวลในตลาดเพิ่มหรือลด"),
    "gold_vix_change_5_lagged": ("VIX เปลี่ยนไปใน 5 แท่ง", "ระดับ VIX วันนี้ลบระดับ 5 แท่งก่อน", "ดูการเปลี่ยนความกังวลระยะสั้น"),
    "gold_vix_z252_lagged": ("VIX สูงหรือต่ำกว่าฐานตัวเอง", "ค่าเบี่ยงเบนมาตรฐานเทียบ 252 แท่งก่อน", "เทียบความกลัวตลาดกับระดับปกติของ VIX"),
    "gold_gold_minus_sp500_momentum20_lagged": ("ทองนำหรือแพ้หุ้นใน 20 แท่ง", "แรงเคลื่อนทอง − แรงเคลื่อน S&P 500", "จับการเปลี่ยนบทบาททองเทียบกับสินทรัพย์เสี่ยง"),
    "gold_real_yield_10y_pct": ("ผลตอบแทนพันธบัตรจริง 10 ปี", "ระดับ DFII10 หน่วยเปอร์เซ็นต์", "สะท้อนผลตอบแทนหลังหักเงินเฟ้อตามตัวชี้วัดตลาด"),
    "gold_real_yield_change_1obs_bps": ("ผลตอบแทนจริงเปลี่ยน 1 ค่าที่สังเกต", "ส่วนต่าง DFII10 × 100 จุด basis", "จับการเปลี่ยนแปลงล่าสุด; หน่วยฐานะการเงินอ่านง่าย"),
    "gold_real_yield_change_5obs_bps": ("ผลตอบแทนจริงเปลี่ยน 5 ค่าที่สังเกต", "ส่วนต่าง DFII10 ย้อน 5 ค่า × 100", "วัดแรงเปลี่ยนดอกเบี้ยจริงระยะสั้น"),
    "gold_real_yield_change_20obs_bps": ("ผลตอบแทนจริงเปลี่ยน 20 ค่าที่สังเกต", "ส่วนต่าง DFII10 ย้อน 20 ค่า × 100", "วัดแรงเปลี่ยนดอกเบี้ยจริงระยะกลาง"),
    "gold_fed_funds_rate_pct": ("ดอกเบี้ยนโยบายสหรัฐที่สังเกต", "ระดับ DFF หน่วยเปอร์เซ็นต์", "บอกระดับดอกเบี้ยข้ามคืนโดยประมาณ ไม่ใช่ข่าวเซอร์ไพรส์"),
    "gold_fed_funds_change_1obs_bps": ("ดอกเบี้ยนโยบายเปลี่ยน 1 ค่า", "ส่วนต่าง DFF × 100 จุด basis", "จับการเปลี่ยนแปลงล่าสุดของอัตราดอกเบี้ย"),
    "gold_fed_funds_change_20obs_bps": ("ดอกเบี้ยนโยบายเปลี่ยน 20 ค่า", "ส่วนต่าง DFF ย้อน 20 ค่า × 100", "ดูทิศทางนโยบายในช่วงยาวขึ้น"),
    "gold_cpi_level": ("ระดับดัชนีราคาผู้บริโภค", "CPIAUCSL ตามหน่วยดัชนี", "เก็บระดับราคาอ้างอิงรายเดือน ไม่ได้แปลงเป็นรายวัน"),
    "gold_cpi_mom_pct": ("เงินเฟ้อเทียบเดือนก่อน", "เปอร์เซ็นต์เปลี่ยน CPI รายเดือน", "ดูจังหวะเงินเฟ้อเริ่มเร่งหรือชะลอ"),
    "gold_cpi_yoy_pct": ("เงินเฟ้อเทียบปีก่อน", "เปอร์เซ็นต์เปลี่ยน CPI 12 เดือน", "เป็นภาพเงินเฟ้อระยะยาวกว่าเดือนต่อเดือน"),
    "gold_cpi_yoy_change_3m_pp": ("เงินเฟ้อรายปีเปลี่ยนจาก 3 เดือนก่อน", "ส่วนต่าง CPI YoY หน่วยจุดเปอร์เซ็นต์", "บอกว่าแนวเงินเฟ้อเร่งขึ้นหรือผ่อนลง"),
    "gold_approx_real_policy_rate_pp": ("ดอกเบี้ยนโยบายลบเงินเฟ้อ", "DFF − CPI YoY หน่วยจุดเปอร์เซ็นต์", "ตัวแทนคร่าว ๆ ของดอกเบี้ยหลังเงินเฟ้อ ไม่ใช่อัตราจริงที่ตลาดคาด"),
    "gold_cot_net_spec_share_of_oi": ("สถานะสุทธิผู้เก็งกำไรเทียบสัญญาคงค้าง", "net_speculative_position ÷ open_interest", "เทียบขนาดการถือสถานะกับตลาดรวม"),
    "gold_cot_noncomm_gross_share_of_oi": ("สถานะ long+short ของผู้เก็งกำไรเทียบตลาด", "(noncommercial long + short) ÷ open interest", "วัดขนาดกิจกรรมรวมโดยไม่ดูทิศสุทธิ"),
    "gold_cot_net_spec_share_change_1w": ("สถานะสุทธิ COT เปลี่ยนจากรายงานก่อน", "ส่วนต่างสัดส่วนต่อ open interest 1 รายงาน", "ดูการเพิ่ม/ลดสถานะล่าสุด"),
    "gold_cot_net_spec_share_change_4w": ("สถานะสุทธิ COT เปลี่ยนใน 4 รายงาน", "ส่วนต่างสัดส่วนต่อ open interest 4 รายงาน", "ดูการสะสมสถานะประมาณหนึ่งเดือน"),
    "gold_cot_noncomm_long_share_change_4w": ("ฝั่ง long ของผู้เก็งกำไรเปลี่ยน 4 รายงาน", "ส่วนต่าง long ÷ open interest", "แยกว่าการเปลี่ยนสุทธิมาจากการซื้อเพิ่มหรือไม่"),
    "gold_cot_noncomm_short_share_change_4w": ("ฝั่ง short ของผู้เก็งกำไรเปลี่ยน 4 รายงาน", "ส่วนต่าง short ÷ open interest", "แยกการเพิ่ม/ลดสถานะขาย"),
    "gold_cot_open_interest_change_4w_pct": ("สัญญาคงค้างเปลี่ยน 4 รายงาน", "เปอร์เซ็นต์เปลี่ยน open interest", "ดูว่าตลาดมีสถานะรวมเพิ่มหรือลด"),
    "gold_cot_net_spec_share_percentile_156": ("สถานะเก็งกำไรสูง/ต่ำแค่ไหนใน 3 ปี", "อันดับเทียบ 156 รายงานก่อนหน้า", "จับภาวะคนถือฝั่งเดียวกันหนาแน่น"),
    "gold_cot_extreme_long_crowding": ("สถานะซื้อแออัดสุดขั้ว", "1 เมื่ออันดับ ≥ 90% และสถานะสุทธิเป็นบวก", "ใช้ตรวจความเสี่ยงเมื่อผู้เก็งกำไรเอนฝั่งซื้อมาก"),
    "gold_cot_extreme_short_crowding": ("สถานะขายแออัดสุดขั้ว", "1 เมื่ออันดับ ≤ 10% และสถานะสุทธิเป็นลบ", "ใช้ตรวจความเสี่ยงเมื่อผู้เก็งกำไรเอนฝั่งขายมาก"),
    "gold_cot_gold_momentum_4w_at_report": ("แรงเคลื่อนทองช่วง 4 สัปดาห์ ณ วันรายงาน COT", "แรงเคลื่อนทอง 20 แท่งก่อนวันรายงาน", "ทำให้ดูสถานะ COT เทียบกับทิศทางทองช่วงเดียวกัน"),
    "gold_cot_position_price_divergence_4w": ("สถานะ COT สวนทางกับทอง", "1 เมื่อการเปลี่ยนสถานะ 4 รายงานสวนแรงเคลื่อนทอง", "จับช่วงที่ผู้เก็งกำไรซื้อ/ขายเพิ่มสวนแนวโน้มราคา"),
    "gold_usd_real_yield_joint_headwind": ("ดอลลาร์และผลตอบแทนจริงขึ้นพร้อมกัน", "1 เมื่อ DXY 20 แท่งและ real yield 20 ค่าเพิ่ม", "จับเงื่อนไขร่วมที่อาจกดดันทอง; เป็นสมมติฐาน ไม่ใช่เหตุผลยืนยัน"),
    "gold_usd_real_yield_joint_tailwind": ("ดอลลาร์และผลตอบแทนจริงลงพร้อมกัน", "1 เมื่อ DXY 20 แท่งและ real yield 20 ค่าลด", "จับเงื่อนไขร่วมที่อาจหนุนทอง"),
    "gold_resilience_during_joint_headwind": ("ทองยังขึ้นแม้เจอแรงกดดันร่วม", "1 เมื่อ headwind เกิดและแรงทอง 20 แท่งเป็นบวก", "แยกช่วงที่ทองไม่ตอบสนองตามแรงกดดันปกติ"),
    "gold_sp500_down_vix_up_risk_state": ("หุ้นลงพร้อม VIX ขึ้น", "1 เมื่อ S&P 5 แท่งติดลบและ VIX เพิ่ม", "จับภาวะตลาดหลีกเลี่ยงความเสี่ยง"),
    "gold_cot_crowded_long_yield_rise": ("ฝั่งซื้อทองแออัดและดอกเบี้ยจริงขึ้น", "1 เมื่อ COT percentile ≥ 90% และ real yield เพิ่ม", "จับสถานะซื้อที่อาจเปราะบางต่อแรงดอกเบี้ย"),
    "gold_cot_crowded_short_yield_fall": ("ฝั่งขายทองแออัดและดอกเบี้ยจริงลง", "1 เมื่อ COT percentile ≤ 10% และ real yield ลด", "จับสถานะขายในภาวะที่แรงดอกเบี้ยอาจผ่อนคลาย"),
}

GROUPS = [
    ("Gold price", "ราคาและรูปทรงการเคลื่อนไหวทอง", GOLD_PRICE_FEATURES),
    ("Gold risk", "ความผันผวนและความเสี่ยงของทอง", GOLD_RISK_FEATURES),
    ("Cross market", "ความสัมพันธ์กับเงิน ดอลลาร์ S&P 500 และ VIX", GOLD_CROSS_ASSET_FEATURES),
    ("Macro", "ดอกเบี้ย ผลตอบแทนพันธบัตร และเงินเฟ้อ", GOLD_MACRO_FEATURES),
    ("Gold COT", "สถานะซื้อขายของกลุ่มผู้ลงทุนทองในรายงาน COT", GOLD_COT_FEATURES),
    ("Interactions", "เหตุการณ์ที่ปัจจัยหลายตัวเกิดร่วมกัน", GOLD_INTERACTION_FEATURES),
]


def esc(value: object) -> str:
    return html.escape(str(value))


def number(value: object, digits: int = 3) -> str:
    if pd.isna(value):
        return "—"
    return f"{float(value):.{digits}f}"


def coverage_svg() -> str:
    grouped = COVERAGE.groupby("group", sort=False).agg(
        count=("feature", "size"), coverage=("coverage_pct", "median")
    ).reset_index()
    colors = ["#1d766a", "#3984a6", "#a76b22", "#7c62a6", "#b55d57", "#596a75"]
    labels = {
        "Cross market": "ตลาดอื่น",
        "Gold COT": "COT ทอง",
        "Gold price": "รูปแบบราคาทอง",
        "Gold risk": "ความเสี่ยงทอง",
        "Interactions": "เงื่อนไขร่วม",
        "Macro": "เศรษฐกิจ",
    }
    y0, row_h, left, chart_w = 35, 48, 165, 480
    pieces = [f'<svg viewBox="0 0 850 {45 + row_h * len(grouped)}" role="img" aria-label="ความครอบคลุมข้อมูลแยกตามกลุ่ม">']
    for i, row in grouped.iterrows():
        y = y0 + i * row_h
        label = labels.get(row["group"], row["group"])
        width = chart_w * float(row["coverage"]) / 100.0
        pieces.append(f'<text x="8" y="{y + 18}" class="svg-label">{esc(label)}</text>')
        pieces.append(f'<rect x="{left}" y="{y}" width="{chart_w}" height="22" rx="7" fill="#e7edf0"/>')
        pieces.append(f'<rect x="{left}" y="{y}" width="{width:.1f}" height="22" rx="7" fill="{colors[i % len(colors)]}"/>')
        pieces.append(f'<text x="{left + chart_w + 10}" y="{y + 17}" class="svg-value">{float(row["coverage"]):.1f}% · {int(row["count"])} ฟีเจอร์</text>')
    pieces.append("</svg>")
    return "".join(pieces)


def association_svg() -> str:
    top = ASSOCIATIONS.dropna(subset=["spearman_with_same_session_gold_return"]).head(12)
    width, left, row_h, y0 = 860, 390, 31, 28
    mid = left + 230
    pieces = [f'<svg viewBox="0 0 {width} {y0 + row_h * len(top) + 12}" role="img" aria-label="ค่าสหสัมพันธ์ Spearman กับผลตอบแทนทองวันเดียวกัน">']
    pieces.append(f'<line x1="{mid}" y1="18" x2="{mid}" y2="{y0 + row_h * len(top)}" stroke="#74828a" stroke-width="1"/>')
    for i, row in enumerate(top.itertuples(index=False)):
        y = y0 + i * row_h
        val = float(row.spearman_with_same_session_gold_return)
        bar_w = abs(val) / 0.20 * 205
        x = mid if val >= 0 else mid - bar_w
        color = "#287d65" if val >= 0 else "#bd5c55"
        pieces.append(f'<text x="4" y="{y + 16}" class="svg-small">{esc(row.feature)}</text>')
        pieces.append(f'<rect x="{x:.1f}" y="{y}" width="{bar_w:.1f}" height="18" rx="5" fill="{color}"/>')
        pieces.append(f'<text x="{mid + 215}" y="{y + 15}" class="svg-value">{val:+.3f}  (n={int(row.n_pairs)})</text>')
    pieces.append(f'<text x="{left}" y="{y0 + row_h * len(top) + 9}" class="svg-small">−0.20</text><text x="{mid - 12}" y="{y0 + row_h * len(top) + 9}" class="svg-small">0</text><text x="{mid + 180}" y="{y0 + row_h * len(top) + 9}" class="svg-small">+0.20</text>')
    pieces.append("</svg>")
    return "".join(pieces)


def feature_tables() -> str:
    coverage_index = COVERAGE.set_index("feature")
    sections: list[str] = []
    for key, title, feature_names in GROUPS:
        rows = []
        for name in feature_names:
            label, formula, purpose = INFO[name]
            data = coverage_index.loc[name]
            rows.append(
                "<tr>"
                f"<td><code>{esc(name)}</code><span class='feature-title'>{esc(label)}</span></td>"
                f"<td>{esc(formula)}</td><td>{esc(purpose)}</td>"
                f"<td class='number'>{int(data['non_null_rows']):,} / {int(SUMMARY['gold_rows']):,}<br>{float(data['coverage_pct']):.1f}%</td>"
                "</tr>"
            )
        sections.append(
            f"<details class='group' open><summary><span>{esc(title)}</span><small>{len(feature_names)} ฟีเจอร์</small></summary>"
            "<div class='table-scroll'><table><thead><tr><th>ชื่อในโค้ด / ความหมาย</th><th>คิดจากอะไร / หน่วย</th><th>เหตุผลที่ใส่</th><th>ข้อมูลที่มี</th></tr></thead><tbody>"
            + "".join(rows)
            + "</tbody></table></div></details>"
        )
    return "".join(sections)


def main() -> None:
    top_associations = ASSOCIATIONS.head(12)
    first_association = ASSOCIATIONS.iloc[0]
    second_association = ASSOCIATIONS.iloc[1]
    association_rows = "".join(
        f"<tr><td><code>{esc(r.feature)}</code></td><td>{int(r.n_pairs):,}</td>"
        f"<td>{number(r.pearson_with_same_session_gold_return, 3)}</td>"
        f"<td>{number(r.spearman_with_same_session_gold_return, 3)}</td></tr>"
        for r in top_associations.itertuples(index=False)
    )
    redundancy_rows = "".join(
        f"<tr><td><code>{esc(r.feature_1)}</code></td><td><code>{esc(r.feature_2)}</code></td>"
        f"<td>{int(r.n_pairs):,}</td><td>{float(r.pearson_r):+.3f}</td></tr>"
        for r in REDUNDANCY.itertuples(index=False)
    ) or "<tr><td colspan='4'>ไม่พบคู่ที่ผ่านเกณฑ์นี้</td></tr>"
    s = SUMMARY
    html_doc = f'''<!doctype html>
<html lang="th"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ตรวจฟีเจอร์ทองคำ | Gold Feature Review</title>
<style>
:root{{--ink:#17242b;--muted:#586b74;--paper:#f4f7f6;--card:#fff;--line:#d8e1e2;--green:#1d766a;--gold:#c8963d;--blue:#3984a6;--red:#bd5c55}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}}
.wrap{{max-width:1180px;margin:auto;padding:28px 22px 70px}}.hero{{background:#132d35;color:#f5f3e9;border-radius:24px;padding:32px 34px;margin-bottom:20px}}
.eyebrow{{color:#c7d9d7;font-size:13px;letter-spacing:.08em;text-transform:uppercase}}h1{{font-size:clamp(30px,4vw,48px);line-height:1.14;margin:10px 0 14px}}h2{{font-size:25px;margin:0 0 12px}}h3{{font-size:18px;margin:0 0 10px}}p{{margin:8px 0}}.hero p{{max-width:900px;color:#dae5e0}}
.notice{{background:#fff4d9;border-left:5px solid var(--gold);padding:15px 18px;border-radius:10px;margin:16px 0}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:12px;margin:18px 0}}.card{{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:17px}}
.metric{{font-size:29px;font-weight:750;line-height:1.2;color:var(--green)}}.label{{font-size:13px;color:var(--muted)}}.section{{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:22px;margin:16px 0}}
.small{{font-size:13px;color:var(--muted)}}.table-scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{text-align:left;padding:10px 9px;vertical-align:top;border-bottom:1px solid #e7eded}}th{{font-size:12px;color:#52646b;background:#f7f9f8;position:sticky;top:0}}td.number{{text-align:right;white-space:nowrap}}code{{font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;overflow-wrap:anywhere;color:#234d5d}}
.feature-title{{display:block;margin-top:5px;font-weight:650;color:#253a41}}.group{{background:#fff;border:1px solid var(--line);border-radius:15px;margin:12px 0;overflow:hidden}}.group summary{{cursor:pointer;padding:16px 18px;display:flex;justify-content:space-between;gap:20px;font-weight:700}}.group summary small{{color:var(--muted);font-weight:500;white-space:nowrap}}
.svg-label{{font-size:14px;fill:#263840}}.svg-value{{font-size:13px;fill:#354b53}}.svg-small{{font-size:11px;fill:#566a72}}svg{{max-width:100%;height:auto}}.foot{{font-size:13px;color:var(--muted);border-top:1px solid var(--line);padding-top:16px;margin-top:24px}}
@media(max-width:650px){{.wrap{{padding:14px 10px 40px}}.hero{{padding:24px 20px}}.section{{padding:16px}}}}
</style></head><body><main class="wrap">
<header class="hero"><div class="eyebrow">รายงานตรวจโค้ดและข้อมูลจริง · Gold feature review</div><h1>ฟีเจอร์ทองคำใน gold.py<br>มีอะไร และสัมพันธ์กับข้อมูลอย่างไร</h1>
<p>อ่านตารางราคาทอง เงิน ดอลลาร์ S&amp;P 500, VIX, ข้อมูลเศรษฐกิจ และ COT แบบอ่านอย่างเดียว แล้วคำนวณฟีเจอร์จากโค้ดจริงเพื่อดูความครอบคลุมและความสัมพันธ์เชิงพรรณนา</p>
<div class="notice"><strong>ข้อจำกัดสำคัญ:</strong> correlation ในหน้านี้จับคู่ปัจจัยกับผลตอบแทนทอง<strong>วันเดียวกันตาม date label</strong> และดูความซ้ำระหว่างฟีเจอร์ ไม่ใช่ความสัมพันธ์กับผลตอบแทนอนาคต ไม่ได้บอกว่าใช้ทำนายได้ และไม่ใช่หลักฐานเหตุและผล</div></header>
<section class="grid">
<div class="card"><div class="metric">{s['candidate_feature_count']}</div><div class="label">ฟีเจอร์ผู้สมัครในรุ่นสุดท้าย</div></div>
<div class="card"><div class="metric">{s['core_feature_count']}</div><div class="label">ฟีเจอร์ราคาทองและความเสี่ยง</div></div>
<div class="card"><div class="metric">{s['experimental_feature_count']}</div><div class="label">ฟีเจอร์ข้ามตลาด เศรษฐกิจ COT และเงื่อนไขร่วม</div></div>
<div class="card"><div class="metric">{s['gold_rows']:,}</div><div class="label">แถวทอง · {esc(s['gold_first_date'])} ถึง {esc(s['gold_last_date'])}</div></div>
</section>
<section class="section"><h2>สรุปการตรวจข้อมูล</h2><p>ทุก {s['candidate_feature_count']} ฟีเจอร์มีข้อมูลอย่างน้อยบางช่วง จาก {s['gold_rows']:,} แถวทองที่พบใน snapshot <code>{esc(s['snapshot'])}</code>. มี <strong>{s['redundant_pairs_abs_r_ge_085_min_n_200']} คู่</strong>ที่สัมพันธ์กันสูงกว่า |r| 0.85 เมื่อมีแถวคู่กันอย่างน้อย 200 แถว</p>
<p class="small">ผลตอบแทนวันเดียวกันกับปัจจัยข้ามตลาดเป็นเพียงการจับคู่ date label; วันและเวลาที่แท่งแต่ละตลาดปิดจริงยังยืนยันไม่ได้ ข้อมูลนี้จึงไม่ใช้สรุปว่าฟีเจอร์จะช่วยโมเดล</p>
<h3>ความครอบคลุมข้อมูลของแต่ละหมวด</h3>{coverage_svg()}</section>
<section class="section"><h2>ปัจจัยภายนอกสัมพันธ์กับผลตอบแทนทองวันเดียวกันแค่ไหน</h2><p>วัดด้วย Spearman ซึ่งเน้นการเรียงลำดับและทนต่อค่ากระโดดได้บ้าง ค่าบวกคือไปทางเดียวกัน ค่าลบคือสวนทางกัน ใกล้ 0 คือไม่เห็นความสัมพันธ์แบบลำดับที่ชัดในตัวอย่างนี้ ตารางนี้ตัดฟีเจอร์ที่มีราคาทอง/ผลตอบแทนทองอยู่ในสูตรออก เพื่อลดความสัมพันธ์ที่เกิดจากการเอาข้อมูลเดียวกันมาเทียบกันเอง</p>
{association_svg()}<div class="table-scroll"><table><thead><tr><th>ฟีเจอร์</th><th>คู่ข้อมูล</th><th>Pearson</th><th>Spearman</th></tr></thead><tbody>{association_rows}</tbody></table></div>
<p class="notice">สองอันดับแรกในชุดนี้คือ <code>{esc(first_association['feature'])}</code> (Spearman {number(first_association['spearman_with_same_session_gold_return'], 3)}) และ <code>{esc(second_association['feature'])}</code> (Spearman {number(second_association['spearman_with_same_session_gold_return'], 3)}). เป็นความสัมพันธ์วันเดียวกันเท่านั้น จึงยังบอกไม่ได้ว่าจะทำนายวันข้างหน้าได้</p></section>
<section class="section"><h2>ฟีเจอร์ที่อาจซ้ำกัน</h2><p>ตารางนี้แสดง Pearson |r| ≥ 0.85 (อย่างน้อย 200 คู่ข้อมูล) เพื่อเตือนว่าหลายคอลัมน์อาจให้สัญญาณใกล้กัน ควรทดลองตัดเป็นกลุ่มในขั้นฝึกภายหลัง; ค่า correlation อย่างเดียวไม่ตัดสินว่าคอลัมน์ใดควรอยู่</p>
<div class="table-scroll"><table><thead><tr><th>ฟีเจอร์ 1</th><th>ฟีเจอร์ 2</th><th>คู่ข้อมูล</th><th>Pearson r</th></tr></thead><tbody>{redundancy_rows}</tbody></table></div>
<div class="notice"><strong>สิ่งที่ปรับจากผลตรวจ:</strong> ตัดผลตอบแทนช่วง open-to-close ที่ซ้ำกับ close-to-close เกือบทั้งหมดเมื่อมี gap-return อยู่แล้ว; ตัด momentum20/volatility20 ที่สัมพันธ์กับ directional balance สูง (r≈0.994); ตัด COT net-share ที่ซ้ำสูตรกัน และแก้ path efficiency ให้ใช้ค่าสัมบูรณ์ จึงเหลือ 75 คอลัมน์จากร่าง 79 คอลัมน์</div></section>
<section class="section"><h2>อ่านฟีเจอร์ทั้งหมดใน gold.py</h2><p>หน่วยผลตอบแทน/ระยะห่างที่เขียนเป็น log หรือ ratio เป็นสัดส่วน เช่น 0.01 ใกล้เคียง 1%; ดอกเบี้ยเป็นเปอร์เซ็นต์หรือ bps ตามชื่อ; CPI เป็นข้อมูลรายเดือนที่คงความถี่เดิม</p>{feature_tables()}</section>
<section class="section"><h2>เวลาและข้อจำกัดของแหล่งข้อมูล</h2><ul>
<li>ผลตอบแทนทองและ OHLC คำนวณหลังแท่งทองของวันนั้นตามวันที่ในตาราง หากจะทำนายราคาปิดวันเดียวกัน ใช้ฟีเจอร์เหล่านี้ไม่ได้</li>
<li>เงิน ดอลลาร์ S&amp;P 500 และ VIX หน่วงข้อมูลหนึ่งวัน; ค่าที่หน่วงเป็นสมมติฐานอนุรักษ์นิยม เพราะฐานข้อมูลเก็บ date label ไม่ใช่เวลาปิดแท่งจริง</li>
<li>ดอกเบี้ยรายวันหน่วงหนึ่งวัน; CPI รอ 45 วันจากเดือนอ้างอิงและใช้ค่าปรับปรุงล่าสุด ไม่ใช่ค่าประกาศครั้งแรก</li>
<li>COT ใช้วันรายงาน + 7 วันเมื่อไม่มีวันเผยแพร่จริง ซึ่งเป็น proxy; ฟีเจอร์ใช้ได้หลังรายงานพร้อมแล้วเท่านั้น</li>
<li>แถวและความครอบคลุมของแต่ละแหล่งไม่เท่ากัน; ค่าที่เก่าเกินเกณฑ์จะเป็นช่องว่าง ไม่ forward-fill</li>
</ul><p><strong>สิ่งที่ยังไม่ได้วัด:</strong> correlation กับผลตอบแทนอนาคต, feature importance, การเพิ่มความแม่นยำ, ผล out-of-sample และสาเหตุเชิงเศรษฐศาสตร์ การวัดเหล่านี้ต้องมีสิทธิ์สร้าง target/ประเมินและกำหนดเวลาข้อมูลที่เหมาะสมก่อน</p></section>
<footer class="foot">ข้อมูลจาก PostgreSQL snapshot <code>{esc(s['snapshot'])}</code>, query แบบ REPEATABLE READ READ ONLY; {s['market_source_rows']:,} market rows, {s['macro_source_rows']:,} macro rows, {s['cot_source_rows']:,} COT rows. เวลาปิดแท่งและเวลาที่ผู้ลงทุนเห็นข้อมูลย้อนหลัง: UNKNOWN. SHA-256 ของ gold.py: <code>{esc(s['code_sha256'])}</code>. รายงานนี้เป็น DESCRIPTIVE ONLY.</footer>
</main></body></html>'''
    (HERE / "index.html").write_text(html_doc, encoding="utf-8")
    print(f"Wrote {HERE / 'index.html'}")


if __name__ == "__main__":
    main()
