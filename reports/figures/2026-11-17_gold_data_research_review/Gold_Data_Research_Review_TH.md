# ตรวจข้อมูลจริง เทียบงานภายนอก และเลือกทางสร้างฟีเจอร์ทอง

17 พฤศจิกายน 2026 · ตรวจข้อมูลคลีนจริง3ไฟล์ · 22 หน้า/เอกสารภายนอกที่เกี่ยวข้อง · 12 ตัววัดทดลองจากข้อมูลโปรเจกต์ · 3 ภาพใหม่


คำตอบตรง ๆ: เห็นและคำนวณจากข้อมูลจริงแล้ว ข้อมูล9ชุดพอสำหรับตั้งฐานราคา ความเสี่ยง และบริบทหลายตลาด แต่ยังไม่พอเชื่อมเหตุของข่าว ความคาดหมาย และแรงซื้อทองทุกช่องทาง การเพิ่มสูตรบน9ชุดเดิมไม่ได้สร้างข่าวที่ไม่เคยเก็บขึ้นมา ผลทดลอง12ตัววัดเพิ่มก็ยังไม่แสดงความสัมพันธ์เส้นตรงที่แรงพอให้เรียกว่ามีประโยชน์ต่อโมเดลโดยยืนยันแล้ว


## 1. ข้อมูลจริงที่เปิดอ่านรอบนี้

เปิด cleaned_market_prices.csv, cleaned_macro_indicators.csv และ cleaned_cot_positioning.csv ใน src/quant/data/cleaned โดยตรง รหัส SHA256 ทั้ง3ไฟล์ตรงกับ input ที่ใช้สร้างรายงานรายปีก่อนหน้า จึงยืนยันได้ว่าเลขใน EDA นั้นคำนวณจากแถวจริงชุดเดียวกัน ไม่ได้อนุมานจากภาพหรือข้อความรายงาน


ตรวจ Docker แบบอ่านอย่างเดียวแล้วพบว่า daemon ไม่ทำงาน จึงไม่ได้ query warehouse สดหรือเริ่มระบบ Airflow ที่อาจอัปเดตข้อมูล เอกสาร database_schema.md และ saved warehouse snapshots อื่นมีช่วงวันที่ต่างกัน รายงานนี้ไม่รวม snapshot เหล่านั้นเข้ามาเป็นชุดเดียว


| ข้อมูล | จำนวนแถว | มีค่า/ไม่มีค่า | ช่วงข้อมูล | หน่วย |
|---|---|---|---|---|
| DX-Y.NYB | 2513 | 2513 / 0 | 2016-09-26 ถึง 2026-09-24 | index points |
| XAGUSD | 2581 | 2581 / 0 | 2016-09-26 ถึง 2026-09-24 | USD/troy ounce |
| XAUUSD | 2581 | 2581 / 0 | 2016-09-26 ถึง 2026-09-24 | USD/troy ounce |
| ^GSPC | 2513 | 2513 / 0 | 2016-09-26 ถึง 2026-09-24 | index points |
| ^VIX | 2515 | 2515 / 0 | 2016-09-26 ถึง 2026-09-24 | index points |
| CPIAUCSL | 119 | 118 / 1 | 2016-10-01 ถึง 2026-08-01 | index,1982-1984=100,seasonally adjusted |
| DFF | 3653 | 3653 / 0 | 2016-09-24 ถึง 2026-09-24 | percent per annum |
| DFII10 | 2609 | 2499 / 110 | 2016-09-26 ถึง 2026-09-24 | percent per annum |
| GOLD | 522 | 522 / 0 | 2016-09-27 ถึง 2026-09-22 | contracts; net position is long minus short |


ตัวอย่างแถวท้ายจริงของแต่ละชุดด้านล่างวันที่ต่างกันตามธรรมชาติข้อมูล แถว CPI สิงหาคมไม่ได้หมายความว่าเรารู้ค่าในวันที่1สิงหาคม และแถว COT วันที่22กันยายนไม่ได้หมายความว่าเปิดเผยวันนั้น


| ข้อมูล | วันที่ในต้นทาง | ค่าที่เก็บจริง | หน่วย |
|---|---|---|---|
| CPIAUCSL | 2026-08-01 | 334.131 | index,1982-1984=100,seasonally adjusted |
| GOLD | 2026-09-22 | 225,853 | contracts; net position is long minus short |
| XAUUSD | 2026-09-24 | 4,273.8 | USD/troy ounce |
| XAGUSD | 2026-09-24 | 63.857 | USD/troy ounce |
| DFF | 2026-09-24 | 3.88 | percent per annum |
| DX-Y.NYB | 2026-09-24 | 101.290001 | index points |
| DFII10 | 2026-09-24 | 2.85 | percent per annum |
| ^GSPC | 2026-09-24 | 7,704.129883 | index points |
| ^VIX | 2026-09-24 | 15.67 | index points |


COT แถว22กันยายน2026 มีสัญญาค้าง412,800 สัญญา ฝั่งซื้อ non-commercial253,982 ฝั่งขาย28,129 จึงซื้อสุทธิ225,853 สัญญา หรือ54.71%ของOI ตัวเลขนี้ไม่ใช่ตันทอง ไม่ใช่เงินไหลเข้า และ non-commercial ไม่ได้เท่ากับกลุ่มกองทุน managed money ทั้งหมด


[ดูแถวจริงช่วงต้นและท้ายของทั้ง9ชุด](actual_rows_first_last.csv)


[ดูจำนวนแถว ค่าหาย หน่วย และ hash](actual_data_inventory.csv)


![ภาพ1 — จำนวนข้อมูลจริงและสิ่งที่หายไปเมื่อใช้ทุกฟีเจอร์](01_actual_data_counts.png)

แผงบนเป็นจำนวนค่าตามความถี่ต้นทาง แผงล่างเปรียบเทียบชนิดการนับที่ต่างกัน ทอง2,581วันไม่เท่ากับมี CPI ใหม่2,581ครั้ง เมื่อใช้ทุก54คอลัมน์พร้อมกันเหลือ1,765วัน เริ่ม27กันยายน2019 เพราะการรอประวัติ3ปีของ COT และช่วงที่คำนวณค่าไม่ได้ การบังคับใช้ทุกตัวจึงเสียประวัติโดยไม่จำเป็น ควรให้แต่ละกลุ่มมีช่วงที่ประเมินได้ของตนเอง


ตรวจวันรุนแรงจริงด้วย: 30มกราคม2026 ทองเปลี่ยน−9.26 log% และเงิน−30.51 log% ในไฟล์ แม้ OHLC ผ่านกฎเลขสัมพันธ์กัน ก็ยังไม่ใช่การยืนยันกับราคาอิสระ กรณีเหล่านี้ต้องตรวจ feed/session/ผู้ให้บริการก่อนนำไปเล่าเป็นข่าวเศรษฐกิจหรือเป็นจุดเรียนรู้หลักของโมเดล ไม่ควรลบทิ้งหรือถือว่าถูกต้องอัตโนมัติ


[วันรุนแรงพร้อม OHLC สำหรับตรวจต้นทาง](extreme_rows_for_source_review.csv)


## 2. ข้อมูลเท่านี้พอเชื่อมจุดสำคัญหรือไม่

| คำถามที่ต้องการตอบ | ข้อมูลตอนนี้รองรับแค่ไหน | จุดที่ยังเชื่อมไม่ได้ |
|---|---|---|
| ทองอยู่ในแนวโน้มและระดับเสี่ยงแบบใด | พอสร้างฐานและทดลองฟีเจอร์จากราคาทองจริง | ยังไม่ยืนยันประโยชน์บนช่วงอนาคตใหม่; บางครอบครัวเคยศึกษามาแล้ว |
| เงิน/ดอลลาร์/ผลตอบแทนจริงขยับร่วมทองอย่างไร | พอสำหรับความสัมพันธ์และเงื่อนไขหลายช่วง | เวลาแท่งยังไม่รับรองตรงกัน ความสัมพันธ์พร้อมกันยังไม่ใช่ข้อมูลนำ |
| หลัง Fed หรือ CPI ประกาศ ทองตอบสนองเพราะข่าวเกินคาดหรือไม่ | ยังตอบตรง ๆ ไม่ได้ | ขาด consensus ก่อนข่าว/first release/surprise/ราคาแคบรอบประกาศ |
| กลุ่มใดกำลังซื้อทองจนทำให้ราคาไปต่อ | เห็นเฉพาะบางกลุ่ม futures ผ่าน Legacy COT | ไม่เห็น ETF flow ธนาคารกลาง ตลาดกายภาพ และกลุ่ม managed money แยก |
| ความเสี่ยงทองที่ตลาดกำลังคาดต่างจากอดีตอย่างไร | มีความแกว่งที่เกิดแล้วและ VIX ของหุ้น | ขาดข้อมูล Gold options/implied volatility เช่น GVZ |
| ใช้ตัวแปร54ตัวแล้วจะได้ความแม่นยำ0.9หรือไม่ | ยังสรุปไม่ได้ ไม่มีผลฝึก/ทดสอบใหม่ในรอบนี้ | ต้องระบุว่า0.9เป็นR²ของราคา, accuracyทิศทาง หรือmetricอื่น และเทียบแบบช่วงเวลาใหม่จริง |


54คอลัมน์ไม่ใช่54แหล่งข่าวอิสระ หลายตัวมาจากราคาทองเส้นเดียวกัน และสถานะสุทธิกลุ่ม COT หักล้างกันทางบัญชี บน1,765วันร่วม สัดส่วน non-commercial กับ commercial มี |r|ประมาณ0.988 ในทิศตรงข้าม การใส่ทั้งคู่จึงไม่ได้เพิ่มมุมผู้เล่นอิสระเท่ากับเพิ่มข้อมูลประเภทใหม่


ปีเต็มที่มีให้ตรวจมีเพียง2017–2025 จำนวนวันพอเริ่มประเมินแบบจำลองขนาดจำกัด แต่จำนวนสภาพเศรษฐกิจใหญ่และเหตุการณ์ไม่คาดฝันยังน้อย การเติมค่า CPI/COT ลงรายวันไม่เพิ่มจำนวนเหตุการณ์อิสระ และหน้าต่างผลตอบแทนทับกันทำให้จำนวนวันไม่เท่าจำนวนการทดลองอิสระ


## 3. งานภายนอกบอกอะไรเมื่อเทียบกับฟีเจอร์เรา

ตรวจ22หน้า/เอกสารจากหลายองค์กรและผู้พัฒนา ไม่ใช่22งานทดลองอิสระ และไม่ได้รันโค้ดของคนอื่นหรือเอาข้อมูลภายนอกเข้ามาปนตัวเลขผลวิเคราะห์ ความลึกที่ตรวจได้ระบุในบัตรแหล่งท้ายรายงาน โดยเฉพาะบทความที่ดูได้เพียงบทคัดย่อไม่ถือว่าตรวจวิธีทดลองครบแล้ว


| แหล่ง | สิ่งที่เกี่ยวกับโปรเจกต์เรา | สิ่งที่นำมาคิดต่อ | สิ่งที่ไม่ควรยืมมาอ้าง |
|---|---|---|---|
| Chicago Fed / R01 | แยก expected inflation กับ real rates และความกังวล; ทดสอบหลายความถี่ | เพิ่มมุม T10YIE/DGS2 และพิจารณาสภาพตลาดร่วม แทนใช้ CPIอดีตเพียงอย่างเดียว | สัมประสิทธิ์ของงานไม่ใช่ผลกระทบในข้อมูลเราหรือสูตรซื้อขาย |
| Gold ML paper2023 / R02 | ใช้ VIX ตลาดหุ้น สินค้าโภคภัณฑ์ และพันธบัตรหลายประเทศแบบหน่วง | เรามีหลายหมวดหลักแล้ว ควรตรวจ incremental information และเวลา ก่อนกวาดตลาดเพิ่ม | อ่าน abstract; ไม่ยืนยันประสิทธิภาพหรือความปลอดภัยทางเวลาทั้ง protocol |
| Gold asymmetric volatility2017 / R03 | แยกแรงขาขึ้น/ขาลงและช่วงสั้น/กลาง/ยาว | G09–G13 ควรคงเป็นฐานความเสี่ยง; ถ้าต้องการศึกษาความเสี่ยงภายในวันต้องเพิ่ม intraday | daily std ของเราไม่ใช่ realized variance จากข้อมูลภายในวันของงานนั้น |
| Qlib Alpha158 / R04–R05 | มีแท่งราคา อัตราส่วน และ rolling trend/residual | P10–P12 เป็นตัววัดจาก OHLC ที่เรามี แต่หลายแนวคิดมีใน repoเราอยู่แล้ว | จำนวนสูตรมากหรือใช้กับหุ้นได้ไม่ได้ยืนยันกับทอง; ไม่ยืม volume/VWAP ที่เรายังไม่ยืนยันความหมาย |
| Gold GLD RandomForest GitHub / R06–R07 | โค้ดที่แสดงประมาณ GLD จากราคาแถวเดียวกัน แบ่งสุ่มและรายงานR²สูง | ใช้เตือนให้ตรวจ target/horizon/split ทุกครั้ง | R²ประมาณ0.989 ไม่ใช่อัตราทายทิศอนาคต98.9%; GLDไม่ใช่XAUUSD |
| HF historical gold / R08 | ผสม annual/monthlyประวัติยาวกับ daily GC=F futures และมี indicators | ดูแนวคิดได้ แต่คำนวณบนข้อมูลเราด้วยความถี่ที่ถูกต้อง | ไม่ต่อข้อมูล1833กับspotdailyแล้วนับทุกแถวเป็นข่าวใหม่ |
| HF FinGPT headlines / R09–R10 | เป็นชุดจำแนกภาษาของพาดหัว มีข่าวที่รายงานว่าทองขึ้นลงไปแล้ว | หากทำข่าว ต้องแยกข่าวสะท้อนผลราคาแล้วกับข่าวก่อนราคา และเก็บ timestampจริง | F1ของภาษาไม่ใช่ความแม่นยำทำนายทอง; viewer3fieldsไม่มีเวลาพร้อมjoin |


แหล่งประกอบ: [R01 Chicago Fed: What Drives Gold Prices? (2021)](https://www.chicagofed.org/publications/chicago-fed-letter/2021/464), [R02 Forecasting gold price using machine learning methodologies (2023)](https://doi.org/10.1016/j.chaos.2023.114079), [R03 The asymmetric volatility in the gold market revisited (2017)](https://doi.org/10.1016/j.econlet.2016.11.027), [R04 Microsoft Qlib: Alpha158 source code](https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py), [R05 Microsoft Qlib: data and fit-period documentation](https://github.com/microsoft/qlib/blob/main/docs/component/data.rst), [R06 Gold Price Prediction Project: Random Forest GLD example](https://github.com/jigyasaG18/Gold-Price-Prediction-Project-using-Machine-Learning/blob/main/README.md), [R07 scikit-learn train_test_split documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html), [R08 Hugging Face: historical-gold-prices](https://huggingface.co/datasets/ismailtasdelen/historical-gold-prices), [R09 Hugging Face: FinGPT/fingpt-headline](https://huggingface.co/datasets/FinGPT/fingpt-headline), [R10 FinGPT Sentiment Analysis v3 methodology README](https://github.com/AI4Finance-Foundation/FinGPT/blob/master/fingpt/FinGPT_Sentiment_Analysis_v3/README.md)


กรณีGitHubที่รายงานR²สูง: READMEใช้ X=คอลัมน์ตลาดอื่นในแถวเดียวกัน Y=GLDแถวเดียวกัน และเรียก train_test_split โดยไม่ปิด shuffle เอกสาร APIยืนยันค่าเริ่มต้นสุ่ม การประมาณราคาที่เวลาเดียวกันโดยสุ่มข้ามยุคเป็นคำถามต่างจาก “ก่อนเริ่มช่วง เราจะทายผลตอบแทนทองถัดไปได้ไหม” จึงไม่ใช้คะแนนนั้นตั้งความคาดหวังให้โปรเจกต์เรา


## 4. ลองคำนวณ12มุมการวัดด้วยข้อมูลโปรเจกต์แล้ว

เพื่อไม่หยุดที่การเสนอชื่อ ผมคำนวณตัววัด P01–P12 และตรวจความสัมพันธ์กับผลหลัง20รอบและความเสี่ยงหลัง5รอบ มีการ fitสมการย้อนหลังเพื่อสร้าง P01–P03 แต่ยังไม่ได้ฝึกและทดสอบโมเดลพยากรณ์ ทุกรายการเป็น exploratory และไม่อ้างว่าคิดใหม่เป็นครั้งแรก


### P01 — ความไวต่อดอลลาร์ในบริบทข้อมูลที่ทราบ

วัด/หน่วย: Gold log % per DXY log % · เหตุผล: ให้ความสัมพันธ์เปลี่ยนตามช่วงแทนใช้ค่าคงที่ทุกปี


สูตรที่ตรวจได้: OLS gold5~known dxy5+known ry5+known sp5;120 preceding rows,min100


ผลรวมที่คำนวณ: rกับผลตอบแทน20รอบ +0.093; rกับความเสี่ยง5รอบ +0.063 (n=2441 / 2456 วันตั้งต้น)


ตรวจซ้ำรายปีเต็มที่มีอย่างน้อย100คู่: rกับผลตอบแทน20รอบเป็นบวก 3 ปี เป็นลบ 6 ปี; ช่วง r -0.419 ถึง +0.299 ไม่ใช่หลักฐานว่ามีนัยสำคัญหรือทำนายดีในปีนั้น


ความเกี่ยวข้องกับงานเดิม: extension of existing rolling relationship concepts; not a causal beta


ใช้เฉพาะ120รอบก่อนวันปัจจุบัน มีข้อมูลครบอย่างน้อย100รอบ ปัจจัยมีเวลาหน่วงตาม scenario จึงเป็นสมการจากบริบทข้อมูลที่ทราบ ไม่ใช่ค่าผลกระทบทันทีหรือ betaเชิงสาเหตุ ผลกำไรข้างหน้าไม่ได้ใช้ fitสมการนี้


### P02 — ความไวต่อผลตอบแทนจริงในบริบทที่ทราบ

วัด/หน่วย: Gold log % per1bp · เหตุผล: แยกช่วงทองตอบสนองต่ออัตราแรงกับช่วงที่อ่อนลง


สูตรที่ตรวจได้: same trailing OLS; coefficient of known ry5 in bp


ผลรวมที่คำนวณ: rกับผลตอบแทน20รอบ +0.116; rกับความเสี่ยง5รอบ +0.001 (n=2441 / 2456 วันตั้งต้น)


ตรวจซ้ำรายปีเต็มที่มีอย่างน้อย100คู่: rกับผลตอบแทน20รอบเป็นบวก 6 ปี เป็นลบ 3 ปี; ช่วง r -0.054 ถึง +0.324 ไม่ใช่หลักฐานว่ามีนัยสำคัญหรือทำนายดีในปีนั้น


ความเกี่ยวข้องกับงานเดิม: extension; proxy timing differs from synchronous structural exposure


ใช้เฉพาะ120รอบก่อนวันปัจจุบัน มีข้อมูลครบอย่างน้อย100รอบ ปัจจัยมีเวลาหน่วงตาม scenario จึงเป็นสมการจากบริบทข้อมูลที่ทราบ ไม่ใช่ค่าผลกระทบทันทีหรือ betaเชิงสาเหตุ ผลกำไรข้างหน้าไม่ได้ใช้ fitสมการนี้


### P03 — แรงทองที่เกินเส้นอธิบายจากข้อมูลที่ทราบ

วัด/หน่วย: Gold log % · เหตุผล: ดูว่าราคาแข็งหรืออ่อนเกินภาพที่ดอลลาร์ อัตรา และหุ้นบอกแค่ไหน


สูตรที่ตรวจได้: gold5-current fitted value from strictly prior120 gold origins


ผลรวมที่คำนวณ: rกับผลตอบแทน20รอบ -0.065; rกับความเสี่ยง5รอบ +0.039 (n=2441 / 2456 วันตั้งต้น)


ตรวจซ้ำรายปีเต็มที่มีอย่างน้อย100คู่: rกับผลตอบแทน20รอบเป็นบวก 3 ปี เป็นลบ 6 ปี; ช่วง r -0.171 ถึง +0.125 ไม่ใช่หลักฐานว่ามีนัยสำคัญหรือทำนายดีในปีนั้น


ความเกี่ยวข้องกับงานเดิม: extends G21/G47 residual/divergence idea; missing factors can enter residual


ใช้เฉพาะ120รอบก่อนวันปัจจุบัน มีข้อมูลครบอย่างน้อย100รอบ ปัจจัยมีเวลาหน่วงตาม scenario จึงเป็นสมการจากบริบทข้อมูลที่ทราบ ไม่ใช่ค่าผลกระทบทันทีหรือ betaเชิงสาเหตุ ผลกำไรข้างหน้าไม่ได้ใช้ fitสมการนี้


### P04 — ทองขึ้นขณะดอลลาร์และผลตอบแทนจริงเพิ่ม

วัด/หน่วย: 0/1 · เหตุผล: ทดสอบว่าทองยืนได้ทั้งที่มีแรงกดดันร่วม


สูตรที่ตรวจได้: 1[goldmom5>0,dxy5>0,ry5>0]


ผลรวมที่คำนวณ: rกับผลตอบแทน20รอบ -0.022; rกับความเสี่ยง5รอบ +0.006 (n=2555 / 2570 วันตั้งต้น)


ตรวจซ้ำรายปีเต็มที่มีอย่างน้อย100คู่: rกับผลตอบแทน20รอบเป็นบวก 3 ปี เป็นลบ 6 ปี; ช่วง r -0.245 ถึง +0.106 ไม่ใช่หลักฐานว่ามีนัยสำคัญหรือทำนายดีในปีนั้น


ความเกี่ยวข้องกับงานเดิม: conditional extension of G49, not new source information


### P05 — ซื้อสุทธิเพิ่มพร้อมยอดฝั่งซื้อเพิ่ม

วัด/หน่วย: 0/1 · เหตุผล: แยกองค์ประกอบของยอดสุทธิที่เพิ่ม


สูตรที่ตรวจได้: 1[delta net share4>0,delta long4>0]


ผลรวมที่คำนวณ: rกับผลตอบแทน20รอบ +0.042; rกับความเสี่ยง5รอบ +0.002 (n=2537 / 2552 วันตั้งต้น)


ตรวจซ้ำรายปีเต็มที่มีอย่างน้อย100คู่: rกับผลตอบแทน20รอบเป็นบวก 5 ปี เป็นลบ 4 ปี; ช่วง r -0.299 ถึง +0.294 ไม่ใช่หลักฐานว่ามีนัยสำคัญหรือทำนายดีในปีนั้น


ความเกี่ยวข้องกับงานเดิม: conditioning of existing decomposed COT, can overlap P06


สองเงื่อนไขนี้เกิดพร้อมกันได้ เพราะฝั่งซื้ออาจเพิ่มและฝั่งขายอาจลดพร้อมกัน การเปลี่ยนยอดในกลุ่มไม่ได้ยืนยันธุรกรรมเปิด/ปิดของแต่ละคน


### P06 — ซื้อสุทธิเพิ่มพร้อมยอดฝั่งขายลด

วัด/หน่วย: 0/1 · เหตุผล: ยอดสุทธิเพิ่มอาจมาจากปิดขาย ไม่ได้เพิ่มซื้ออย่างเดียว


สูตรที่ตรวจได้: 1[delta net share4>0,delta short4<0]


ผลรวมที่คำนวณ: rกับผลตอบแทน20รอบ -0.055; rกับความเสี่ยง5รอบ -0.002 (n=2537 / 2552 วันตั้งต้น)


ตรวจซ้ำรายปีเต็มที่มีอย่างน้อย100คู่: rกับผลตอบแทน20รอบเป็นบวก 3 ปี เป็นลบ 6 ปี; ช่วง r -0.281 ถึง +0.322 ไม่ใช่หลักฐานว่ามีนัยสำคัญหรือทำนายดีในปีนั้น


ความเกี่ยวข้องกับงานเดิม: conditioning; P05 and P06 can both equal1; not proof of actual short-cover trades


สองเงื่อนไขนี้เกิดพร้อมกันได้ เพราะฝั่งซื้ออาจเพิ่มและฝั่งขายอาจลดพร้อมกัน การเปลี่ยนยอดในกลุ่มไม่ได้ยืนยันธุรกรรมเปิด/ปิดของแต่ละคน


### P07 — รายงาน COT ที่ใช้เผยแพร่มานานเท่าไร

วัด/หน่วย: calendar days · เหตุผล: ค่าซื้อสุทธิเท่าเดิมแต่รายงานใหม่กับค้างนานให้ความมั่นใจต่างกัน


สูตรที่ตรวจได้: decision proxy minus selected report availability proxy


ผลรวมที่คำนวณ: rกับผลตอบแทน20รอบ +0.037; rกับความเสี่ยง5รอบ +0.033 (n=2537 / 2552 วันตั้งต้น)


ตรวจซ้ำรายปีเต็มที่มีอย่างน้อย100คู่: rกับผลตอบแทน20รอบเป็นบวก 4 ปี เป็นลบ 5 ปี; ช่วง r -0.111 ถึง +0.174 ไม่ใช่หลักฐานว่ามีนัยสำคัญหรือทำนายดีในปีนั้น


ความเกี่ยวข้องกับงานเดิม: availability metadata, distinct from position value; inherits calendar uncertainty


อายุข้อมูลนับจากเวลาเผยแพร่/พร้อมใช้ที่เป็น proxyใน timing audit ไม่ใช่หลักฐานรับข้อมูลจากfeedจริง; P08ใช้7วันเป็นเวลาให้ค่าน้ำหนักลดเหลือประมาณ37% และเก็บ14วันเทียบไว้ ไม่ได้ปรับจนได้ผลดีที่สุด


### P08 — แรงเปลี่ยน COT ถ่วงตามอายุรายงาน

วัด/หน่วย: percentage points of OI share · เหตุผล: ทดลองให้รายงานเก่ามีน้ำหนักลดลง แทนเชื่อเท่ารายงานใหม่


สูตรที่ตรวจได้: 100*delta net share4*exp(-publication proxy age/7days)


ผลรวมที่คำนวณ: rกับผลตอบแทน20รอบ -0.009; rกับความเสี่ยง5รอบ +0.018 (n=2537 / 2552 วันตั้งต้น)


ตรวจซ้ำรายปีเต็มที่มีอย่างน้อย100คู่: rกับผลตอบแทน20รอบเป็นบวก 4 ปี เป็นลบ 5 ปี; ช่วง r -0.302 ถึง +0.268 ไม่ใช่หลักฐานว่ามีนัยสำคัญหรือทำนายดีในปีนั้น


ความเกี่ยวข้องกับงานเดิม: chosen7day e-folding is unvalidated; compare14day in sensitivity, not optimised


อายุข้อมูลนับจากเวลาเผยแพร่/พร้อมใช้ที่เป็น proxyใน timing audit ไม่ใช่หลักฐานรับข้อมูลจากfeedจริง; P08ใช้7วันเป็นเวลาให้ค่าน้ำหนักลดเหลือประมาณ37% และเก็บ14วันเทียบไว้ ไม่ได้ปรับจนได้ผลดีที่สุด


### P09 — เงินเฟ้อที่ทราบประกาศมานานเท่าไร

วัด/หน่วย: calendar days · เหตุผล: ช่วยแยกวันใกล้ข่าวกับช่วงที่ข้อมูลยังคงเดิม


สูตรที่ตรวจได้: decision proxy minus CPI availability proxy


ผลรวมที่คำนวณ: rกับผลตอบแทน20รอบ +0.003; rกับความเสี่ยง5รอบ +0.043 (n=2261 / 2276 วันตั้งต้น)


ตรวจซ้ำรายปีเต็มที่มีอย่างน้อย100คู่: rกับผลตอบแทน20รอบเป็นบวก 3 ปี เป็นลบ 5 ปี; ช่วง r -0.141 ถึง +0.062 ไม่ใช่หลักฐานว่ามีนัยสำคัญหรือทำนายดีในปีนั้น


ความเกี่ยวข้องกับงานเดิม: metadata; actual archive date verified but feed receipt/vintage unverified


อายุข้อมูลนับจากเวลาเผยแพร่/พร้อมใช้ที่เป็น proxyใน timing audit ไม่ใช่หลักฐานรับข้อมูลจากfeedจริง; P08ใช้7วันเป็นเวลาให้ค่าน้ำหนักลดเหลือประมาณ37% และเก็บ14วันเทียบไว้ ไม่ได้ปรับจนได้ผลดีที่สุด


### P10 — ราคาทะลุยอดเก่าแต่ปิดกลับต่ำกว่า

วัด/หน่วย: 0/1 · เหตุผล: แยกการขึ้นต่อได้จริงจากขึ้นแล้วรักษาราคาไว้ไม่ได้


สูตรที่ตรวจได้: 1[high>max(high prior20),close<max(high prior20)]


ผลรวมที่คำนวณ: rกับผลตอบแทน20รอบ -0.031; rกับความเสี่ยง5รอบ +0.046 (n=2541 / 2556 วันตั้งต้น)


ตรวจซ้ำรายปีเต็มที่มีอย่างน้อย100คู่: rกับผลตอบแทน20รอบเป็นบวก 2 ปี เป็นลบ 7 ปี; ช่วง r -0.204 ถึง +0.047 ไม่ใช่หลักฐานว่ามีนัยสำคัญหรือทำนายดีในปีนั้น


ความเกี่ยวข้องกับงานเดิม: related to earlier OHLC/breakout families; no novelty or forecasting-benefit claim


### P11 — ราคาปิดอยู่ส่วนบนหรือล่างของช่วงวัน

วัด/หน่วย: score -1 to+1 · เหตุผล: วันแกว่งกว้างแต่ปิดบนกับปิดล่างอาจมีความหมายต่างกัน


สูตรที่ตรวจได้: (2close-high-low)/(high-low)


ผลรวมที่คำนวณ: rกับผลตอบแทน20รอบ -0.017; rกับความเสี่ยง5รอบ +0.040 (n=2561 / 2576 วันตั้งต้น)


ตรวจซ้ำรายปีเต็มที่มีอย่างน้อย100คู่: rกับผลตอบแทน20รอบเป็นบวก 0 ปี เป็นลบ 9 ปี; ช่วง r -0.079 ถึง -0.015 ไม่ใช่หลักฐานว่ามีนัยสำคัญหรือทำนายดีในปีนั้น


ความเกี่ยวข้องกับงานเดิม: ALREADY IN REPOSITORY xauusd_snapshot_close_location_value; extends snapshot to exploratory historical calculation


ตัวนี้มีอยู่ใน research/features/feature_registry.md และ src/quant/eda/features/ohlc_snapshot.py แล้ว จึงไม่เรียกว่าเป็นการค้นพบใหม่ และสถานะเดิมไม่ได้รับรองประโยชน์พยากรณ์


### P12 — ขึ้นไปสูงแล้วถูกกดกลับมากแค่ไหน

วัด/หน่วย: fraction0to1 · เหตุผล: ดูแรงที่ราคาไม่สามารถรักษาบริเวณสูงของวันไว้ได้


สูตรที่ตรวจได้: (high-max(open,close))/(high-low)


ผลรวมที่คำนวณ: rกับผลตอบแทน20รอบ +0.007; rกับความเสี่ยง5รอบ -0.040 (n=2561 / 2576 วันตั้งต้น)


ตรวจซ้ำรายปีเต็มที่มีอย่างน้อย100คู่: rกับผลตอบแทน20รอบเป็นบวก 4 ปี เป็นลบ 5 ปี; ช่วง r -0.057 ถึง +0.148 ไม่ใช่หลักฐานว่ามีนัยสำคัญหรือทำนายดีในปีนั้น


ความเกี่ยวข้องกับงานเดิม: Qlib kbar style; related to old OHLC features; not proof of selling cause


![ภาพ2 — สูตรเพิ่มแล้วไม่ได้ทำให้ความสัมพันธ์แรงขึ้นอัตโนมัติ](02_prototypes_exploratory.png)

แกนเป็นrไม่มีหน่วย ไม่ใช่คะแนนทายถูก ตัว P01/P02 มีค่าเชิงเส้นกับผลตอบแทน20รอบประมาณ+0.09/+0.12 ส่วนตัวอื่นหลายตัวใกล้0 จึงยังไม่มีเหตุผลเพียงพอให้ประกาศว่า12ตัวนี้ช่วยโมเดลจริง การไม่มีความสัมพันธ์เส้นตรงแรงก็ยังไม่พิสูจน์ว่าไม่มีประโยชน์ในแบบไม่เป็นเส้นตรง แต่ต้องให้การทดสอบข้อมูลใหม่ตอบ ไม่ใช่เรื่องเล่า


![ภาพ3 — ความไวตามบริบทและแรงราคาที่อธิบายไม่หมดเปลี่ยนตามเวลา](03_changing_context.png)

บนคือความชันดอลลาร์หน่วยGoldlog%ต่อDXYlog% กลางคือGoldlog%ต่อ1bpของผลตอบแทนจริง ล่างคือแรงราคาGoldlog%ที่เกินสมการย้อนหลัง ปัจจัยที่เดิมควรดูสัมพันธ์สวนทางอาจมีค่าสลับทางเมื่อหน่วงข้อมูลและเปลี่ยนช่วงตัวอย่าง จึงต้องใช้ความมั่นใจ/ช่วงเวลาและข้อมูลเพิ่ม ไม่ควรเรียกค่าที่เหลือว่าข่าวหรือแรงซื้อธนาคารกลางโดยไม่มีข้อมูลวัด


[12ตัววัดทดลองพร้อมสูตร หน่วย และเหตุผล](project_only_prototype_catalog.csv)


[ผลรวมและรายปีของ12ตัววัด](prototype_descriptive_forward_screen.csv)


[วันเริ่ม/วันจบข้อมูลที่ใช้ fitสมการย้อนหลัง](rolling_transformation_fit_audit.csv)


## 5. เพิ่มข้อมูลอะไรจึงมีโอกาสเชื่อมจุดที่ขาด

ลำดับต่อไปเป็นการประเมินจากช่องว่างที่พบและงานต้นทาง ไม่ใช่ผลทดลองว่าดึงมาแล้วคะแนนจะเพิ่ม ตัวเลขภายนอกยังไม่ถูกนำเข้าฐานของโปรเจกต์ การเพิ่มควรเข้า data pipeline ของเราโดยเก็บหน่วย แหล่ง เวลาเผยแพร่ เวลาได้รับ และเวอร์ชันให้ชัด แล้วค่อยคำนวณฟีเจอร์เอง


### D00 — เวลาปิดแท่ง/first-seen และข้อมูลฉบับแรก

| คำถาม | คำตอบ |
|---|---|
| ลำดับ/เหมาะกับเป้าหมาย | สูงสุดสำหรับทุกเป้าหมาย |
| ข้อมูลที่จะเก็บ | ยืนยัน bar close+complete, observed_at,available_at,ingested_at, vintage/revision |
| หน่วยและความถี่ | timestamp UTC + timezone/session · รายแถว/รายประกาศ |
| จุดที่ช่วยเติม | ค่าที่เคยใส่เป็นอดีตอาจยังไม่รู้ ณ เวลาตั้งต้น |
| ฟีเจอร์ที่คิดต่อได้ | lag/age/revision flag, calendar of actual releases |
| ความไม่แน่ใจที่ต้องตรวจ | จำเป็นก่อนอ้างผลทดสอบตามเวลา แต่ไม่ได้เพิ่มข่าวใหม่โดยตัวมันเอง |


แหล่งประกอบ: [R05 Microsoft Qlib: data and fit-period documentation](https://github.com/microsoft/qlib/blob/main/docs/component/data.rst), [R18 SF Fed: US Monetary Policy Event-Study Database](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/), [R19 ALFRED: historical vintages](https://alfred.stlouisfed.org/)


### D01 — GVZ ความผันผวนคาดหมายของทอง

| คำถาม | คำตอบ |
|---|---|
| ลำดับ/เหมาะกับเป้าหมาย | สูงถ้าเป้าหมายคือความเสี่ยง |
| ข้อมูลที่จะเก็บ | GVZCLS daily close และ metadataเวลา |
| หน่วยและความถี่ | จุดดัชนี; implied vol แบบรายปี · รายวัน |
| จุดที่ช่วยเติม | VIX สะท้อนหุ้น ไม่ได้วัดความกังวลทองโดยตรง |
| ฟีเจอร์ที่คิดต่อได้ | GVZ level/change, implied vs trailingGoldVol with aligned units |
| ความไม่แน่ใจที่ต้องตรวจ | คาดว่าช่วยแยก uncertainty ของทอง แต่ยังไม่ได้คำนวณ incremental benefit ในชุดเรา |


แหล่งประกอบ: [R13 FRED GVZCLS](https://fred.stlouisfed.org/series/GVZCLS), [R14 Cboe: GVZ product definition](https://cdn.cboe.com/resources/regulation/circulars/regulatory/RG11-048.pdf)


### D02 — DGS2 + DGS10 และ breakeven T10YIE

| คำถาม | คำตอบ |
|---|---|
| ลำดับ/เหมาะกับเป้าหมาย | สูงสำหรับบริบทอัตรา/เงินเฟ้อ |
| ข้อมูลที่จะเก็บ | nominal2y, nominal10y, existingDFII10; T10YIE as derived check |
| หน่วยและความถี่ | %ต่อปี; changes bp · รายวัน |
| จุดที่ช่วยเติม | มี CPI อดีตและอัตราที่เกิดจริง แต่ยังขาดมุมราคาตลาดต่ออนาคต |
| ฟีเจอร์ที่คิดต่อได้ | 2y rate change,2y-DFF spread,nominal-real decomposition |
| ความไม่แน่ใจที่ต้องตรวจ | ไม่เพิ่ม T10YIE,DGS10,DFII10 เป็น3เสียงอิสระ; มี identityและrisk/liquidity premia |


แหล่งประกอบ: [R01 Chicago Fed: What Drives Gold Prices? (2021)](https://www.chicagofed.org/publications/chicago-fed-letter/2021/464), [R11 FRED T10YIE](https://fred.stlouisfed.org/series/T10YIE), [R12 FRED DGS2](https://fred.stlouisfed.org/series/DGS2)


### D03 — ETF gold holdings/flows

| คำถาม | คำตอบ |
|---|---|
| ลำดับ/เหมาะกับเป้าหมาย | สูงสำหรับอุปสงค์ลงทุน |
| ข้อมูลที่จะเก็บ | GLD/IAU tonnes,shares and net flow; extend WGC global |
| หน่วยและความถี่ | ตัน,ตันเปลี่ยน,%holdings,USDflow · รายกองตามต้นทาง;ทั่วโลกรายสัปดาห์/เดือน |
| จุดที่ช่วยเติม | COT เป็น futures positions ไม่ใช่แรงซื้อผ่านกองทุนทองทั้งหมด |
| ฟีเจอร์ที่คิดต่อได้ | holdings change5/20, flow momentum, price-flow divergence |
| ความไม่แน่ใจที่ต้องตรวจ | แยก AUM-price effect และ holdings changeออกจากcashflowจริง; เวลารับข้อมูลอาจหน่วง |


แหล่งประกอบ: [R15 World Gold Council: Gold ETFs holdings and flows](https://www.gold.org/goldhub/data/gold-etfs-holdings-and-flows), [R16 SPDR Gold Shares: historical data](https://www.spdrgoldshares.com/usa/gld/)


### D04 — ข่าว CPI/FOMC พร้อมความคาดหมายก่อนประกาศ

| คำถาม | คำตอบ |
|---|---|
| ลำดับ/เหมาะกับเป้าหมาย | สูงสุดถ้าต้องตอบผลของประกาศ |
| ข้อมูลที่จะเก็บ | first-release actual,pre-release consensus, FOMC schedule, market surprise, intraday Gold |
| หน่วยและความถี่ | actual-consensus pp;rate surprise bp;timestamp UTC · รายเหตุการณ์;ราคา1/5นาที |
| จุดที่ช่วยเติม | DFF ไม่ใช่ surprise และ CPI ล่าสุดไม่บอกว่าตลาดผิดคาดแค่ไหน |
| ฟีเจอร์ที่คิดต่อได้ | CPI surprise,policy/path surprise,post-event1/5/20-row features |
| ความไม่แน่ใจที่ต้องตรวจ | สำหรับ intraday impact ต้องเพิ่มราคาช่วงแคบ; retrospective surprise ไม่สมมติว่ารู้ได้ทันที |


แหล่งประกอบ: [R18 SF Fed: US Monetary Policy Event-Study Database](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/), [R19 ALFRED: historical vintages](https://alfred.stlouisfed.org/)


### D05 — Disaggregated COT

| คำถาม | คำตอบ |
|---|---|
| ลำดับ/เหมาะกับเป้าหมาย | กลางถึงสูงสำหรับผู้เล่น/สถานะ |
| ข้อมูลที่จะเก็บ | Managed Money,Swap Dealer,Producer,Other; consistentfutures-only |
| หน่วยและความถี่ | สัญญา,%OI,Δshare pp,percentile · รายรายงาน CFTC |
| จุดที่ช่วยเติม | Legacy non-commercial รวมผู้เล่นต่างชนิดเข้าด้วยกัน |
| ฟีเจอร์ที่คิดต่อได้ | MM net share,MM long vs shorts,group divergence/concentration |
| ความไม่แน่ใจที่ต้องตรวจ | เป็นรายงานช้า ยังไม่บอกเงินจริงหรือเจตนา และต้องเก็บ calendar/vintage |


แหล่งประกอบ: [R17 CFTC: Disaggregated COT explanatory notes](https://www.cftc.gov/MarketReports/CommitmentsofTraders/DisaggregatedExplanatoryNotes/index.htm)


### D06 — GPR และข่าวที่มีเวลาตีพิมพ์จริง

| คำถาม | คำตอบ |
|---|---|
| ลำดับ/เหมาะกับเป้าหมาย | กลาง เลือกเมื่อสมมติฐานเกี่ยวกับข่าวความเสี่ยง |
| ข้อมูลที่จะเก็บ | GPR archivedvintages or timestampedgold/macro/geopoliticalnews |
| หน่วยและความถี่ | จุดดัชนี,คะแนนข้อความ,จำนวนข่าว · ตามเวลาปล่อยจริง;dailyGPRอัปเดตสัปดาห์ |
| จุดที่ช่วยเติม | VIX อาจไม่จับข่าวที่เกี่ยวกับทองโดยตรง |
| ฟีเจอร์ที่คิดต่อได้ | risk shock,threat/act split,news novelty and prior-news age |
| ความไม่แน่ใจที่ต้องตรวจ | ห้ามใช้ข้อความรายงานผลราคาหลังเหตุการณ์เป็นตัวทายก่อนเหตุการณ์; no proof strongerpoint yet |


แหล่งประกอบ: [R09 Hugging Face: FinGPT/fingpt-headline](https://huggingface.co/datasets/FinGPT/fingpt-headline), [R10 FinGPT Sentiment Analysis v3 methodology README](https://github.com/AI4Finance-Foundation/FinGPT/blob/master/fingpt/FinGPT_Sentiment_Analysis_v3/README.md), [R20 Caldara/Iacoviello: Geopolitical Risk index and replication](https://www.matteoiacoviello.com/gpr.htm)


### D07 — ธนาคารกลาง/อุปสงค์กายภาพ

| คำถาม | คำตอบ |
|---|---|
| ลำดับ/เหมาะกับเป้าหมาย | กลางสำหรับเป้าหมายหลายสัปดาห์ถึงเดือน |
| ข้อมูลที่จะเก็บ | officialreserves changes,quarterlydemand |
| หน่วยและความถี่ | ตัน;ตันเปลี่ยน · รายเดือน/ไตรมาสและหน่วงประกาศ |
| จุดที่ช่วยเติม | ผู้ซื้อทองจริงจำนวนหนึ่งไม่ปรากฏใน COT/ETF |
| ฟีเจอร์ที่คิดต่อได้ | published reserve change,slow-demand regime |
| ความไม่แน่ใจที่ต้องตรวจ | ไฟล์รายเดือนระบุช้าสองเดือน; ไม่ช่วยชี้ผลวันเดียวทันที |


แหล่งประกอบ: [R21 World Gold Council: official gold reserves](https://www.gold.org/goldhub/data/gold-reserves-by-country)


### D08 — ประวัติยาวขึ้นของข้อมูลชนิดเดิม

| คำถาม | คำตอบ |
|---|---|
| ลำดับ/เหมาะกับเป้าหมาย | สูงสำหรับความทนทาน ไม่ใช่เพิ่มชนิดปัจจัย |
| ข้อมูลที่จะเก็บ | extendsameGoldSilverFXratesCPI/COT underconsistentcleaning |
| หน่วยและความถี่ | หน่วยเดิมและcalendarsเดิม · ความถี่เดิม |
| จุดที่ช่วยเติม | ปีเต็ม9ปีและ COT156reportwarmup จำกัดจำนวนสภาพตลาดที่เห็น |
| ฟีเจอร์ที่คิดต่อได้ | warmup and moreindependentregimes,notnewindicatorcolumns |
| ความไม่แน่ใจที่ต้องตรวจ | ห้ามต่อspotกับfuturesหรือเอาค่ารายปีซ้ำเป็นรายวันเพื่อเพิ่มจำนวน |


แหล่งประกอบ: [R01 Chicago Fed: What Drives Gold Prices? (2021)](https://www.chicagofed.org/publications/chicago-fed-letter/2021/464), [R03 The asymmetric volatility in the gold market revisited (2017)](https://doi.org/10.1016/j.econlet.2016.11.027), [R08 Hugging Face: historical-gold-prices](https://huggingface.co/datasets/ismailtasdelen/historical-gold-prices)


ถ้าต้องเลือกเพิ่มเป็นชุดแรก: จัดเวลาและvintageให้เชื่อถือได้ก่อน จากนั้นเป้าหมายความเสี่ยงเริ่มGVZ ส่วนเป้าหมายแนวโน้ม/แรงขับเริ่มDGS2+nominal10y/breakevenและETFholdings สำหรับโจทย์ประกาศดอกเบี้ยให้แยกเป็น eventdataset โดยเฉพาะ จึงไม่ต้องดึงทุกอย่างพร้อมกัน


GVZสะท้อนความผันผวนคาดหมายผ่านGLDoptions ถ้าเอาไปเทียบกับstdรายวันต้องแปลงสเกล เช่นGVZ/√252เป็นค่าประมาณรายวันภายใต้สมมติฐานจำนวนวันซื้อขายเดียวกัน และต้องรู้ว่าเป็นคนละเครื่องมือ คนละ horizon และรวม riskpremium จึงไม่ควรเรียกผลต่างตรง ๆ ว่าราคาผิดแน่นอน


ความคาดหมายเงินเฟ้อจากbreakevenมาจากส่วนต่างnominalกับreal yield จึงไม่ใช่ตัวแปรอิสระสามตัว อีกทั้งมีrisk/liquiditypremium ผลตอบแทน2ปีเองก็ไม่ได้เป็นความคาดหมายFedล้วน สิ่งที่เพิ่มคือมุมราคาตลาดต่ออนาคตที่แตกต่างจากCPIที่วัดอดีต ไม่ใช่การรับประกันว่าจะมีrสูง


แหล่งประกอบ: [R11 FRED T10YIE](https://fred.stlouisfed.org/series/T10YIE), [R22 Federal Reserve: inflation compensation and premiums](https://www.federalreserve.gov/data/yield-curve-tables/feds200805_1.html)


[ลำดับข้อมูลเพิ่มและคำถามที่แต่ละชนิดตอบ](additional_data_priorities_TH.csv)


## 6. แผนทำฟีเจอร์ที่ตัดสินด้วยข้อมูลของเรา

| ขั้น | ผลที่ต้องได้ |
|---|---|
| 1. นิยามงาน | ระบุผลตอบแทนหรือความเสี่ยง และ1/5/20รอบก่อน; ไม่เลือกเป้าหมายตามตัวที่คะแนนดูดีที่สุด |
| 2. ยืนยันข้อมูลและเวลา | ตรวจ extremebarsกับfeedอิสระ/metadata และใช้เฉพาะข้อมูลที่พร้อมใช้ก่อนวันตั้งต้นจริง; CPIฉบับแรก/ปฏิทินCOTต้องรักษา |
| 3. สร้างชุดฐานเล็ก | ราคา+ความเสี่ยงที่เลือกไม่ซ้ำ เช่นmomentum20/60,vol20,ATRหรือช่วงแกว่ง,drawdown; หากทำนายระดับราคาให้มีbaselineราคาล่าสุด |
| 4. เพิ่มทีละกลุ่ม | ฐาน→ดอลลาร์/ผลตอบแทน→เงิน→COT→GVZ/ETF/ความคาดหมายเมื่อเก็บแล้ว แยกตัววัดบริบทออกจากแหล่งข้อมูลใหม่ |
| 5. แบ่งตามเวลา | fitการปรับสเกลและค่าสัมประสิทธิ์ในอดีตเท่านั้น เว้นช่วงผลลัพธ์ที่ทับข้ามชุด และประเมินบนข้อมูลใหม่ที่ไม่ได้ใช้เลือกสูตร |
| 6. วัดเพิ่ม/ถอด | ตรวจว่าเพิ่มกลุ่มแล้วดีขึ้นจากฐานหรือไม่ ถอดออกแล้วเสียจริงไหม และปีใดดี/แย่ ไม่ใช้rตัวเดียวแทนfeatureimportance |
| 7. ตรวจความคุ้ม | ผลควรคงทนต่อเวลาพร้อมใช้ วันสุดโต่ง และช่วงตลาดต่างกัน; ถ้าใช้ซื้อขายต้องรวมต้นทุนและเวลาที่ซื้อขายได้จริง |
| 8. นำเข้าgold.py | ค่อยนำเฉพาะสูตรที่มีนิยามชัดพร้อมmetadataและผลประเมินเข้าสู่ฟังก์ชันสร้างฟีเจอร์ ไม่ใส่66คอลัมน์เพียงเพราะคำนวณได้ |


ความเห็นของผมจากหลักฐานตอนนี้: ควรใช้9ชุดเดิมเป็นฐานต่อ แต่การเพิ่มindicatorจากราคาอย่างเดียวกำลังตอบคำถามซ้ำ สิ่งที่มีโอกาสเปิดมุมใหม่กว่าคือ expectedinflation/policypath, demandผ่านETF และ gold-specificimpliedrisk ส่วนข่าวความเสี่ยง/COTแยกกลุ่ม/ธนาคารกลางค่อยเพิ่มตามhorizonที่ต้องการ การกล่าวว่า“มีโอกาส”เป็นข้อเสนอให้ทดสอบ ไม่ใช่ผลสำเร็จแล้ว


## 7. แหล่งภายนอกที่ตรวจและระดับหลักฐาน

### R01 — Chicago Fed: What Drives Gold Prices? (2021)

[เปิดต้นทาง](https://www.chicagofed.org/publications/chicago-fed-letter/2021/464)

ตรวจได้ถึงระดับ: PRIMARY_RESEARCH_FULL_PAGE


พบอะไร: วิเคราะห์ความคาดหวังเงินเฟ้อ ผลตอบแทนจริง และความกังวล ใช้หลายความถี่


เกี่ยวกับเรา: สนับสนุนว่าต้องแยก CPI ที่เกิดแล้วออกจากเงินเฟ้อที่ตลาดคาด และให้ความสัมพันธ์เปลี่ยนตามช่วง


ข้อจำกัด: ไม่มีผลทดสอบโมเดลของเรา; ความสัมพันธ์ในงานไม่ใช่สาเหตุที่ยืนยันแล้ว


### R02 — Forecasting gold price using machine learning methodologies (2023)

[เปิดต้นทาง](https://doi.org/10.1016/j.chaos.2023.114079)

ตรวจได้ถึงระดับ: PUBLISHER_ABSTRACT_ONLY_FULLTEXT403


พบอะไร: ใช้ตลาดหุ้นหลายประเทศ VIX สินค้าโภคภัณฑ์ พันธบัตร และค่าหน่วงย้อนหลัง


เกี่ยวกับเรา: เทียบกับ G17–G32 ของเรา: มีหลายหมวดแล้ว ควรตรวจเวลาและข้อมูลเพิ่มจริงก่อนเพิ่มหุ้นทุกประเทศ


ข้อจำกัด: อ่านบทคัดย่อ/ส่วนสรุปผู้พิมพ์ที่ค้นพบ; full page403 ไม่ได้ตรวจ protocol หรือทำซ้ำคะแนน


### R03 — The asymmetric volatility in the gold market revisited (2017)

[เปิดต้นทาง](https://doi.org/10.1016/j.econlet.2016.11.027)

ตรวจได้ถึงระดับ: PUBLISHER_ABSTRACT_AND_METHOD_EXCERPT


พบอะไร: ใช้ intraday gold futures และแยกความแปรปรวนขาขึ้น/ขาลงใน rolling HAR


เกี่ยวกับเรา: G09–G13 มีแนวคิดใกล้เคียง แต่ daily close-to-close ของเราไม่เท่ากับ realized intraday variance


ข้อจำกัด: ไม่ยืมผลกำไรหรือผลทดสอบมาอ้างกับ XAUUSD; ไม่ได้ทำซ้ำงาน


### R04 — Microsoft Qlib: Alpha158 source code

[เปิดต้นทาง](https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py)

ตรวจได้ถึงระดับ: PRIMARY_CODE_INSPECTED


พบอะไร: มีสัดส่วนแท่งราคา แนวโน้ม rolling R² และค่าที่เหลือจากเส้นแนวโน้ม


เกี่ยวกับเรา: ใช้ตรวจแนวคิด P10–P12 และการปรับสเกล ราคา/OHLC ของเราพอคำนวณบางส่วน


ข้อจำกัด: เป็นโครงงานข้อมูลหุ้น ไม่ใช่หลักฐานว่าทุกสูตรใช้กับทองได้; ไม่คัดลอก volume/VWAP ที่ไม่มีความหมายตรง


### R05 — Microsoft Qlib: data and fit-period documentation

[เปิดต้นทาง](https://github.com/microsoft/qlib/blob/main/docs/component/data.rst)

ตรวจได้ถึงระดับ: PRIMARY_DOCUMENTATION


พบอะไร: แยกช่วง fit preprocessing และนิยาม label ตามเวลาที่ซื้อขายได้


เกี่ยวกับเรา: ใช้เป็นแนวทางแยกเวลารู้ข้อมูลกับเป้าหมายจริงก่อนเลือกฟีเจอร์


ข้อจำกัด: label ซื้อขายหุ้นจีนของ Qlib ใช้แทนแท่ง XAUUSD ของเราไม่ได้


### R06 — Gold Price Prediction Project: Random Forest GLD example

[เปิดต้นทาง](https://github.com/jigyasaG18/Gold-Price-Prediction-Project-using-Machine-Learning/blob/main/README.md)

ตรวจได้ถึงระดับ: AUTHOR_README_CODE_INSPECTED_NOT_EXECUTED


พบอะไร: ใช้ SPX/USO/SLV/EURUSD แถวเดียวกันประมาณ GLD และ train_test_split โดยไม่กำหนด shuffle=False รายงาน R² ราว0.989


เกี่ยวกับเรา: ใช้เป็นตัวอย่างว่าคะแนนสูงต้องถามว่าวัดอะไร: GLD ETF หรือทอง spot, ราคาเวลาเดียวกันหรือราคาอนาคต


ข้อจำกัด: target ไม่ได้เลื่อนไปอนาคตในโค้ดที่แสดง และสุ่มปะปนเวลา จึงเทียบกับการพยากรณ์อนาคตของเราไม่ได้


### R07 — scikit-learn train_test_split documentation

[เปิดต้นทาง](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html)

ตรวจได้ถึงระดับ: PRIMARY_API_DOCUMENTATION


พบอะไร: ค่าเริ่มต้น shuffle=True


เกี่ยวกับเรา: ช่วยยืนยันวิธีแบ่งข้อมูลในตัวอย่าง GitHub


ข้อจำกัด: เอกสาร API ไม่ใช่บททดสอบการพยากรณ์ทอง


### R08 — Hugging Face: historical-gold-prices

[เปิดต้นทาง](https://huggingface.co/datasets/ismailtasdelen/historical-gold-prices)

ตรวจได้ถึงระดับ: DATASET_CARD_AND_VIEWER_INSPECTED


พบอะไร: การ์ดผสมประวัติ annual/monthly กับ Yahoo GC=F daily futures; viewer มี annual_derived ซ้ำข้ามเดือน


เกี่ยวกับเรา: เป็นบทเรียนเรื่องหน่วย ความถี่ และ futures/spot; รายการ indicator หลายตัวคำนวณจากข้อมูลเราได้อยู่แล้ว


ข้อจำกัด: ไม่ใช่ข้อมูล XAUUSD ของโปรเจกต์ ไม่ได้นำมาใช้หรือถือข้อมูลปี1833เป็น daily history; ไม่ได้ตรวจไฟล์ทั้งชุด


### R09 — Hugging Face: FinGPT/fingpt-headline

[เปิดต้นทาง](https://huggingface.co/datasets/FinGPT/fingpt-headline)

ตรวจได้ถึงระดับ: DATASET_CARD_AND_VIEWER_INSPECTED


พบอะไร: viewer มี input/instruction/output สำหรับจำแนกพาดหัว รวมถึงข่าวว่าทองขึ้นหรือลงไปแล้ว


เกี่ยวกับเรา: ใช้แนวคิดแยกข่าวรายงานอดีตจากข่าวมองอนาคต หากภายหลังเรามีข่าวที่เก็บเวลาจริง


ข้อจำกัด: ไม่ใช่ target ผลตอบแทนทองในอนาคต; schema ที่เห็นไม่มีเวลาข่าวพร้อม join จึงไม่ได้เอามาเติมแถวราคาทอง


### R10 — FinGPT Sentiment Analysis v3 methodology README

[เปิดต้นทาง](https://github.com/AI4Finance-Foundation/FinGPT/blob/master/fingpt/FinGPT_Sentiment_Analysis_v3/README.md)

ตรวจได้ถึงระดับ: PRIMARY_AUTHOR_DOCUMENTATION


พบอะไร: คะแนน sentiment จำแนกภาษา และต้องแยกจากการสูง/ต่ำกว่าคาด


เกี่ยวกับเรา: ช่วยออกแบบข้อมูลข่าวให้ตอบเรื่อง event/expectations ไม่ใช่เพียงบวก/ลบของภาษา


ข้อจำกัด: คะแนน F1 จำแนกข้อความไม่ใช่ความแม่นยำทำนายทอง


### R11 — FRED T10YIE

[เปิดต้นทาง](https://fred.stlouisfed.org/series/T10YIE)

ตรวจได้ถึงระดับ: PRIMARY_SERIES_METADATA


พบอะไร: อัตรา breakeven inflation10ปี รายวัน คำนวณจาก DGS10 และ DFII10


เกี่ยวกับเรา: เพิ่มมุมเงินเฟ้อที่สะท้อนในราคาพันธบัตรเพื่อเทียบกับ CPI ที่เกิดแล้ว


ข้อจำกัด: มี inflation-risk/liquidity premia และมีข้อมูลซ้ำทางพีชคณิตกับ nominal/real yield; ไม่ใช่ความคาดหวังบริสุทธิ์


### R12 — FRED DGS2

[เปิดต้นทาง](https://fred.stlouisfed.org/series/DGS2)

ตรวจได้ถึงระดับ: PRIMARY_SERIES_METADATA


พบอะไร: ผลตอบแทนพันธบัตรรัฐบาลสหรัฐอายุ2ปี %ต่อปี รายวัน


เกี่ยวกับเรา: ทดลองมุมคาดหมายเส้นทางดอกเบี้ยเพิ่มเติมจาก DFF ที่เกิดจริง


ข้อจำกัด: ผลตอบแทน2ปีมีปัจจัยอื่นด้วย ไม่เท่ากับความคาดหวังอัตรา Fed ล้วน


### R13 — FRED GVZCLS

[เปิดต้นทาง](https://fred.stlouisfed.org/series/GVZCLS)

ตรวจได้ถึงระดับ: PRIMARY_SERIES_METADATA


พบอะไร: Cboe Gold ETF Volatility Index มีค่าปิดรายวัน


เกี่ยวกับเรา: มีเป้าหมายตรงกับความเสี่ยงทองมากกว่า VIX หุ้น


ข้อจำกัด: เป็นทองผ่าน GLD options และหน่วยดัชนี annualized ไม่ใช่ daily Gold return %


### R14 — Cboe: GVZ product definition

[เปิดต้นทาง](https://cdn.cboe.com/resources/regulation/circulars/regulatory/RG11-048.pdf)

ตรวจได้ถึงระดับ: PRIMARY_EXCHANGE_DESCRIPTION


พบอะไร: GVZ ประเมินความผันผวนคาดหมาย30วันจาก GLD options ตามวิธี VIX


เกี่ยวกับเรา: ตรวจ implied-versus-past volatility โดยปรับหน่วยให้ตรงก่อน


ข้อจำกัด: ETF options ไม่ใช่ความผันผวน spot ที่รับประกันว่าจะเกิดจริง


### R15 — World Gold Council: Gold ETFs holdings and flows

[เปิดต้นทาง](https://www.gold.org/goldhub/data/gold-etfs-holdings-and-flows)

ตรวจได้ถึงระดับ: PRIMARY_DATA_METHODOLOGY_PAGE


พบอะไร: แยกทองที่ถือหน่วยตันกับ flow USD มีอัปเดตรายสัปดาห์/เดือน


เกี่ยวกับเรา: เพิ่มข้อมูลความต้องการผ่านกองทุนที่ไม่ได้อยู่ใน COT ของเรา


ข้อจำกัด: ต้องใช้เวลาที่เผยแพร่; AUM เพิ่มอาจเกิดจากราคาทองขึ้น ไม่ใช่เงินไหลเข้า


### R16 — SPDR Gold Shares: historical data

[เปิดต้นทาง](https://www.spdrgoldshares.com/usa/gld/)

ตรวจได้ถึงระดับ: PRIMARY_FUND_PAGE


พบอะไร: มี historical archive และทองที่กองทุนถือ; trade-date และ settlement-date มีความต่าง


เกี่ยวกับเรา: เริ่มตรวจ holdings รายกอง เช่น GLD ก่อนขยายหลายกอง


ข้อจำกัด: GLD กองเดียวไม่เท่ากับความต้องการทั้งโลก และเวลาปิด benchmark ไม่เท่ากับ feed ของเรา


### R17 — CFTC: Disaggregated COT explanatory notes

[เปิดต้นทาง](https://www.cftc.gov/MarketReports/CommitmentsofTraders/DisaggregatedExplanatoryNotes/index.htm)

ตรวจได้ถึงระดับ: PRIMARY_REGULATOR_DEFINITIONS


พบอะไร: แยก Producer/Merchant/Processor/User, Swap Dealers, Managed Money, Other Reportables


เกี่ยวกับเรา: ช่วยตอบว่าภายใต้ยอด non-commercial รวม ใครถืออะไร และความหนาแน่นของ managed money


ข้อจำกัด: ยังเป็นยอดคงค้างและการจัดกลุ่มคน ไม่ได้บอกทุกธุรกรรมเป็น hedge/speculation; ใช้ report type เดียวกัน


### R18 — SF Fed: US Monetary Policy Event-Study Database

[เปิดต้นทาง](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/)

ตรวจได้ถึงระดับ: PRIMARY_RESEARCH_DATA_PAGE


พบอะไร: มีการเปลี่ยนราคา/อัตราในหน้าต่างแคบรอบ statement/press conference/minutes พร้อมเวลาและโค้ดสร้าง surprise


เกี่ยวกับเรา: ตอบช่องว่าง DFF: แยกส่วนที่ตลาดไม่คาดไว้จากการเปลี่ยนอัตราที่ทราบแล้ว


ข้อจำกัด: derived surprise อาจเป็นงานวิจัยย้อนหลัง/แก้เวอร์ชัน; ต้องตรวจเผยแพร่จริง และ daily Gold ไม่พอวัด intraday effect


### R19 — ALFRED: historical vintages

[เปิดต้นทาง](https://alfred.stlouisfed.org/)

ตรวจได้ถึงระดับ: PRIMARY_DATA_ARCHIVE


พบอะไร: เรียกเวอร์ชันข้อมูลเศรษฐกิจที่มี ณ วันในอดีตได้


เกี่ยวกับเรา: แก้ปัญหา CPI latest-vintage ในโปรเจกต์โดยตรวจความครอบคลุมแต่ละ series


ข้อจำกัด: vintage date อย่างเดียวไม่รับรองเวลาได้รับ feed ระหว่างวัน


### R20 — Caldara/Iacoviello: Geopolitical Risk index and replication

[เปิดต้นทาง](https://www.matteoiacoviello.com/gpr.htm)

ตรวจได้ถึงระดับ: AUTHOR_DATA_AND_REPLICATION_PAGE


พบอะไร: มี monthly และ daily index; daily file อัปเดตรายสัปดาห์และมี archived vintages


เกี่ยวกับเรา: เพิ่มบริบทข่าวความเสี่ยงที่อาจต่างจากความกลัวหุ้นของ VIX


ข้อจำกัด: daily observation ไม่ได้แปลว่ารู้ค่าได้วันนั้น ต้องใช้เวลาปล่อยชุดและระวัง revised/text source effects


### R21 — World Gold Council: official gold reserves

[เปิดต้นทาง](https://www.gold.org/goldhub/data/gold-reserves-by-country)

ตรวจได้ถึงระดับ: PRIMARY_DATA_METHODOLOGY_PAGE


พบอะไร: เปลี่ยนทองสำรองหน่วยตัน รายเดือน/ไตรมาส; เอกสารระบุ monthly data ล่าช้าสองเดือน


เกี่ยวกับเรา: ใช้บริบทอุปสงค์ระยะหลายสัปดาห์/เดือนที่ COT ไม่ครอบคลุม


ข้อจำกัด: ไม่เหมาะใช้เป็นข่าวซื้อรายวัน ต้องไม่ย้อนใส่ข้อมูลที่ตอนนั้นยังไม่ประกาศ


### R22 — Federal Reserve: inflation compensation and premiums

[เปิดต้นทาง](https://www.federalreserve.gov/data/yield-curve-tables/feds200805_1.html)

ตรวจได้ถึงระดับ: PRIMARY_RESEARCH_DATA_NOTES


พบอะไร: breakeven rates มี inflation risk premium และส่วนต่างสภาพคล่องของพันธบัตร


เกี่ยวกับเรา: กำกับการตีความT10YIE/nominal-real decompositionให้เป็น inflation compensation


ข้อจำกัด: ไม่ใช้breakevenเป็นความคาดหมายเงินเฟ้อบริสุทธิ์ และงานประมาณโครงสร้างอาจแก้ย้อนหลัง


[ตารางแหล่งที่ตรวจทั้งหมด](external_source_review.csv)


ตัวเลขทั้งหมดของโปรเจกต์มาจากไฟล์คลีนและเมทริกซ์timingเดิม Externaldatasetsไม่ได้ถูกนำเข้า การคำนวณP01–P03มีrollingOLSเพื่อสร้างตัววัดเชิงสำรวจ ไม่มีการtrain/testforecastmodel ไม่มีค่าfeatureimportanceที่พิสูจน์แล้ว และไม่มี independentresearchaudit รอบนี้ src/quant/features/gold.py ยังเป็นไฟล์ว่างตามขอบเขตเดิม


ทำซ้ำจากrepo root: MPLCONFIGDIR=/private/tmp/quant_matplotlib .venv/bin/python -B reports/figures/2026-11-17_gold_data_research_review/analyze.py แล้ว .venv/bin/python -B reports/figures/2026-11-17_gold_data_research_review/build_report.py; ตรวจหลักฐานด้วยverify.py ข้อมูลinputhash/git/parameterอยู่manifest.json การค้นเว็บเป็นการตรวจเอกสารณวันที่ระบุ ไม่ใช่archivedsnapshotของเว็บทุกหน้า
