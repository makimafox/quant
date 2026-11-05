# ชุดเอกสารภาษาไทย

**UNVERIFIED: ยังยืนยันที่มาข้อมูลไม่ได้ | เวลาพร้อมใช้ NOT TESTABLE | CPI/COT predictive gate FAIL | NOT CLEARED**

- [รายงาน HTML ภาษาไทย](Gold_EDA_Final_Report_TH.html)
- [รายงาน PDF ภาษาไทย](Gold_EDA_Final_Report_TH.pdf)
- [รายงาน Markdown สำหรับแก้ไขข้อความ](Gold_EDA_Final_Report_TH.md)
- [โน้ตบุ๊กภาษาไทย](Gold_EDA_Final_TH.ipynb)
- [สรุปผู้บริหาร](EDA_Executive_Summary_TH.md)
- [เอกสารส่งต่องานพยากรณ์](Forecasting_Handover_TH.md)
- [ข้อค้นพบและข้อเสนอแนะ](EDA_Findings_and_Recommendations_TH.md)
- [สรุป audit ภาษาไทย](Independent_EDA_Audit_Summary_TH.md)

แปลจากฉบับอังกฤษที่แก้ไขตาม audit แล้ว ไม่วิเคราะห์ใหม่ ไม่ฝึกแบบจำลอง และไม่กำหนดเป้าหมายหรือระยะพยากรณ์แทนทีม รูป 24 รูปเป็นไฟล์เดียวกับต้นฉบับที่ตรวจสอบแล้ว จึงคงป้ายแกนภาษาอังกฤษพร้อมชื่อและคำอธิบายไทย ตาราง 20 ตารางแปลข้อความแต่รักษาตัวเลข ชื่อฟิลด์ และรหัสอนุกรม CSV พจนานุกรม/คุณภาพ/หลักฐานที่แนบยังคงโครงสร้างเทคนิคภาษาอังกฤษเพื่อใช้อ้างอิงโดยตรง

PDF ฝังฟอนต์ Leelawadee UI และใช้ HarfBuzz จัดรูปอักษร พร้อม PyThaiNLP ตัดคำ ส่วน HTML ให้เบราว์เซอร์จัดรูปอักษรไทย สรุป audit ภาษาไทยไม่ใช่คำแปลทุกแถวของรายงานตรวจสอบฉบับเต็ม ซึ่งยังอยู่ในฉบับอังกฤษก่อนหน้า

รันจากรากโครงการ:

```powershell
.venv/Scripts/python.exe -B EDA/Final_Report/Thai/execute_thai.py
```

สคริปต์เขียนเฉพาะ Thai/ และตรวจแฮชฉบับอังกฤษ/ไฟล์ก่อนหน้า Thai_Translation_Verification.json ระบุผลตรวจหลังรัน ส่วนการตรวจภาพ PDF ต้องทำหลังเรนเดอร์ฉบับล่าสุดเสมอ ผลยังไม่รับรองความพร้อมพยากรณ์ ไม่ใช่ชุดข้อมูล leakage-free
