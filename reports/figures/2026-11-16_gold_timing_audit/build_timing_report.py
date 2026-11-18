"""Render the timing audit as a standalone Thai HTML report with saved evidence."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from datetime import datetime,timezone
import hashlib,html,json,re
import pandas as pd
from dateutil.parser import parse

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
summary=json.loads((OUT/'summary.json').read_text())
contracts=pd.read_csv(OUT/'feature_timing_contracts_54.csv')
comparison=pd.read_csv(OUT/'timing_sensitivity_same_sample.csv')
cpi=pd.read_csv(OUT/'cpi_release_calendar.csv')
cot=pd.read_csv(OUT/'cot_release_calendar_with_evidence.csv')
join=pd.read_csv(OUT/'source_asof_join_audit.csv')
inventory=json.loads((OUT/'timestamp_inventory.json').read_text())
parts=[];md=[]
def h(t,n=2):md.append('#'*n+' '+t);parts.append(f'<h{n}>{html.escape(t)}</h{n}>')
def p(t,style=''):md.append(t);parts.append(f'<p class="{style}">'+html.escape(t)+'</p>')
def t(headers,rows):
    def esc(x):return str(x).replace('|',' / ').replace('\n',' ')
    md.append('| '+' | '.join(map(esc,headers))+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+'\n'.join('| '+' | '.join(map(esc,row))+' |' for row in rows))
    parts.append('<div class="table-wrap"><table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>')
def link(label,path):md.append(f'[{label}]({path})');parts.append(f'<p><a href="{html.escape(path)}">{html.escape(label)}</a></p>')

h('ตรวจวันและเวลาของฟีเจอร์ทองทั้ง 54 ตัว',1)
p('ตรวจจากไฟล์คลีน 26 ก.ย.2016–24 ก.ย.2026 และเอกสารต้นทางที่เข้าถึงระหว่าง 16–17 พ.ย.2026', 'muted')
p('ผลตรวจ: รอบก่อนใช้การหน่วงแบบสมมติ ยังไม่ได้จับเวลาจริงครบทุกตัว รอบนี้ยืนยัน CPI จากหน้าประกาศครบ118เดือน เพิ่มข้อยกเว้น COT37รายงาน และคำนวณความไวของ54ฟีเจอร์ใหม่แล้ว อย่างไรก็ตามยังรับรองเวลาปิดทองและเวลาที่ผู้ให้บริการส่งข้อมูลย้อนหลังไม่ได้ จึงยังไม่มีชุด54ฟีเจอร์ที่ยืนยันว่าใช้ทำนายย้อนหลังโดยปราศจากข้อมูลอนาคตได้', 'notice')

h('1. ตรวจพบอะไรที่ต้องแก้จากรายงานก่อน')
t(['ประเด็น','หลักฐานที่ตรวจพบ','ผลต่อการใช้ฟีเจอร์'],[
 ['CPI ใช้วันที่20ของเดือนถัดไปตายตัวไม่ได้','CPIก.ย.2025 ประกาศจริง24ต.ค.2025 เวลา08:30นิวยอร์ก','กติกาเดิมเลือกข้อมูลนี้ก่อนประกาศใน4รอบทอง:20–23ต.ค.2025'],
 ['COT เลื่อน7หรือ10วันยังไม่ครอบคลุมช่วงหยุดประกาศ','รายงาน30ก.ย.2025 ถูกเลื่อนเป็น19พ.ย.2025; ปี2023มีประกาศระบุวันออกจริง7รายงาน','กติกาเดิมเลือกข้อมูลก่อนวันที่ในหลักฐาน/ตารางที่พบ125แถว เมื่อสมมติทองปิดวันเดียวกับป้ายวันที่เวลา17:00นิวยอร์ก'],
 ['วัน DFF เปลี่ยนไม่ใช่วันประกาศ Fed','Fedประกาศลดฉุกเฉิน3มี.ค.2020 เวลา10:00EST แต่DFFเปลี่ยนวันที่4มี.ค.','ห้ามใช้DFFstepเป็นชื่อเหตุการณ์FOMCหรือเรียกการเปลี่ยนนั้นว่าเหนือคาด'],
 ['เวลาของแท่งราคาในไฟล์เป็นป้ายวัน','ทอง2,580แถวอยู่00:00นิวยอร์ก อีก1แถว01:00; ไม่มีtime_close/complete','11:00หรือ12:00ไทยในsource_timestamp_th ไม่ได้บอกว่าราคาปิดพร้อมใช้เวลานั้น'],
 ['เวลาเก็บไฟล์ไม่ใช่เวลาที่ตลาดเห็นข้อมูล','แต่ละแหล่งมีingested_atค่าเดียวครอบคลุมประวัติหลายปี','ใช้ยืนยันการดึงไฟล์รอบนี้ได้ แต่ย้อนบอกเวลาเผยแพร่ในปี2016ไม่ได้'],
 ['ฉบับตัวเลขสำคัญพอๆกับเวลาประกาศ','BLSเตือนว่าเลขในประกาศเก่าอาจถูกแก้ในภายหลัง; CFTCมีประกาศแก้รายงานบางกรณีรวมถึงทอง26มี.ค.2019','ยืนยันวันประกาศได้แล้วก็ยังต้องหาค่าเวอร์ชันที่ผู้ใช้รู้จริงวันนั้น']])
link('หลักฐาน CPI ก.ย.2025: BLS','https://www.bls.gov/news.release/archives/cpi_10242025.htm')
link('ตาราง COT ที่ปรับปรุงสำหรับช่วงหยุดประกาศ2025: CFTC','https://www.cftc.gov/PressRoom/PressReleases/9147-25')
link('ประกาศระบุวันออกจริงช่วง ION ปี2023และข้อยกเว้นอื่น: CFTC','https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalSpecialAnnouncements/index.htm')

h('2. กติกาเวลาที่ควรใช้กับการคาดทองรายวัน')
p('ต้องกำหนดก่อนว่าจะตัดสินใจเมื่อไร เช่น หลังแท่งทองปิดแล้ว5นาที จากนั้นเลือกเฉพาะข้อมูลที่เผยแพร่และรับเข้าระบบเสร็จแล้ว ณ เวลานั้น ค่าปัจจุบันของตัวแปรหนึ่งอาจใช้ได้ แต่ของอีกตัวต้องใช้รอบก่อนหน้า จึงไม่ควรสั่งshift(1)เหมือนกันทั้งตาราง')
p('กติกาที่ต้องการ: เวลาพร้อมใช้ฟีเจอร์ = เวลาที่ช้าที่สุดของข้อมูลทุกชิ้นที่สูตรนั้นต้องใช้ + เวลาประมวลผล; เลือกข้อมูลย้อนหลังจากจุดตัดสินใจเท่านั้น ถ้ายังไม่รู้เวลาพร้อมใช้ให้ระบุไม่ทราบ การบวก5นาทีในรายงานนี้เป็นสมมติฐานเวลารับข้อมูล ไม่ใช่เวลารับจริงที่วัดได้')
p('ในฟีเจอร์จากราคาทอง เช่น momentum/ATR/high-low ต้องรอแท่งที่ใช้คำนวณปิดครบก่อน หากจะทำนายก่อนปิดแท่ง ต้องถอยไปใช้แท่งก่อนหน้า ห้ามใช้high/low/closeสุดท้ายของวันที่ยังไม่จบ')

h('3. เวลานิวยอร์กแปลงเป็นเวลาไทย ต้องเปลี่ยนตามวันจริง')
t(['เหตุการณ์หรือเวลาอ้างอิง','นิวยอร์ก','ไทยช่วงสหรัฐใช้เวลาออมแสง','ไทยช่วงเวลามาตรฐาน','สถานะ'],[
 ['CPI','08:30','19:30วันเดียวกัน','20:30วันเดียวกัน','ตรวจหัวประกาศ118รายเดือนแล้ว'],
 ['EFFR/DFF','ประมาณ09:00วันทำการถัดจากวันที่ธุรกรรม','20:00','21:00','ตารางเวลาปกติ; ไม่ได้เก็บfirst_seenรายแถว'],
 ['ตลาดหุ้นสหรัฐปิดปกติ','16:00','03:00วันถัดไป','04:00วันถัดไป','ต้องจัดวันหยุด/ปิดเร็ว;ยังไม่ยืนยันเวลาสรุปราคาYahoo'],
 ['VIXคำนวณสิ้นรอบปกติ','16:15','03:15วันถัดไป','04:15วันถัดไป','ไม่ใช้เวลาชำระราคาฟิวเจอร์สVIXแทนดัชนี'],
 ['H.15 โพสต์ปกติ','16:15วันทำการ','03:15วันถัดไป','04:15วันถัดไป','ยังไม่มีหลักฐานmappingทุกวันอ้างอิงไปวันโพสต์ย้อนหลัง'],
 ['COT','15:30ในวันเผยแพร่','02:30วันถัดไป','03:30วันถัดไป','วันปกติศุกร์ แต่ต้องใช้ข้อยกเว้นรายครั้ง'],
 ['ทองหากใช้สมมติฐาน17:00NY','17:00','04:00วันถัดไป','05:00วันถัดไป','เวลาปิดของfeedในไฟล์นี้ยังไม่ยืนยัน']])
p('โค้ดใช้ America/New_York แปลงเป็น UTC และ Asia/Bangkok ตามวันที่จริง ไม่ใช้การบวก11หรือ12ชั่วโมงคงที่ตลอดปี ส่วนปฏิทินวันทำการ Fed ที่ใช้ในรอบนี้เป็นตัวแทนพร้อมวันไว้ทุกข์สองวัน ยังไม่ใช่บัญชีการเผยแพร่ย้อนหลังที่ตรวจครบทุกวัน')

h('4. สถานะแหล่งข้อมูลแต่ละชนิด')
t(['แหล่ง','ยืนยันได้แล้ว','ยังขาดอะไร','ใช้ในผลรอบนี้อย่างไร'],[
 ['ทอง/เงิน','ลำดับแถวและป้ายเวลาในไฟล์;นิยามTradingViewแยกเวลาเปิดกับปิดแท่ง','provider identityย้อนหลัง, bar_endจริง, complete, first_seen','ทดสอบสมมติฐานปิดวันเดียวกับป้าย17:00เทียบวันซื้อขายทองถัดไป17:00'],
 ['S&P500','ตารางปิดปกติของตลาดหุ้น','เวลาราคาindexถูกสรุปในYahooจริงแต่ละวันและรายการปิดเร็วทั้งช่วง','ใช้16:00เป็นตัวแทน;ไม่อ้างเป็นเวลารับข้อมูลย้อนหลัง'],
 ['VIX','เวลาคำนวณดัชนีถึง16:15โดยปกติ','เวลาสรุปและรับYahooย้อนหลัง','ใช้16:15เป็นตัวแทน;เทียบการรับช้าขึ้น'],
 ['DXY','เป็นYahoo DX-Y.NYB indexตามคอลัมน์','เวลาปิดindexชุดนี้และfirst_seenจริง','ใช้23:59เป็นสมมติฐานปลายวัน;ไม่ยืมsettlementของICE futuresมาใส่'],
 ['DFF','NYFedเผยแพร่ค่าเมื่อวานประมาณ09:00วันทำการ','mappingFREDวันเสาร์อาทิตย์,วันหยุด,ค่าที่แก้และเวลารับจริง','ใช้เฉพาะวันธุรกรรมที่เข้าเกณฑ์วันทำการแล้วรอวันทำการถัดไป;ไม่สร้างข่าวใหม่จากค่าซ้ำวันหยุด'],
 ['DFII10','เวลาโพสต์H.15ปกติ16:15;หน้าโพสต์13พ.ย.2026แสดงค่าล่าสุด12พ.ย.','mappingวันอ้างอิง/วันโพสต์ย้อนหลังครบทั้งชุด และFRED receipt/vintages','รอบนี้ใช้วันทำการถัดไปเป็นสมมติฐาน;ยังไม่ถือว่ายืนยันทุกวัน'],
 ['CPI','วันอ้างอิง118เดือนจับคู่หน้าประกาศและ08:30ครบ','ค่าCPIฉบับที่รู้จริงในแต่ละวันและเวลารับผ่านFRED','แทนวันที่20สมมติด้วยวันประกาศจริง;เดือนต.ค.2025ไม่มีประกาศไม่สร้างแถวใหม่'],
 ['Gold COT','522ป้ายรายงาน;ข้อยกเว้นที่ระบุในแหล่ง37รายงาน;7วันออกจริงปี2023','release logทุกสัปดาห์ทั้ง10ปี เวลารับจริงและประวัติเวอร์ชัน','ใช้กฎปกติร่วมข้อยกเว้น แยกวันออกจริงจากตารางที่ประกาศว่าจะออก']])
link('CFTCระบุว่าไม่มีรายการวันเผยแพร่ย้อนหลังครบทั้งหมด','https://www.cftc.gov/MarketReports/CommitmentsofTraders/index.htm')

h('5. ตัวอย่างที่ตรวจวันเวลาได้ชัด')
t(['ข้อมูล','วันอ้างอิง','วันเวลาข่าว/เผยแพร่','สิ่งที่ต้องแก้'],[
 ['CPI','ก.ย.2025','24ต.ค.2025 08:30NY =19:30ไทย','ห้ามใช้ก่อนเวลานี้;กฎเดิมเริ่ม20ต.ค.จึงเร็วไป'],
 ['COT','30ก.ย.2025','ตารางล่าสุดระบุ19พ.ย.2025;15:30NYตามเวลาปกติ =20พ.ย.03:30ไทย','ห้ามนำรายงานนี้มาใช้ตั้งแต่7ต.ค.ตามกฎ+7วัน'],
 ['COT','31ม.ค.2023','CFTCระบุว่าออก24ก.พ.2023;เวลารับรายแถวยังไม่ทราบ','บวก7หรือ10วันไม่พอ ต้องใช้วันเผยแพร่ที่ล่าช้า'],
 ['Fedลดฉุกเฉิน','ข่าว3มี.ค.2020','10:00EST =22:00ไทย;DFFใหม่อยู่ป้าย4มี.ค.','ข่าวกับการเปลี่ยนDFFต่างวัน และDFFมีความล่าช้าเผยแพร่ของตัวเอง'],
 ['Fedลดฉุกเฉิน','ข่าว15มี.ค.2020','วันอาทิตย์17:00EDT =16มี.ค.04:00ไทย','เวลาข่าวไม่ได้เป็น14:00หรือวันทำการเสมอ'],
 ['Fedขึ้นดอกเบี้ย','ข่าว19ธ.ค.2018','14:00EST =20ธ.ค.02:00ไทย;DFFเปลี่ยนป้าย20ธ.ค.','ใช้ข่าวจริงสำหรับevent clock;ใช้DFFสำหรับภาวะอัตราที่เกิดขึ้นจริง']])
link('Fed 3มี.ค.2020 เวลา10:00EST','https://www.federalreserve.gov/newsevents/pressreleases/monetary20200303a.htm')
link('Fed 15มี.ค.2020 เวลา17:00EDT','https://www.federalreserve.gov/newsevents/pressreleases/monetary20200315a.htm')
link('Fed 19ธ.ค.2018 เวลา14:00EST','https://www.federalreserve.gov/newsevents/pressreleases/monetary20181219a.htm')

h('6. คำนวณใหม่แล้วข้อสรุปเปลี่ยนแค่ไหน')
p('เปรียบเทียบบนแถวที่ทั้งวิธีเดิมและวิธีใหม่มีค่าพร้อมกัน เพื่อไม่ให้ความต่างเกิดจากการเปลี่ยนกลุ่มวันอย่างเดียว ตัวเลขด้านล่างคือcorrelationกับผลทอง20รอบถัดไป ไม่ใช่คะแนนทำนาย')
names={'gold_silver_correlation60':'ความสัมพันธ์ทอง–เงินย้อนหลัง60รอบ','expost_real_policy':'DFFหักเงินเฟ้อรายปีล่าสุด','cpi_acceleration3m':'เงินเฟ้อเร่งใน3เดือน','cot_net_change4w':'สถานะสุทธิCOTเปลี่ยน4รายงาน','cot_crowding_percentile3y':'ความหนาแน่นสถานะเทียบ3ปี','real_yield_change5':'พันธบัตรจริงเปลี่ยน5ค่าที่สังเกตได้'}
primary=comparison[comparison.scenario.eq('calendar_same_label_gold17')&comparison.horizon.eq(20)].set_index('feature')
rows=[]
for key,label in names.items():
    x=primary.loc[key];rows.append([label,int(x.n_shared),f'{x.old_r_shared:+.4f}',f'{x.new_r_shared:+.4f}',int(x.changed_value_rows)])
t(['ฟีเจอร์','คู่ที่ใช้เทียบ','กฎเวลาเดิม','กฎปฏิทินใหม่ภายใต้สมมติฐานทอง17:00','แถวค่าฟีเจอร์เปลี่ยน'],rows)
p('บางความสัมพันธ์ยังอยู่ใกล้เดิม เช่น corrทอง–เงิน60 และDFFหักเงินเฟ้อ แต่บางตัวอ่อนลง เช่นCOTเปลี่ยน4รายงานได้ใกล้ศูนย์ในสมมติฐานหลัก ถ้าเปลี่ยนทองไปปิดวันซื้อขายถัดจากป้าย ค่านี้เปลี่ยนเป็นประมาณ−0.0117 จึงยังไม่ควรจัดอันดับว่าเป็นฟีเจอร์สำคัญต่อทิศทาง')
p('การเปรียบเทียบปฏิทินหลักเปลี่ยนทั้งความสดและเวลาจับคู่ จึงทำอีกชุดที่คงกฎหน่วงเดิมแล้วบังคับเฉพาะไม่ให้เร็วกว่าวันเผยแพร่ที่พบ: COTเปลี่ยน4รายงานได้ประมาณ+0.0189→+0.0191 และความหนาแน่น+0.1203→+0.1254 ความสัมพันธ์อาจเปลี่ยนไม่มาก แต่การเลือกข้อมูลก่อนประกาศยังเป็นข้อผิดพลาดที่ต้องแก้')
p('ฟีเจอร์จากทองเอง17ตัวต้องรอแท่งปิด หากเวลารับแท่งช้ากว่าจุดตัดสินใจ ฟีเจอร์เหล่านี้ก็ต้องถอยไปหนึ่งแท่ง การที่ค่าATR/แนวโน้มดูสมเหตุผลจึงไม่ยืนยันว่ารู้ค่านั้นได้ก่อนปิดแท่ง')
link('ผลเทียบทั้งหมด54ฟีเจอร์×3ระยะ×4เงื่อนไขเวลา','timing_sensitivity_same_sample.csv')

h('7. สรุปสถานะทั้ง54ฟีเจอร์รายตัว')
p('17ตัวใช้ทองเป็นข้อมูลต้นทางอย่างเดียว ตรวจได้ว่าคำนวณจากปัจจุบันและอดีต แต่ยังไม่ทราบเวลาปิด/รับแท่งจริง อีก37ตัวต้องเพิ่มหลักฐานจากตลาดอื่นหรือข้อมูลเศรษฐกิจ ทุกตัวจึงยังมีสถานะเวลาในอดีตไม่ยืนยัน ไม่ควรใช้คำว่าจับเวลาจริงครบแล้ว')
rules={
 'trend':'หลังแท่งทองล่าสุดที่ใช้ในสูตรปิดครบและรับเข้าแล้ว',
 'risk':'หลังแท่งทองล่าสุดปิดครบ โดยhigh/low/closeไม่ใช้ระหว่างวัน',
 'cross_market':'หลังข้อมูลทุกตลาดที่ใช้ปิด/สรุปครบ;ใช้แถวล่าสุดที่พร้อมก่อนเวลาตัดสินใจ',
 'rates':'หลังประกาศข้อมูลอัตรารายแถวนั้นจริง;DFFไม่ใช้แทนFOMC',
 'inflation':'หลังเวลาในหน้าประกาศCPI และหลังค่าอัตราที่ใช้ร่วมกันพร้อม',
 'cot':'หลังรายงานล่าสุดเผยแพร่จริงรวมข้อยกเว้น และรู้เวอร์ชันข้อมูลที่ใช้',
 'interaction':'รอข้อมูลส่วนประกอบที่มาช้าที่สุดก่อนคำนวณ'}
for family,title in [('trend','แนวโน้ม8ตัว'),('risk','ความเสี่ยง8ตัว'),('cross_market','ตลาดอื่น8ตัว'),('rates','ดอกเบี้ย8ตัว'),('inflation','เงินเฟ้อ4ตัว'),('cot','COT12ตัว'),('interaction','ปัจจัยร่วม6ตัว')]:
 h(title,3);rows=[]
 for x in contracts[contracts.family.eq(family)].itertuples():
  rule=rules[family]
  if x.name=='risk_adjusted_momentum20':rule=rules['trend']
  rows.append([x.id+' '+x.name,x.label_th,x.dependencies,rule,'ยังไม่ยืนยันเวลาย้อนหลัง'])
 t(['รหัส/ชื่อฟีเจอร์','ความหมาย','ข้อมูลที่ต้องรอ','เริ่มใช้ได้เมื่อไร','สถานะ'],rows)
link('ตารางข้อกำหนดเวลาและหลักฐานที่ขาดครบ54ตัว','feature_timing_contracts_54.csv')

h('8. ผลตรวจที่ทำแล้วและสิ่งที่ยังสรุปไม่ได้')
p('ตรวจหน้าประกาศCPIและเวลา08:30ครบ118เดือน เทียบวันในหัวประกาศกับวันที่ในชื่อไฟล์ตรงกัน; ตรวจCOT522รายงานและข้อยกเว้นที่พบ37รายงาน; ตรวจ3ตัวอย่างFOMCกับDFF; ตรวจ54สูตรและวันเวลาข้อมูลที่จับคู่ในชุดสมมติฐานใหม่ ไม่มีแถวใดเลือกเวลาavailable_proxyหลังdecision_proxyตามกฎที่ประกาศไว้')
p('คำว่าproxyหมายถึงเวลาอ้างอิงสมมติที่ระบุไว้ การตรวจไม่พบแถวอนาคตภายใต้proxyจึงไม่ได้พิสูจน์ว่าไม่มีข้อมูลอนาคตในโลกจริง ยังต้องยืนยันbar_endของทอง/เงิน เวลาสรุปYahoo วันเวลาของFREDรายแถว เวอร์ชันCPI และrelease/receipt logCOTที่ครบถ้วน')
p('ข้อค้นพบCOT125แถวหมายถึงขัดกับวันในหลักฐาน/ตารางที่พบ ภายใต้จุดตัดสินใจทองสมมติ17:05 ไม่ได้ยืนยันเวลาที่feedส่งจริงทุกแถว โดยปี2019/2025บางรายการเป็นกำหนดการประกาศว่าจะออก ส่วนปี2023มีวันออกจริงที่CFTCระบุไว้')
p('งานนี้ยังไม่ได้ฝึกโมเดลหรือเขียนฟังก์ชันลงgold.py; ไม่ได้เปลี่ยนCSVคลีน/ฐานข้อมูล ชุดคำนวณใหม่ใช้สำหรับตรวจเวลาและความไวของข้อค้นพบเดิม รายงานเวลาฉบับนี้ใช้กำกับการอ่านสมมติฐานเวลาในรายงาน54ฟีเจอร์ฉบับก่อน')
link('ปฏิทินCPI118เดือนพร้อมเวลาUTC/ไทยและลิงก์ต้นทาง','cpi_release_calendar.csv')
link('ปฏิทินCOT522รายงานพร้อมระดับหลักฐาน','cot_release_calendar_with_evidence.csv')
link('รายการแถวที่กฎเดิมเลือกก่อนวันที่เผยแพร่ที่ค้นพบ','old_selections_before_discovered_release.csv')
link('บันทึกการจับคู่เวลาและอายุข้อมูลรายแถว','source_asof_join_audit.csv')
link('แหล่งข้อมูลและข้อจำกัดรายแหล่ง','source_evidence.json')
link('สคริปต์ทำซ้ำ','audit_timing.py')

style='''body{margin:0;background:#f1f5f7;color:#243747;font:16px/1.85 Tahoma,Thonburi,sans-serif}main{max-width:1200px;margin:auto;padding:28px;background:#fff}h1{font-size:28px}h2{margin-top:36px;color:#795820;border-bottom:2px solid #eadfc6}h3{color:#176977}.notice{padding:16px;background:#fff5de;border-left:5px solid #b68a31}.muted{color:#60707b}a{color:#176977}.table-wrap{overflow:auto;margin:18px 0}table{width:100%;border-collapse:collapse;font-size:14px}th,td{border:1px solid #d9e2e7;padding:10px;text-align:left;vertical-align:top}th{background:#edf3f5}td:first-child{min-width:130px}@media(max-width:700px){main{padding:14px}h1{font-size:23px}td{min-width:100px}}'''
page='<!doctype html><html lang="th"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ตรวจวันเวลาฟีเจอร์ทอง54ตัว</title><style>'+style+'</style><main>'+''.join(parts)+'</main></html>'
(OUT/'Gold_Feature_Timing_Audit_TH.html').write_text(page)
(OUT/'Gold_Feature_Timing_Audit_TH.md').write_text('\n\n'.join(md)+'\n')

# Verification is an arithmetic/data-integrity check, not an independent research audit.
clockdata=json.loads((OUT/'cpi_release_clock_evidence.json').read_text())
for x in clockdata:
 text=re.split(r'\bUSDL\b',x['release_clock_evidence'])[0]
 text=re.sub(r'^.*?\((?:ET|EST|EDT)\)\s*','',text)
 assert parse(text,fuzzy=True).date().isoformat()==x['release_date'],x
assert len(clockdata)==118 and len({x['reference_month'] for x in clockdata})==118
assert len(contracts)==54 and contracts.name.nunique()==54
assert len(comparison)==54*3*4
have=join.available_proxy_utc.notna()
assert (pd.to_datetime(join.loc[have,'available_proxy_utc'],utc=True)<=pd.to_datetime(join.loc[have,'decision_proxy_utc'],utc=True)).all()
assert (cot[pd.to_datetime(cot.reference_date).eq(pd.Timestamp('2023-01-31'))].release_date=='2023-02-24').all()
assert (cpi[cpi.reference_month.eq('2025-09-01')].release_date=='2025-10-24').all()
for n in range(1,55):assert f'G{n:02d} ' in page
manifest=json.loads((OUT/'manifest.json').read_text())
for x in manifest['inputs']:assert hashlib.sha256((ROOT/x['path']).read_bytes()).hexdigest()==x['sha256']
checks={'checked_utc':datetime.now(timezone.utc).isoformat(),'CPI_headers_date_match':118,'contracts':54,
        'comparison_records':len(comparison),'asof_proxy_future_rows':0,'gold_py_bytes':(ROOT/'src/quant/features/gold.py').stat().st_size,
        'status':'EXECUTED_INTEGRITY_CHECKS_ONLY_NOT_INDEPENDENT_AUDIT'}
(OUT/'verification.json').write_text(json.dumps(checks,indent=2))
manifest['outputs']=[{'path':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size} for p in sorted(OUT.iterdir()) if p.is_file() and p.suffix!='.zip' and p.name!='manifest.json']
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
with ZipFile(OUT/'Gold_Feature_Timing_Audit_TH.zip','w',compression=ZIP_DEFLATED) as z:
 for pth in sorted(OUT.iterdir()):
  if pth.is_file() and pth.suffix!='.zip':z.write(pth,pth.name)
with ZipFile(OUT/'Gold_Feature_Timing_Audit_TH.zip') as z:assert z.testzip() is None
print(json.dumps(checks,ensure_ascii=False))
print('Report:',OUT/'Gold_Feature_Timing_Audit_TH.html')
