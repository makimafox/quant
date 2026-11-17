"""Write evidence-linked Thai review; external sources are ideas, not empirical inputs."""
from pathlib import Path
import base64,html,json,hashlib
from zipfile import ZipFile,ZIP_DEFLATED
import pandas as pd
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
facts=json.loads((OUT/'facts.json').read_text());inv=pd.read_csv(OUT/'actual_data_inventory.csv');samples=pd.read_csv(OUT/'actual_rows_first_last.csv')
cat=pd.read_csv(OUT/'project_only_prototype_catalog.csv');screen=pd.read_csv(OUT/'prototype_descriptive_forward_screen.csv',dtype={'period':str})
sources=[
('R01','Chicago Fed: What Drives Gold Prices? (2021)','https://www.chicagofed.org/publications/chicago-fed-letter/2021/464','PRIMARY_RESEARCH_FULL_PAGE','วิเคราะห์ความคาดหวังเงินเฟ้อ ผลตอบแทนจริง และความกังวล ใช้หลายความถี่','สนับสนุนว่าต้องแยก CPI ที่เกิดแล้วออกจากเงินเฟ้อที่ตลาดคาด และให้ความสัมพันธ์เปลี่ยนตามช่วง','ไม่มีผลทดสอบโมเดลของเรา; ความสัมพันธ์ในงานไม่ใช่สาเหตุที่ยืนยันแล้ว'),
('R02','Forecasting gold price using machine learning methodologies (2023)','https://doi.org/10.1016/j.chaos.2023.114079','PUBLISHER_ABSTRACT_ONLY_FULLTEXT403','ใช้ตลาดหุ้นหลายประเทศ VIX สินค้าโภคภัณฑ์ พันธบัตร และค่าหน่วงย้อนหลัง','เทียบกับ G17–G32 ของเรา: มีหลายหมวดแล้ว ควรตรวจเวลาและข้อมูลเพิ่มจริงก่อนเพิ่มหุ้นทุกประเทศ','อ่านบทคัดย่อ/ส่วนสรุปผู้พิมพ์ที่ค้นพบ; full page403 ไม่ได้ตรวจ protocol หรือทำซ้ำคะแนน'),
('R03','The asymmetric volatility in the gold market revisited (2017)','https://doi.org/10.1016/j.econlet.2016.11.027','PUBLISHER_ABSTRACT_AND_METHOD_EXCERPT','ใช้ intraday gold futures และแยกความแปรปรวนขาขึ้น/ขาลงใน rolling HAR','G09–G13 มีแนวคิดใกล้เคียง แต่ daily close-to-close ของเราไม่เท่ากับ realized intraday variance','ไม่ยืมผลกำไรหรือผลทดสอบมาอ้างกับ XAUUSD; ไม่ได้ทำซ้ำงาน'),
('R04','Microsoft Qlib: Alpha158 source code','https://github.com/microsoft/qlib/blob/main/qlib/contrib/data/loader.py','PRIMARY_CODE_INSPECTED','มีสัดส่วนแท่งราคา แนวโน้ม rolling R² และค่าที่เหลือจากเส้นแนวโน้ม','ใช้ตรวจแนวคิด P10–P12 และการปรับสเกล ราคา/OHLC ของเราพอคำนวณบางส่วน','เป็นโครงงานข้อมูลหุ้น ไม่ใช่หลักฐานว่าทุกสูตรใช้กับทองได้; ไม่คัดลอก volume/VWAP ที่ไม่มีความหมายตรง'),
('R05','Microsoft Qlib: data and fit-period documentation','https://github.com/microsoft/qlib/blob/main/docs/component/data.rst','PRIMARY_DOCUMENTATION','แยกช่วง fit preprocessing และนิยาม label ตามเวลาที่ซื้อขายได้','ใช้เป็นแนวทางแยกเวลารู้ข้อมูลกับเป้าหมายจริงก่อนเลือกฟีเจอร์','label ซื้อขายหุ้นจีนของ Qlib ใช้แทนแท่ง XAUUSD ของเราไม่ได้'),
('R06','Gold Price Prediction Project: Random Forest GLD example','https://github.com/jigyasaG18/Gold-Price-Prediction-Project-using-Machine-Learning/blob/main/README.md','AUTHOR_README_CODE_INSPECTED_NOT_EXECUTED','ใช้ SPX/USO/SLV/EURUSD แถวเดียวกันประมาณ GLD และ train_test_split โดยไม่กำหนด shuffle=False รายงาน R² ราว0.989','ใช้เป็นตัวอย่างว่าคะแนนสูงต้องถามว่าวัดอะไร: GLD ETF หรือทอง spot, ราคาเวลาเดียวกันหรือราคาอนาคต','target ไม่ได้เลื่อนไปอนาคตในโค้ดที่แสดง และสุ่มปะปนเวลา จึงเทียบกับการพยากรณ์อนาคตของเราไม่ได้'),
('R07','scikit-learn train_test_split documentation','https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html','PRIMARY_API_DOCUMENTATION','ค่าเริ่มต้น shuffle=True','ช่วยยืนยันวิธีแบ่งข้อมูลในตัวอย่าง GitHub','เอกสาร API ไม่ใช่บททดสอบการพยากรณ์ทอง'),
('R08','Hugging Face: historical-gold-prices','https://huggingface.co/datasets/ismailtasdelen/historical-gold-prices','DATASET_CARD_AND_VIEWER_INSPECTED','การ์ดผสมประวัติ annual/monthly กับ Yahoo GC=F daily futures; viewer มี annual_derived ซ้ำข้ามเดือน','เป็นบทเรียนเรื่องหน่วย ความถี่ และ futures/spot; รายการ indicator หลายตัวคำนวณจากข้อมูลเราได้อยู่แล้ว','ไม่ใช่ข้อมูล XAUUSD ของโปรเจกต์ ไม่ได้นำมาใช้หรือถือข้อมูลปี1833เป็น daily history; ไม่ได้ตรวจไฟล์ทั้งชุด'),
('R09','Hugging Face: FinGPT/fingpt-headline','https://huggingface.co/datasets/FinGPT/fingpt-headline','DATASET_CARD_AND_VIEWER_INSPECTED','viewer มี input/instruction/output สำหรับจำแนกพาดหัว รวมถึงข่าวว่าทองขึ้นหรือลงไปแล้ว','ใช้แนวคิดแยกข่าวรายงานอดีตจากข่าวมองอนาคต หากภายหลังเรามีข่าวที่เก็บเวลาจริง','ไม่ใช่ target ผลตอบแทนทองในอนาคต; schema ที่เห็นไม่มีเวลาข่าวพร้อม join จึงไม่ได้เอามาเติมแถวราคาทอง'),
('R10','FinGPT Sentiment Analysis v3 methodology README','https://github.com/AI4Finance-Foundation/FinGPT/blob/master/fingpt/FinGPT_Sentiment_Analysis_v3/README.md','PRIMARY_AUTHOR_DOCUMENTATION','คะแนน sentiment จำแนกภาษา และต้องแยกจากการสูง/ต่ำกว่าคาด','ช่วยออกแบบข้อมูลข่าวให้ตอบเรื่อง event/expectations ไม่ใช่เพียงบวก/ลบของภาษา','คะแนน F1 จำแนกข้อความไม่ใช่ความแม่นยำทำนายทอง'),
('R11','FRED T10YIE','https://fred.stlouisfed.org/series/T10YIE','PRIMARY_SERIES_METADATA','อัตรา breakeven inflation10ปี รายวัน คำนวณจาก DGS10 และ DFII10','เพิ่มมุมเงินเฟ้อที่สะท้อนในราคาพันธบัตรเพื่อเทียบกับ CPI ที่เกิดแล้ว','มี inflation-risk/liquidity premia และมีข้อมูลซ้ำทางพีชคณิตกับ nominal/real yield; ไม่ใช่ความคาดหวังบริสุทธิ์'),
('R12','FRED DGS2','https://fred.stlouisfed.org/series/DGS2','PRIMARY_SERIES_METADATA','ผลตอบแทนพันธบัตรรัฐบาลสหรัฐอายุ2ปี %ต่อปี รายวัน','ทดลองมุมคาดหมายเส้นทางดอกเบี้ยเพิ่มเติมจาก DFF ที่เกิดจริง','ผลตอบแทน2ปีมีปัจจัยอื่นด้วย ไม่เท่ากับความคาดหวังอัตรา Fed ล้วน'),
('R13','FRED GVZCLS','https://fred.stlouisfed.org/series/GVZCLS','PRIMARY_SERIES_METADATA','Cboe Gold ETF Volatility Index มีค่าปิดรายวัน','มีเป้าหมายตรงกับความเสี่ยงทองมากกว่า VIX หุ้น','เป็นทองผ่าน GLD options และหน่วยดัชนี annualized ไม่ใช่ daily Gold return %'),
('R14','Cboe: GVZ product definition','https://cdn.cboe.com/resources/regulation/circulars/regulatory/RG11-048.pdf','PRIMARY_EXCHANGE_DESCRIPTION','GVZ ประเมินความผันผวนคาดหมาย30วันจาก GLD options ตามวิธี VIX','ตรวจ implied-versus-past volatility โดยปรับหน่วยให้ตรงก่อน','ETF options ไม่ใช่ความผันผวน spot ที่รับประกันว่าจะเกิดจริง'),
('R15','World Gold Council: Gold ETFs holdings and flows','https://www.gold.org/goldhub/data/gold-etfs-holdings-and-flows','PRIMARY_DATA_METHODOLOGY_PAGE','แยกทองที่ถือหน่วยตันกับ flow USD มีอัปเดตรายสัปดาห์/เดือน','เพิ่มข้อมูลความต้องการผ่านกองทุนที่ไม่ได้อยู่ใน COT ของเรา','ต้องใช้เวลาที่เผยแพร่; AUM เพิ่มอาจเกิดจากราคาทองขึ้น ไม่ใช่เงินไหลเข้า'),
('R16','SPDR Gold Shares: historical data','https://www.spdrgoldshares.com/usa/gld/','PRIMARY_FUND_PAGE','มี historical archive และทองที่กองทุนถือ; trade-date และ settlement-date มีความต่าง','เริ่มตรวจ holdings รายกอง เช่น GLD ก่อนขยายหลายกอง','GLD กองเดียวไม่เท่ากับความต้องการทั้งโลก และเวลาปิด benchmark ไม่เท่ากับ feed ของเรา'),
('R17','CFTC: Disaggregated COT explanatory notes','https://www.cftc.gov/MarketReports/CommitmentsofTraders/DisaggregatedExplanatoryNotes/index.htm','PRIMARY_REGULATOR_DEFINITIONS','แยก Producer/Merchant/Processor/User, Swap Dealers, Managed Money, Other Reportables','ช่วยตอบว่าภายใต้ยอด non-commercial รวม ใครถืออะไร และความหนาแน่นของ managed money','ยังเป็นยอดคงค้างและการจัดกลุ่มคน ไม่ได้บอกทุกธุรกรรมเป็น hedge/speculation; ใช้ report type เดียวกัน'),
('R18','SF Fed: US Monetary Policy Event-Study Database','https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/','PRIMARY_RESEARCH_DATA_PAGE','มีการเปลี่ยนราคา/อัตราในหน้าต่างแคบรอบ statement/press conference/minutes พร้อมเวลาและโค้ดสร้าง surprise','ตอบช่องว่าง DFF: แยกส่วนที่ตลาดไม่คาดไว้จากการเปลี่ยนอัตราที่ทราบแล้ว','derived surprise อาจเป็นงานวิจัยย้อนหลัง/แก้เวอร์ชัน; ต้องตรวจเผยแพร่จริง และ daily Gold ไม่พอวัด intraday effect'),
('R19','ALFRED: historical vintages','https://alfred.stlouisfed.org/','PRIMARY_DATA_ARCHIVE','เรียกเวอร์ชันข้อมูลเศรษฐกิจที่มี ณ วันในอดีตได้','แก้ปัญหา CPI latest-vintage ในโปรเจกต์โดยตรวจความครอบคลุมแต่ละ series','vintage date อย่างเดียวไม่รับรองเวลาได้รับ feed ระหว่างวัน'),
('R20','Caldara/Iacoviello: Geopolitical Risk index and replication','https://www.matteoiacoviello.com/gpr.htm','AUTHOR_DATA_AND_REPLICATION_PAGE','มี monthly และ daily index; daily file อัปเดตรายสัปดาห์และมี archived vintages','เพิ่มบริบทข่าวความเสี่ยงที่อาจต่างจากความกลัวหุ้นของ VIX','daily observation ไม่ได้แปลว่ารู้ค่าได้วันนั้น ต้องใช้เวลาปล่อยชุดและระวัง revised/text source effects'),
('R21','World Gold Council: official gold reserves','https://www.gold.org/goldhub/data/gold-reserves-by-country','PRIMARY_DATA_METHODOLOGY_PAGE','เปลี่ยนทองสำรองหน่วยตัน รายเดือน/ไตรมาส; เอกสารระบุ monthly data ล่าช้าสองเดือน','ใช้บริบทอุปสงค์ระยะหลายสัปดาห์/เดือนที่ COT ไม่ครอบคลุม','ไม่เหมาะใช้เป็นข่าวซื้อรายวัน ต้องไม่ย้อนใส่ข้อมูลที่ตอนนั้นยังไม่ประกาศ'),
('R22','Federal Reserve: inflation compensation and premiums','https://www.federalreserve.gov/data/yield-curve-tables/feds200805_1.html','PRIMARY_RESEARCH_DATA_NOTES','breakeven rates มี inflation risk premium และส่วนต่างสภาพคล่องของพันธบัตร','กำกับการตีความT10YIE/nominal-real decompositionให้เป็น inflation compensation','ไม่ใช้breakevenเป็นความคาดหมายเงินเฟ้อบริสุทธิ์ และงานประมาณโครงสร้างอาจแก้ย้อนหลัง')]
sources=[dict(id=a,title=b,url=c,review_depth=d,observed=e,application_to_project=f,limitation=g,access_date='2026-11-17') for a,b,c,d,e,f,g in sources]
(OUT/'external_source_review.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2));pd.DataFrame(sources).to_csv(OUT/'external_source_review.csv',index=False)
gaps=[
('D00','เวลาปิดแท่ง/first-seen และข้อมูลฉบับแรก','สูงสุดสำหรับทุกเป้าหมาย','ยืนยัน bar close+complete, observed_at,available_at,ingested_at, vintage/revision','timestamp UTC + timezone/session','รายแถว/รายประกาศ','ค่าที่เคยใส่เป็นอดีตอาจยังไม่รู้ ณ เวลาตั้งต้น','lag/age/revision flag, calendar of actual releases','R05;R18;R19','จำเป็นก่อนอ้างผลทดสอบตามเวลา แต่ไม่ได้เพิ่มข่าวใหม่โดยตัวมันเอง'),
('D01','GVZ ความผันผวนคาดหมายของทอง','สูงถ้าเป้าหมายคือความเสี่ยง','GVZCLS daily close และ metadataเวลา','จุดดัชนี; implied vol แบบรายปี','รายวัน','VIX สะท้อนหุ้น ไม่ได้วัดความกังวลทองโดยตรง','GVZ level/change, implied vs trailingGoldVol with aligned units','R13;R14','คาดว่าช่วยแยก uncertainty ของทอง แต่ยังไม่ได้คำนวณ incremental benefit ในชุดเรา'),
('D02','DGS2 + DGS10 และ breakeven T10YIE','สูงสำหรับบริบทอัตรา/เงินเฟ้อ','nominal2y, nominal10y, existingDFII10; T10YIE as derived check','%ต่อปี; changes bp','รายวัน','มี CPI อดีตและอัตราที่เกิดจริง แต่ยังขาดมุมราคาตลาดต่ออนาคต','2y rate change,2y-DFF spread,nominal-real decomposition','R01;R11;R12','ไม่เพิ่ม T10YIE,DGS10,DFII10 เป็น3เสียงอิสระ; มี identityและrisk/liquidity premia'),
('D03','ETF gold holdings/flows','สูงสำหรับอุปสงค์ลงทุน','GLD/IAU tonnes,shares and net flow; extend WGC global','ตัน,ตันเปลี่ยน,%holdings,USDflow','รายกองตามต้นทาง;ทั่วโลกรายสัปดาห์/เดือน','COT เป็น futures positions ไม่ใช่แรงซื้อผ่านกองทุนทองทั้งหมด','holdings change5/20, flow momentum, price-flow divergence','R15;R16','แยก AUM-price effect และ holdings changeออกจากcashflowจริง; เวลารับข้อมูลอาจหน่วง'),
('D04','ข่าว CPI/FOMC พร้อมความคาดหมายก่อนประกาศ','สูงสุดถ้าต้องตอบผลของประกาศ','first-release actual,pre-release consensus, FOMC schedule, market surprise, intraday Gold','actual-consensus pp;rate surprise bp;timestamp UTC','รายเหตุการณ์;ราคา1/5นาที','DFF ไม่ใช่ surprise และ CPI ล่าสุดไม่บอกว่าตลาดผิดคาดแค่ไหน','CPI surprise,policy/path surprise,post-event1/5/20-row features','R18;R19','สำหรับ intraday impact ต้องเพิ่มราคาช่วงแคบ; retrospective surprise ไม่สมมติว่ารู้ได้ทันที'),
('D05','Disaggregated COT','กลางถึงสูงสำหรับผู้เล่น/สถานะ','Managed Money,Swap Dealer,Producer,Other; consistentfutures-only','สัญญา,%OI,Δshare pp,percentile','รายรายงาน CFTC','Legacy non-commercial รวมผู้เล่นต่างชนิดเข้าด้วยกัน','MM net share,MM long vs shorts,group divergence/concentration','R17','เป็นรายงานช้า ยังไม่บอกเงินจริงหรือเจตนา และต้องเก็บ calendar/vintage'),
('D06','GPR และข่าวที่มีเวลาตีพิมพ์จริง','กลาง เลือกเมื่อสมมติฐานเกี่ยวกับข่าวความเสี่ยง','GPR archivedvintages or timestampedgold/macro/geopoliticalnews','จุดดัชนี,คะแนนข้อความ,จำนวนข่าว','ตามเวลาปล่อยจริง;dailyGPRอัปเดตสัปดาห์','VIX อาจไม่จับข่าวที่เกี่ยวกับทองโดยตรง','risk shock,threat/act split,news novelty and prior-news age','R09;R10;R20','ห้ามใช้ข้อความรายงานผลราคาหลังเหตุการณ์เป็นตัวทายก่อนเหตุการณ์; no proof strongerpoint yet'),
('D07','ธนาคารกลาง/อุปสงค์กายภาพ','กลางสำหรับเป้าหมายหลายสัปดาห์ถึงเดือน','officialreserves changes,quarterlydemand','ตัน;ตันเปลี่ยน','รายเดือน/ไตรมาสและหน่วงประกาศ','ผู้ซื้อทองจริงจำนวนหนึ่งไม่ปรากฏใน COT/ETF','published reserve change,slow-demand regime','R21','ไฟล์รายเดือนระบุช้าสองเดือน; ไม่ช่วยชี้ผลวันเดียวทันที'),
('D08','ประวัติยาวขึ้นของข้อมูลชนิดเดิม','สูงสำหรับความทนทาน ไม่ใช่เพิ่มชนิดปัจจัย','extendsameGoldSilverFXratesCPI/COT underconsistentcleaning','หน่วยเดิมและcalendarsเดิม','ความถี่เดิม','ปีเต็ม9ปีและ COT156reportwarmup จำกัดจำนวนสภาพตลาดที่เห็น','warmup and moreindependentregimes,notnewindicatorcolumns','R01;R03;R08','ห้ามต่อspotกับfuturesหรือเอาค่ารายปีซ้ำเป็นรายวันเพื่อเพิ่มจำนวน')]
gaps=[dict(id=a,data_type_th=b,priority_th=c,fields=d,units=e,frequency=f,gap_th=g,candidate_features=h,sources=i,uncertainty_th=j) for a,b,c,d,e,f,g,h,i,j in gaps]
pd.DataFrame(gaps).to_csv(OUT/'additional_data_priorities_TH.csv',index=False)
nodes=[];md=[]
def esc(x):return html.escape(str(x))
def h(t,n=2,id=None):nodes.append(f'<h{n}'+(f' id="{id}"' if id else '')+'>'+esc(t)+f'</h{n}>');md.append('#'*n+' '+t)
def p(t,cls=''):nodes.append('<p'+(f' class="{cls}"' if cls else '')+'>'+esc(t)+'</p>');md.append(t+'\n')
def table(headers,rows):
    nodes.append('<div class="scroll"><table><thead><tr>'+''.join('<th>'+esc(v)+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+esc(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>')
    clean=lambda x:str(x).replace('|','/').replace('\n',' ')
    md.append('| '+' | '.join(map(clean,headers))+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+'\n'.join('| '+' | '.join(map(clean,r))+' |' for r in rows)+'\n')
def cite(ids):
    ss=[s for s in sources if s['id'] in ids]
    nodes.append('<p class="sources">แหล่งประกอบ: '+', '.join('<a href="'+s['url']+'">'+esc(s['id']+' '+s['title'])+'</a>' for s in ss)+'</p>')
    md.append('แหล่งประกอบ: '+', '.join('['+s['id']+' '+s['title']+']('+s['url']+')' for s in ss)+'\n')
def picture(name,title,explanation):
    data=base64.b64encode((OUT/name).read_bytes()).decode();nodes.append('<figure><img alt="'+esc(title)+'" src="data:image/png;base64,'+data+'"><figcaption>'+esc(title)+'</figcaption></figure>');md.append('!['+title+']('+name+')');p(explanation)
def download(file,label):
    data=base64.b64encode((OUT/file).read_bytes()).decode();nodes.append('<p><a download="'+file+'" href="data:text/csv;charset=utf-8;base64,'+data+'">'+esc(label)+' (CSV)</a></p>');md.append('['+label+']('+file+')\n')
def fnum(x):return 'ไม่มีค่าพอ' if pd.isna(x) else f'{x:+.3f}'

h('ตรวจข้อมูลจริง เทียบงานภายนอก และเลือกทางสร้างฟีเจอร์ทอง',1,'top')
p('17 พฤศจิกายน 2026 · ตรวจข้อมูลคลีนจริง3ไฟล์ · 22 หน้า/เอกสารภายนอกที่เกี่ยวข้อง · 12 ตัววัดทดลองจากข้อมูลโปรเจกต์ · 3 ภาพใหม่')
p('คำตอบตรง ๆ: เห็นและคำนวณจากข้อมูลจริงแล้ว ข้อมูล9ชุดพอสำหรับตั้งฐานราคา ความเสี่ยง และบริบทหลายตลาด แต่ยังไม่พอเชื่อมเหตุของข่าว ความคาดหมาย และแรงซื้อทองทุกช่องทาง การเพิ่มสูตรบน9ชุดเดิมไม่ได้สร้างข่าวที่ไม่เคยเก็บขึ้นมา ผลทดลอง12ตัววัดเพิ่มก็ยังไม่แสดงความสัมพันธ์เส้นตรงที่แรงพอให้เรียกว่ามีประโยชน์ต่อโมเดลโดยยืนยันแล้ว','callout')
nodes.append('<nav><a href="#actual">ข้อมูลจริง</a><a href="#enough">พอสำหรับอะไร</a><a href="#research">เทียบงานภายนอก</a><a href="#prototypes">12 ตัววัดทดลอง</a><a href="#add">ข้อมูลที่ควรเพิ่ม</a><a href="#plan">แผนทดสอบ</a><a href="#sources">แหล่งทั้งหมด</a></nav>')
h('1. ข้อมูลจริงที่เปิดอ่านรอบนี้',2,'actual')
p('เปิด cleaned_market_prices.csv, cleaned_macro_indicators.csv และ cleaned_cot_positioning.csv ใน src/quant/data/cleaned โดยตรง รหัส SHA256 ทั้ง3ไฟล์ตรงกับ input ที่ใช้สร้างรายงานรายปีก่อนหน้า จึงยืนยันได้ว่าเลขใน EDA นั้นคำนวณจากแถวจริงชุดเดียวกัน ไม่ได้อนุมานจากภาพหรือข้อความรายงาน')
p('ตรวจ Docker แบบอ่านอย่างเดียวแล้วพบว่า daemon ไม่ทำงาน จึงไม่ได้ query warehouse สดหรือเริ่มระบบ Airflow ที่อาจอัปเดตข้อมูล เอกสาร database_schema.md และ saved warehouse snapshots อื่นมีช่วงวันที่ต่างกัน รายงานนี้ไม่รวม snapshot เหล่านั้นเข้ามาเป็นชุดเดียว')
table(['ข้อมูล','จำนวนแถว','มีค่า/ไม่มีค่า','ช่วงข้อมูล','หน่วย'],[[z.series,int(z.rows),f'{int(z.nonmissing_values)} / {int(z.missing_values)}',z.first_date+' ถึง '+z.last_date,z.unit] for _,z in inv.iterrows()])
p('ตัวอย่างแถวท้ายจริงของแต่ละชุดด้านล่างวันที่ต่างกันตามธรรมชาติข้อมูล แถว CPI สิงหาคมไม่ได้หมายความว่าเรารู้ค่าในวันที่1สิงหาคม และแถว COT วันที่22กันยายนไม่ได้หมายความว่าเปิดเผยวันนั้น')
latest=samples.sort_values('date').groupby('series').tail(1)
table(['ข้อมูล','วันที่ในต้นทาง','ค่าที่เก็บจริง','หน่วย'],[[z.series,z.date,f'{z.value:,.6f}'.rstrip('0').rstrip('.'),z.unit] for _,z in latest.iterrows()])
p('COT แถว22กันยายน2026 มีสัญญาค้าง412,800 สัญญา ฝั่งซื้อ non-commercial253,982 ฝั่งขาย28,129 จึงซื้อสุทธิ225,853 สัญญา หรือ54.71%ของOI ตัวเลขนี้ไม่ใช่ตันทอง ไม่ใช่เงินไหลเข้า และ non-commercial ไม่ได้เท่ากับกลุ่มกองทุน managed money ทั้งหมด')
download('actual_rows_first_last.csv','ดูแถวจริงช่วงต้นและท้ายของทั้ง9ชุด')
download('actual_data_inventory.csv','ดูจำนวนแถว ค่าหาย หน่วย และ hash')
picture('01_actual_data_counts.png','ภาพ1 — จำนวนข้อมูลจริงและสิ่งที่หายไปเมื่อใช้ทุกฟีเจอร์','แผงบนเป็นจำนวนค่าตามความถี่ต้นทาง แผงล่างเปรียบเทียบชนิดการนับที่ต่างกัน ทอง2,581วันไม่เท่ากับมี CPI ใหม่2,581ครั้ง เมื่อใช้ทุก54คอลัมน์พร้อมกันเหลือ1,765วัน เริ่ม27กันยายน2019 เพราะการรอประวัติ3ปีของ COT และช่วงที่คำนวณค่าไม่ได้ การบังคับใช้ทุกตัวจึงเสียประวัติโดยไม่จำเป็น ควรให้แต่ละกลุ่มมีช่วงที่ประเมินได้ของตนเอง')
ext=pd.read_csv(OUT/'extreme_rows_for_source_review.csv')
p('ตรวจวันรุนแรงจริงด้วย: 30มกราคม2026 ทองเปลี่ยน−9.26 log% และเงิน−30.51 log% ในไฟล์ แม้ OHLC ผ่านกฎเลขสัมพันธ์กัน ก็ยังไม่ใช่การยืนยันกับราคาอิสระ กรณีเหล่านี้ต้องตรวจ feed/session/ผู้ให้บริการก่อนนำไปเล่าเป็นข่าวเศรษฐกิจหรือเป็นจุดเรียนรู้หลักของโมเดล ไม่ควรลบทิ้งหรือถือว่าถูกต้องอัตโนมัติ')
download('extreme_rows_for_source_review.csv','วันรุนแรงพร้อม OHLC สำหรับตรวจต้นทาง')

h('2. ข้อมูลเท่านี้พอเชื่อมจุดสำคัญหรือไม่',2,'enough')
table(['คำถามที่ต้องการตอบ','ข้อมูลตอนนี้รองรับแค่ไหน','จุดที่ยังเชื่อมไม่ได้'],[
('ทองอยู่ในแนวโน้มและระดับเสี่ยงแบบใด','พอสร้างฐานและทดลองฟีเจอร์จากราคาทองจริง','ยังไม่ยืนยันประโยชน์บนช่วงอนาคตใหม่; บางครอบครัวเคยศึกษามาแล้ว'),
('เงิน/ดอลลาร์/ผลตอบแทนจริงขยับร่วมทองอย่างไร','พอสำหรับความสัมพันธ์และเงื่อนไขหลายช่วง','เวลาแท่งยังไม่รับรองตรงกัน ความสัมพันธ์พร้อมกันยังไม่ใช่ข้อมูลนำ'),
('หลัง Fed หรือ CPI ประกาศ ทองตอบสนองเพราะข่าวเกินคาดหรือไม่','ยังตอบตรง ๆ ไม่ได้','ขาด consensus ก่อนข่าว/first release/surprise/ราคาแคบรอบประกาศ'),
('กลุ่มใดกำลังซื้อทองจนทำให้ราคาไปต่อ','เห็นเฉพาะบางกลุ่ม futures ผ่าน Legacy COT','ไม่เห็น ETF flow ธนาคารกลาง ตลาดกายภาพ และกลุ่ม managed money แยก'),
('ความเสี่ยงทองที่ตลาดกำลังคาดต่างจากอดีตอย่างไร','มีความแกว่งที่เกิดแล้วและ VIX ของหุ้น','ขาดข้อมูล Gold options/implied volatility เช่น GVZ'),
('ใช้ตัวแปร54ตัวแล้วจะได้ความแม่นยำ0.9หรือไม่','ยังสรุปไม่ได้ ไม่มีผลฝึก/ทดสอบใหม่ในรอบนี้','ต้องระบุว่า0.9เป็นR²ของราคา, accuracyทิศทาง หรือmetricอื่น และเทียบแบบช่วงเวลาใหม่จริง')])
p('54คอลัมน์ไม่ใช่54แหล่งข่าวอิสระ หลายตัวมาจากราคาทองเส้นเดียวกัน และสถานะสุทธิกลุ่ม COT หักล้างกันทางบัญชี บน1,765วันร่วม สัดส่วน non-commercial กับ commercial มี |r|ประมาณ0.988 ในทิศตรงข้าม การใส่ทั้งคู่จึงไม่ได้เพิ่มมุมผู้เล่นอิสระเท่ากับเพิ่มข้อมูลประเภทใหม่')
p('ปีเต็มที่มีให้ตรวจมีเพียง2017–2025 จำนวนวันพอเริ่มประเมินแบบจำลองขนาดจำกัด แต่จำนวนสภาพเศรษฐกิจใหญ่และเหตุการณ์ไม่คาดฝันยังน้อย การเติมค่า CPI/COT ลงรายวันไม่เพิ่มจำนวนเหตุการณ์อิสระ และหน้าต่างผลตอบแทนทับกันทำให้จำนวนวันไม่เท่าจำนวนการทดลองอิสระ')

h('3. งานภายนอกบอกอะไรเมื่อเทียบกับฟีเจอร์เรา',2,'research')
p('ตรวจ22หน้า/เอกสารจากหลายองค์กรและผู้พัฒนา ไม่ใช่22งานทดลองอิสระ และไม่ได้รันโค้ดของคนอื่นหรือเอาข้อมูลภายนอกเข้ามาปนตัวเลขผลวิเคราะห์ ความลึกที่ตรวจได้ระบุในบัตรแหล่งท้ายรายงาน โดยเฉพาะบทความที่ดูได้เพียงบทคัดย่อไม่ถือว่าตรวจวิธีทดลองครบแล้ว')
table(['แหล่ง','สิ่งที่เกี่ยวกับโปรเจกต์เรา','สิ่งที่นำมาคิดต่อ','สิ่งที่ไม่ควรยืมมาอ้าง'],[
('Chicago Fed / R01','แยก expected inflation กับ real rates และความกังวล; ทดสอบหลายความถี่','เพิ่มมุม T10YIE/DGS2 และพิจารณาสภาพตลาดร่วม แทนใช้ CPIอดีตเพียงอย่างเดียว','สัมประสิทธิ์ของงานไม่ใช่ผลกระทบในข้อมูลเราหรือสูตรซื้อขาย'),
('Gold ML paper2023 / R02','ใช้ VIX ตลาดหุ้น สินค้าโภคภัณฑ์ และพันธบัตรหลายประเทศแบบหน่วง','เรามีหลายหมวดหลักแล้ว ควรตรวจ incremental information และเวลา ก่อนกวาดตลาดเพิ่ม','อ่าน abstract; ไม่ยืนยันประสิทธิภาพหรือความปลอดภัยทางเวลาทั้ง protocol'),
('Gold asymmetric volatility2017 / R03','แยกแรงขาขึ้น/ขาลงและช่วงสั้น/กลาง/ยาว','G09–G13 ควรคงเป็นฐานความเสี่ยง; ถ้าต้องการศึกษาความเสี่ยงภายในวันต้องเพิ่ม intraday','daily std ของเราไม่ใช่ realized variance จากข้อมูลภายในวันของงานนั้น'),
('Qlib Alpha158 / R04–R05','มีแท่งราคา อัตราส่วน และ rolling trend/residual','P10–P12 เป็นตัววัดจาก OHLC ที่เรามี แต่หลายแนวคิดมีใน repoเราอยู่แล้ว','จำนวนสูตรมากหรือใช้กับหุ้นได้ไม่ได้ยืนยันกับทอง; ไม่ยืม volume/VWAP ที่เรายังไม่ยืนยันความหมาย'),
('Gold GLD RandomForest GitHub / R06–R07','โค้ดที่แสดงประมาณ GLD จากราคาแถวเดียวกัน แบ่งสุ่มและรายงานR²สูง','ใช้เตือนให้ตรวจ target/horizon/split ทุกครั้ง','R²ประมาณ0.989 ไม่ใช่อัตราทายทิศอนาคต98.9%; GLDไม่ใช่XAUUSD'),
('HF historical gold / R08','ผสม annual/monthlyประวัติยาวกับ daily GC=F futures และมี indicators','ดูแนวคิดได้ แต่คำนวณบนข้อมูลเราด้วยความถี่ที่ถูกต้อง','ไม่ต่อข้อมูล1833กับspotdailyแล้วนับทุกแถวเป็นข่าวใหม่'),
('HF FinGPT headlines / R09–R10','เป็นชุดจำแนกภาษาของพาดหัว มีข่าวที่รายงานว่าทองขึ้นลงไปแล้ว','หากทำข่าว ต้องแยกข่าวสะท้อนผลราคาแล้วกับข่าวก่อนราคา และเก็บ timestampจริง','F1ของภาษาไม่ใช่ความแม่นยำทำนายทอง; viewer3fieldsไม่มีเวลาพร้อมjoin')])
cite(['R01','R02','R03','R04','R05','R06','R07','R08','R09','R10'])
p('กรณีGitHubที่รายงานR²สูง: READMEใช้ X=คอลัมน์ตลาดอื่นในแถวเดียวกัน Y=GLDแถวเดียวกัน และเรียก train_test_split โดยไม่ปิด shuffle เอกสาร APIยืนยันค่าเริ่มต้นสุ่ม การประมาณราคาที่เวลาเดียวกันโดยสุ่มข้ามยุคเป็นคำถามต่างจาก “ก่อนเริ่มช่วง เราจะทายผลตอบแทนทองถัดไปได้ไหม” จึงไม่ใช้คะแนนนั้นตั้งความคาดหวังให้โปรเจกต์เรา')

h('4. ลองคำนวณ12มุมการวัดด้วยข้อมูลโปรเจกต์แล้ว',2,'prototypes')
p('เพื่อไม่หยุดที่การเสนอชื่อ ผมคำนวณตัววัด P01–P12 และตรวจความสัมพันธ์กับผลหลัง20รอบและความเสี่ยงหลัง5รอบ มีการ fitสมการย้อนหลังเพื่อสร้าง P01–P03 แต่ยังไม่ได้ฝึกและทดสอบโมเดลพยากรณ์ ทุกรายการเป็น exploratory และไม่อ้างว่าคิดใหม่เป็นครั้งแรก')
for _,c in cat.iterrows():
    h(c.id+' — '+c.label_th,3,c.id)
    p('วัด/หน่วย: '+c.unit+' · เหตุผล: '+c.reason_th)
    p('สูตรที่ตรวจได้: '+c.formula)
    s=screen[(screen.feature==c['name'])&(screen.period=='ALL')].set_index('outcome')
    p('ผลรวมที่คำนวณ: rกับผลตอบแทน20รอบ '+fnum(s.loc['return20','pearson'])+'; rกับความเสี่ยง5รอบ '+fnum(s.loc['risk5','pearson'])+f' (n={int(s.loc["return20","n_days"])} / {int(s.loc["risk5","n_days"])} วันตั้งต้น)')
    yr=screen[(screen.feature==c['name'])&(screen.outcome=='return20')&screen.period.isin([str(y) for y in range(2017,2026)])&(screen.n_days>=100)&screen.pearson.notna()]
    p(f'ตรวจซ้ำรายปีเต็มที่มีอย่างน้อย100คู่: rกับผลตอบแทน20รอบเป็นบวก {int((yr.pearson>0).sum())} ปี เป็นลบ {int((yr.pearson<0).sum())} ปี; ช่วง r {fnum(yr.pearson.min())} ถึง {fnum(yr.pearson.max())} ไม่ใช่หลักฐานว่ามีนัยสำคัญหรือทำนายดีในปีนั้น')
    p('ความเกี่ยวข้องกับงานเดิม: '+c.relation_to_prior_work)
    if c.id in ['P01','P02','P03']:p('ใช้เฉพาะ120รอบก่อนวันปัจจุบัน มีข้อมูลครบอย่างน้อย100รอบ ปัจจัยมีเวลาหน่วงตาม scenario จึงเป็นสมการจากบริบทข้อมูลที่ทราบ ไม่ใช่ค่าผลกระทบทันทีหรือ betaเชิงสาเหตุ ผลกำไรข้างหน้าไม่ได้ใช้ fitสมการนี้')
    if c.id in ['P05','P06']:p('สองเงื่อนไขนี้เกิดพร้อมกันได้ เพราะฝั่งซื้ออาจเพิ่มและฝั่งขายอาจลดพร้อมกัน การเปลี่ยนยอดในกลุ่มไม่ได้ยืนยันธุรกรรมเปิด/ปิดของแต่ละคน')
    if c.id in ['P07','P08','P09']:p('อายุข้อมูลนับจากเวลาเผยแพร่/พร้อมใช้ที่เป็น proxyใน timing audit ไม่ใช่หลักฐานรับข้อมูลจากfeedจริง; P08ใช้7วันเป็นเวลาให้ค่าน้ำหนักลดเหลือประมาณ37% และเก็บ14วันเทียบไว้ ไม่ได้ปรับจนได้ผลดีที่สุด')
    if c.id=='P11':p('ตัวนี้มีอยู่ใน research/features/feature_registry.md และ src/quant/eda/features/ohlc_snapshot.py แล้ว จึงไม่เรียกว่าเป็นการค้นพบใหม่ และสถานะเดิมไม่ได้รับรองประโยชน์พยากรณ์')
picture('02_prototypes_exploratory.png','ภาพ2 — สูตรเพิ่มแล้วไม่ได้ทำให้ความสัมพันธ์แรงขึ้นอัตโนมัติ','แกนเป็นrไม่มีหน่วย ไม่ใช่คะแนนทายถูก ตัว P01/P02 มีค่าเชิงเส้นกับผลตอบแทน20รอบประมาณ+0.09/+0.12 ส่วนตัวอื่นหลายตัวใกล้0 จึงยังไม่มีเหตุผลเพียงพอให้ประกาศว่า12ตัวนี้ช่วยโมเดลจริง การไม่มีความสัมพันธ์เส้นตรงแรงก็ยังไม่พิสูจน์ว่าไม่มีประโยชน์ในแบบไม่เป็นเส้นตรง แต่ต้องให้การทดสอบข้อมูลใหม่ตอบ ไม่ใช่เรื่องเล่า')
picture('03_changing_context.png','ภาพ3 — ความไวตามบริบทและแรงราคาที่อธิบายไม่หมดเปลี่ยนตามเวลา','บนคือความชันดอลลาร์หน่วยGoldlog%ต่อDXYlog% กลางคือGoldlog%ต่อ1bpของผลตอบแทนจริง ล่างคือแรงราคาGoldlog%ที่เกินสมการย้อนหลัง ปัจจัยที่เดิมควรดูสัมพันธ์สวนทางอาจมีค่าสลับทางเมื่อหน่วงข้อมูลและเปลี่ยนช่วงตัวอย่าง จึงต้องใช้ความมั่นใจ/ช่วงเวลาและข้อมูลเพิ่ม ไม่ควรเรียกค่าที่เหลือว่าข่าวหรือแรงซื้อธนาคารกลางโดยไม่มีข้อมูลวัด')
download('project_only_prototype_catalog.csv','12ตัววัดทดลองพร้อมสูตร หน่วย และเหตุผล')
download('prototype_descriptive_forward_screen.csv','ผลรวมและรายปีของ12ตัววัด')
download('rolling_transformation_fit_audit.csv','วันเริ่ม/วันจบข้อมูลที่ใช้ fitสมการย้อนหลัง')

h('5. เพิ่มข้อมูลอะไรจึงมีโอกาสเชื่อมจุดที่ขาด',2,'add')
p('ลำดับต่อไปเป็นการประเมินจากช่องว่างที่พบและงานต้นทาง ไม่ใช่ผลทดลองว่าดึงมาแล้วคะแนนจะเพิ่ม ตัวเลขภายนอกยังไม่ถูกนำเข้าฐานของโปรเจกต์ การเพิ่มควรเข้า data pipeline ของเราโดยเก็บหน่วย แหล่ง เวลาเผยแพร่ เวลาได้รับ และเวอร์ชันให้ชัด แล้วค่อยคำนวณฟีเจอร์เอง')
for gap in gaps:
    h(gap['id']+' — '+gap['data_type_th'],3,gap['id'])
    table(['คำถาม','คำตอบ'],[['ลำดับ/เหมาะกับเป้าหมาย',gap['priority_th']],['ข้อมูลที่จะเก็บ',gap['fields']],['หน่วยและความถี่',gap['units']+' · '+gap['frequency']],['จุดที่ช่วยเติม',gap['gap_th']],['ฟีเจอร์ที่คิดต่อได้',gap['candidate_features']],['ความไม่แน่ใจที่ต้องตรวจ',gap['uncertainty_th']]])
    cite(gap['sources'].split(';'))
p('ถ้าต้องเลือกเพิ่มเป็นชุดแรก: จัดเวลาและvintageให้เชื่อถือได้ก่อน จากนั้นเป้าหมายความเสี่ยงเริ่มGVZ ส่วนเป้าหมายแนวโน้ม/แรงขับเริ่มDGS2+nominal10y/breakevenและETFholdings สำหรับโจทย์ประกาศดอกเบี้ยให้แยกเป็น eventdataset โดยเฉพาะ จึงไม่ต้องดึงทุกอย่างพร้อมกัน')
p('GVZสะท้อนความผันผวนคาดหมายผ่านGLDoptions ถ้าเอาไปเทียบกับstdรายวันต้องแปลงสเกล เช่นGVZ/√252เป็นค่าประมาณรายวันภายใต้สมมติฐานจำนวนวันซื้อขายเดียวกัน และต้องรู้ว่าเป็นคนละเครื่องมือ คนละ horizon และรวม riskpremium จึงไม่ควรเรียกผลต่างตรง ๆ ว่าราคาผิดแน่นอน')
p('ความคาดหมายเงินเฟ้อจากbreakevenมาจากส่วนต่างnominalกับreal yield จึงไม่ใช่ตัวแปรอิสระสามตัว อีกทั้งมีrisk/liquiditypremium ผลตอบแทน2ปีเองก็ไม่ได้เป็นความคาดหมายFedล้วน สิ่งที่เพิ่มคือมุมราคาตลาดต่ออนาคตที่แตกต่างจากCPIที่วัดอดีต ไม่ใช่การรับประกันว่าจะมีrสูง')
cite(['R11','R22'])
download('additional_data_priorities_TH.csv','ลำดับข้อมูลเพิ่มและคำถามที่แต่ละชนิดตอบ')

h('6. แผนทำฟีเจอร์ที่ตัดสินด้วยข้อมูลของเรา',2,'plan')
table(['ขั้น','ผลที่ต้องได้'],[
('1. นิยามงาน','ระบุผลตอบแทนหรือความเสี่ยง และ1/5/20รอบก่อน; ไม่เลือกเป้าหมายตามตัวที่คะแนนดูดีที่สุด'),
('2. ยืนยันข้อมูลและเวลา','ตรวจ extremebarsกับfeedอิสระ/metadata และใช้เฉพาะข้อมูลที่พร้อมใช้ก่อนวันตั้งต้นจริง; CPIฉบับแรก/ปฏิทินCOTต้องรักษา'),
('3. สร้างชุดฐานเล็ก','ราคา+ความเสี่ยงที่เลือกไม่ซ้ำ เช่นmomentum20/60,vol20,ATRหรือช่วงแกว่ง,drawdown; หากทำนายระดับราคาให้มีbaselineราคาล่าสุด'),
('4. เพิ่มทีละกลุ่ม','ฐาน→ดอลลาร์/ผลตอบแทน→เงิน→COT→GVZ/ETF/ความคาดหมายเมื่อเก็บแล้ว แยกตัววัดบริบทออกจากแหล่งข้อมูลใหม่'),
('5. แบ่งตามเวลา','fitการปรับสเกลและค่าสัมประสิทธิ์ในอดีตเท่านั้น เว้นช่วงผลลัพธ์ที่ทับข้ามชุด และประเมินบนข้อมูลใหม่ที่ไม่ได้ใช้เลือกสูตร'),
('6. วัดเพิ่ม/ถอด','ตรวจว่าเพิ่มกลุ่มแล้วดีขึ้นจากฐานหรือไม่ ถอดออกแล้วเสียจริงไหม และปีใดดี/แย่ ไม่ใช้rตัวเดียวแทนfeatureimportance'),
('7. ตรวจความคุ้ม','ผลควรคงทนต่อเวลาพร้อมใช้ วันสุดโต่ง และช่วงตลาดต่างกัน; ถ้าใช้ซื้อขายต้องรวมต้นทุนและเวลาที่ซื้อขายได้จริง'),
('8. นำเข้าgold.py','ค่อยนำเฉพาะสูตรที่มีนิยามชัดพร้อมmetadataและผลประเมินเข้าสู่ฟังก์ชันสร้างฟีเจอร์ ไม่ใส่66คอลัมน์เพียงเพราะคำนวณได้')])
p('ความเห็นของผมจากหลักฐานตอนนี้: ควรใช้9ชุดเดิมเป็นฐานต่อ แต่การเพิ่มindicatorจากราคาอย่างเดียวกำลังตอบคำถามซ้ำ สิ่งที่มีโอกาสเปิดมุมใหม่กว่าคือ expectedinflation/policypath, demandผ่านETF และ gold-specificimpliedrisk ส่วนข่าวความเสี่ยง/COTแยกกลุ่ม/ธนาคารกลางค่อยเพิ่มตามhorizonที่ต้องการ การกล่าวว่า“มีโอกาส”เป็นข้อเสนอให้ทดสอบ ไม่ใช่ผลสำเร็จแล้ว','callout')

h('7. แหล่งภายนอกที่ตรวจและระดับหลักฐาน',2,'sources')
for s in sources:
    h(s['id']+' — '+s['title'],3,s['id']);nodes.append('<p><a href="'+s['url']+'">เปิดแหล่งต้นทาง</a></p>');md.append('[เปิดต้นทาง]('+s['url']+')')
    p('ตรวจได้ถึงระดับ: '+s['review_depth']);p('พบอะไร: '+s['observed']);p('เกี่ยวกับเรา: '+s['application_to_project']);p('ข้อจำกัด: '+s['limitation'])
download('external_source_review.csv','ตารางแหล่งที่ตรวจทั้งหมด')
p('ตัวเลขทั้งหมดของโปรเจกต์มาจากไฟล์คลีนและเมทริกซ์timingเดิม Externaldatasetsไม่ได้ถูกนำเข้า การคำนวณP01–P03มีrollingOLSเพื่อสร้างตัววัดเชิงสำรวจ ไม่มีการtrain/testforecastmodel ไม่มีค่าfeatureimportanceที่พิสูจน์แล้ว และไม่มี independentresearchaudit รอบนี้ src/quant/features/gold.py ยังเป็นไฟล์ว่างตามขอบเขตเดิม')
p('ทำซ้ำจากrepo root: MPLCONFIGDIR=/private/tmp/quant_matplotlib .venv/bin/python -B reports/figures/2026-11-17_gold_data_research_review/analyze.py แล้ว .venv/bin/python -B reports/figures/2026-11-17_gold_data_research_review/build_report.py; ตรวจหลักฐานด้วยverify.py ข้อมูลinputhash/git/parameterอยู่manifest.json การค้นเว็บเป็นการตรวจเอกสารณวันที่ระบุ ไม่ใช่archivedsnapshotของเว็บทุกหน้า')
style='''*{box-sizing:border-box}body{margin:0;background:#f4f5f0;color:#22313a;font:17px/1.85 system-ui,Tahoma,sans-serif}main{max-width:1160px;margin:auto;padding:36px 24px 90px}h1{font-size:38px;line-height:1.45;color:#72520c}h2{margin-top:60px;padding-top:22px;border-top:2px solid #cbb981;font-size:27px}h3{margin-top:32px;font-size:21px}p{margin:13px 0}a{color:#066277;overflow-wrap:anywhere}nav{display:flex;flex-wrap:wrap;gap:10px}nav a{padding:8px 12px;background:#fff;border:1px solid #c8d1cc;border-radius:7px;text-decoration:none}.callout{background:#fff2ce;padding:22px;border-left:5px solid #b38a38;border-radius:6px}.scroll{overflow:auto}table{border-collapse:collapse;background:white;min-width:100%;font-size:15px;margin:18px 0}th,td{padding:11px;border-bottom:1px solid #dbe0dc;text-align:left;vertical-align:top}th{background:#e7e7dc;white-space:nowrap}tr:nth-child(even){background:#f9faf7}figure{margin:26px 0;padding:12px;background:white;border:1px solid #d9ded8;border-radius:10px}img{display:block;width:100%;height:auto}figcaption,.sources{font-size:14px;color:#53666b}html{scroll-behavior:smooth;scroll-padding-top:20px}@media(max-width:650px){main{padding:20px 13px 60px}body{font-size:16px}h1{font-size:29px}h2{font-size:24px}}@media print{nav{display:none}body{background:white}main{padding:0;max-width:none}figure{break-inside:avoid}}'''
doc='<!doctype html><html lang="th"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Gold: ข้อมูลจริง งานภายนอก และช่องว่างฟีเจอร์</title><style>'+style+'</style></head><body><main>'+''.join(nodes)+'</main></body></html>'
(OUT/'Gold_Data_Research_Review_TH.html').write_text(doc);(OUT/'Gold_Data_Research_Review_TH.md').write_text('\n\n'.join(md))
manifest=json.loads((OUT/'manifest.json').read_text());manifest['external_review']={'access_date':'2026-11-17','reviewed_pages':len(sources),'empirical_rows_imported':0,'downloaded_external_repositories_executed':False};manifest['outputs']=[dict(path=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size) for p in sorted(OUT.iterdir()) if p.is_file() and p.name not in ['manifest.json','verification.json'] and p.suffix!='.zip'];(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
with ZipFile(OUT/'Gold_Data_Research_Review_TH.zip','w',ZIP_DEFLATED) as z:
    for p in sorted(OUT.iterdir()):
        if p.is_file() and p.suffix!='.zip':z.write(p,p.name)
print(json.dumps({'reviewed_pages':len(sources),'prototypes':len(cat),'html_bytes':len(doc.encode())}))
