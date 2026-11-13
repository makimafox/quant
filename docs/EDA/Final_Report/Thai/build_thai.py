"""สร้างคำแปลไทยโดยไม่วิเคราะห์ใหม่และไม่แก้ฉบับอังกฤษ; UNVERIFIED."""
from pathlib import Path
import json,copy,hashlib,shutil,re,html,sys
import pandas as pd
HERE=Path(__file__).resolve().parent;ENGLISH=HERE.parent;ROOT=HERE.parents[2]
STEM='Gold_EDA_Final_Report_TH'
FLAG='UNVERIFIED: ยังยืนยันที่มาข้อมูลไม่ได้ | availability NOT TESTABLE | CPI/COT predictive gate FAIL | NOT CLEARED'
from docs.EDA.Final_Report.Thai.translate_report import TEXT,FIGURES
from docs.EDA.Final_Report.Thai.translate_tables import TITLES,HEADERS,CELLS,FINDING_ROWS

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def upstream():
    base=json.loads((ENGLISH/'Upstream_Hashes.json').read_text())['files']
    for p in ENGLISH.rglob('*'):
        if p.is_file() and HERE not in p.parents and not any(s.startswith('.') or s=='__pycache__' for s in p.relative_to(ENGLISH).parts):base[str(p.relative_to(ROOT))]=digest(p)
    return base

def run():
    protected=upstream();assert all(digest(ROOT/p)==h for p,h in protected.items())
    original=json.loads((ENGLISH/'Report_Content.json').read_text(encoding='utf-8'));doc=copy.deepcopy(original)
    doc['title']=TEXT[0];doc['provenance_status']=FLAG;doc['language']='th';doc['translation_note']='แปลเนื้อหาเท่านั้น; ไม่วิเคราะห์ใหม่; ตัวเลขและรูปตรวจสอบเทียบฉบับอังกฤษ'
    (HERE/'figures').mkdir(exist_ok=True);(HERE/'tables').mkdir(exist_ok=True)
    untranslated=[];numeric_checks=[]
    for i,block in enumerate(doc['blocks']):
        if block['kind'] in ['heading','paragraph','warning']:
            assert i in TEXT,f'Missing Thai block {i}';block['text']=TEXT[i]
        elif block['kind']=='figure':
            caption,explanation=FIGURES[block['number']-1];block['caption']=caption;block['explanation']=explanation
            shutil.copy2(ENGLISH/block['file'],HERE/block['file']);assert digest(HERE/block['file'])==block['sha256']
        elif block['kind']=='table':
            oldrows=copy.deepcopy(block['rows']);block['title']=TITLES[block['number']-1]
            block['columns']=[HEADERS.get(c,c) for c in block['columns']]
            if block['number']==18:block['rows']=FINDING_ROWS
            else:block['rows']=[[CELLS.get(c,c) for c in row] for row in block['rows']]
            for old,new in zip(oldrows,block['rows']):
                for a,b in zip(old,new):
                    if re.fullmatch(r'[+\-<>]?[\d,.]+(?:e[+\-]?\d+)?',a):numeric_checks.append(a==b)
                    if re.search(r'[A-Za-z]{3,}\s+[A-Za-z]{3,}\s+[A-Za-z]{3,}',b):untranslated.append({'table':block['number'],'text':b})
            shutil.copy2(ENGLISH/block['file'],HERE/block['file'])
    assert all(numeric_checks)
    (HERE/'Report_Content_TH.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf-8')
    (HERE/'Translation_Technical_Terms.json').write_text(json.dumps({'provenance_status':FLAG,'remaining_english':untranslated,'note':'คงรหัสเทคนิคและศัพท์สถิติที่จำเป็น'},ensure_ascii=False,indent=2),encoding='utf-8')
    from docs.EDA.Final_Report.Thai.thai_documents import write_documents
    write_documents(HERE,doc)
    # Reuse the original layout function read-only; output path is exclusively Thai/.
    sys.path.insert(0,str(ENGLISH));from docs.EDA.Final_Report.render_final import html_report
    html_report(HERE,doc,STEM)
    path=HERE/(STEM+'.html');markup=path.read_text(encoding='utf-8')
    for a,b in [('lang="en"','lang="th"'),('Table ','ตารางที่ '),('Figure ','รูปที่ '),('Corrected source:','แหล่งรูปฉบับแก้ไข:'),('Full-resolution image available by opening the figure.','เปิดรูปเพื่อดูภาพความละเอียดเต็ม'),('Rounded display; full precision in','แสดงค่าปัดเศษ; ค่าความละเอียดเต็มอยู่ใน')]:markup=markup.replace(a,b)
    markup=markup.replace('</style>',"body,h1,h2,h3,h4,nav,.banner,table,.note{font-family:'Leelawadee UI',Tahoma,sans-serif}body{line-height:1.8}</style>")
    path.write_text(markup,encoding='utf-8')
    md=['# '+doc['title'],'\n**'+FLAG+'**','\nฉบับแปลจากผล audit เดิม ไม่ได้วิเคราะห์ใหม่ ตัวเลข/รหัสฟิลด์/กราฟเดิมคงไว้']
    for block in doc['blocks']:
        k=block['kind']
        if k=='heading' and block['level']>0:md.append('\n'+'#'*(block['level']+1)+' '+block['text'])
        elif k in ['paragraph','warning']:md.append('\n'+block['text'])
        elif k=='table':
            md+=['\n**ตารางที่ '+str(block['number'])+'. '+block['title']+'**','| '+' | '.join(block['columns'])+' |','| '+' | '.join(['---']*len(block['columns']))+' |']
            md+=['| '+' | '.join(c.replace('|','\\|') for c in row)+' |' for row in block['rows']]
        elif k=='figure':md+=['\n**รูปที่ '+str(block['number'])+'. '+block['caption']+'**','\n!['+block['caption']+']('+block['file']+')','\n'+block['explanation']]
    (HERE/(STEM+'.md')).write_text('\n'.join(md),encoding='utf-8')
    from docs.EDA.Final_Report.Thai.render_thai import pdf_report
    pdf_report(HERE,doc,STEM)
    for filename in ['Data_Dictionary.csv','Data_Quality_Report.csv','Audit_Checks.csv','Leakage_Eligibility.csv','Figure_Manifest.csv']:
        shutil.copy2(ENGLISH/filename,HERE/filename)
    (HERE/'English_and_Upstream_Hashes_TH.json').write_text(json.dumps({'provenance_status':FLAG,'files':protected},ensure_ascii=False,indent=2),encoding='utf-8')
    assert all(digest(ROOT/p)==h for p,h in protected.items())
    result={'provenance_status':FLAG,'language':'th','source_blocks':len(original['blocks']),'translated_blocks':len(doc['blocks']),'chapters':7,'figures':24,'tables':20,'numeric_cells_unchanged':all(numeric_checks),'figures_byte_identical':True,'english_and_upstream_unchanged':True,'new_analysis':False,'forecasting_clearance':'NOT CLEARED','availability':'NOT TESTABLE','cpi_cot_predictive_availability':'FAIL'}
    (HERE/'Thai_Translation_Results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False,indent=2));return result

if __name__=='__main__':run()
