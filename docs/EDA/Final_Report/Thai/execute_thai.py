"""รันโน้ตบุ๊กคำแปลไทยด้วยเคอร์เนลใหม่; UNVERIFIED provenance."""
from pathlib import Path
import os,sys,json,re,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for key,name in [('IPYTHONDIR','.ipython'),('JUPYTER_RUNTIME_DIR','.jupyter_runtime'),('JUPYTER_DATA_DIR','.jupyter_data')]:os.environ[key]=str(HERE/name)
import nbformat
from nbclient import NotebookClient

def main():
    nb=nbformat.v4.new_notebook();nb.metadata={'kernelspec':{'display_name':'Python (project environment)','language':'python','name':'python3'},'language_info':{'name':'python','version':sys.version.split()[0]},'language':'th','provenance_status':'UNVERIFIED'}
    nb.cells=[nbformat.v4.new_markdown_cell('''# รายงาน EDA ภาษาไทย: TradingView XAUUSD
**UNVERIFIED | เวลาพร้อมใช้ NOT TESTABLE | CPI/COT predictive gate FAIL | NOT CLEARED**

โน้ตบุ๊กนี้สร้างคำแปลจากรายงานอังกฤษที่ตรวจสอบแล้ว ไม่วิเคราะห์ใหม่ ไม่เปลี่ยนตัวเลข รูป หรือข้อสรุป และไม่ฝึกแบบจำลอง กราฟคงป้ายอังกฤษของหลักฐานเดิม แต่เพิ่มชื่อและคำอธิบายไทย ตารางคงรหัสอนุกรม/ฟิลด์เทคนิค ฉบับอังกฤษและไฟล์ก่อนหน้าคงเดิม
'''),nbformat.v4.new_code_cell('''from pathlib import Path
import sys,json
repo=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src/quant/data').exists()),None)
assert repo is not None
out=repo/'EDA/Final_Report/Thai'
sys.path.insert(0,str(out))
from build_thai import run
results=run()
'''),nbformat.v4.new_code_cell('''from IPython.display import display,Markdown,Image
import pandas as pd
document=json.loads((out/'Report_Content_TH.json').read_text(encoding='utf-8'))
for b in document['blocks']:
    if b['kind']=='heading':display(Markdown('#'*(b['level']+1)+' '+b['text']))
    elif b['kind'] in ['paragraph','warning']:display(Markdown(b['text']))
    elif b['kind']=='table':
        display(Markdown('**ตารางที่ '+str(b['number'])+'. '+b['title']+'**'))
        display(pd.DataFrame(b['rows'],columns=b['columns']))
    elif b['kind']=='figure':
        display(Markdown('**รูปที่ '+str(b['number'])+'. '+b['caption']+'**'))
        display(Image(filename=str(out/b['file'])))
        display(Markdown(b['explanation']))
'''),nbformat.v4.new_code_cell('''for name in ['EDA_Executive_Summary_TH.md','Forecasting_Handover_TH.md']:
    display(Markdown((out/name).read_text(encoding='utf-8')))
assert results['numeric_cells_unchanged'] and results['english_and_upstream_unchanged']
assert results['availability']=='NOT TESTABLE' and results['cpi_cot_predictive_availability']=='FAIL'
print('Thai translation verified: UNVERIFIED provenance; NOT CLEARED. No new analysis or model training.')
''')]
    path=HERE/'Gold_EDA_Final_TH.ipynb';nbformat.write(nb,path)
    try:NotebookClient(nb,timeout=300,kernel_name='python3',resources={'metadata':{'path':str(HERE)}}).execute()
    finally:nbformat.write(nb,path)
    assert not any(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs)
    from pypdf import PdfReader
    import pymupdf
    pdfpath=HERE/'Gold_EDA_Final_Report_TH.pdf';pdf=pymupdf.open(pdfpath)
    assert sum(len(p.get_images()) for p in pdf)==24
    english=json.loads((HERE.parent/'Report_Content.json').read_text(encoding='utf-8'));thai=json.loads((HERE/'Report_Content_TH.json').read_text(encoding='utf-8'))
    assert [b['kind'] for b in english['blocks']]==[b['kind'] for b in thai['blocks']]
    for a,b in zip(english['blocks'],thai['blocks']):
        if a['kind']=='figure':assert hashlib.sha256((HERE/b['file']).read_bytes()).hexdigest()==a['sha256']
        elif a['kind']=='table':
            for aa,bb in zip(a['rows'],b['rows']):
                for x,y in zip(aa,bb):
                    if re.fullmatch(r'[+\-<>]?[\d,.]+(?:e[+\-]?\d+)?',x):assert x==y
    upstream=json.loads((HERE/'English_and_Upstream_Hashes_TH.json').read_text(encoding='utf-8'))['files']
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in upstream.items())
    markup=(HERE/'Gold_EDA_Final_Report_TH.html').read_text(encoding='utf-8')
    assert all(token in markup for token in ['NOT TESTABLE','FAIL','UNVERIFIED','NOT CLEARED','+0.0312425','-0.4408829','514'])
    handover=(HERE/'Forecasting_Handover_TH.md').read_text(encoding='utf-8');assert len(re.findall(r'^## \d+\.',handover,re.M))==14
    result={'provenance_status':'UNVERIFIED','fresh_kernel':'PASS','translated_content_blocks':len(thai['blocks']),'chapters':7,'tables':20,'corrected_figures':24,'numeric_cells_unchanged':'PASS','figure_hashes_unchanged':'PASS','english_and_upstream_unchanged':'PASS','handover_sections':14,'pdf_pages':len(pdf),'thai_pdf_visual_review':'PENDING','availability':'NOT TESTABLE','cpi_cot_predictive_gate':'FAIL','forecasting_clearance':'NOT CLEARED','new_analysis':False,'models_trained':False}
    (HERE/'Thai_Translation_Verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
