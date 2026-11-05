"""Execute the final synthesis notebook and verify outputs. UNVERIFIED provenance."""
from pathlib import Path
import os,sys,json,re,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for key,name in [('MPLCONFIGDIR','.mplconfig'),('IPYTHONDIR','.ipython'),('JUPYTER_RUNTIME_DIR','.jupyter_runtime'),('JUPYTER_DATA_DIR','.jupyter_data')]:os.environ[key]=str(HERE/name)
import nbformat
from nbclient import NotebookClient

def main():
    notebook=nbformat.v4.new_notebook()
    notebook.metadata={'kernelspec':{'display_name':'Python (project environment)','language':'python','name':'python3'},'language_info':{'name':'python','version':sys.version.split()[0]},'provenance_status':'UNVERIFIED','forecasting_clearance':'NOT CLEARED'}
    notebook.cells=[nbformat.v4.new_markdown_cell('''# Final academic EDA: TradingView XAUUSD (OANDA-configured) daily close
**UNVERIFIED provenance. Availability NOT TESTABLE. CPI/COT predictive-availability FAIL. Forecasting NOT CLEARED.**

This notebook synthesizes only audited/corrected Data Quality, Time Series and Relationships artifacts and the independent audit. It checks source returns and reported coefficients, copies current corrected figures by audit hash, generates seven chapters in HTML/PDF from one content model, and writes a separate 14-section forecasting handover. It does not rerun or overwrite prior stages. No forecasting target/horizon/model is finalized.

All figures come from current corrected stage directories, never from an archive. Full-precision tables accompany rounded report displays. Execute using `EDA/Final_Report/execute_final.py` from the project environment; the bootstrap also finds the repository from the notebook directory.
'''),nbformat.v4.new_code_cell('''from pathlib import Path
import sys,json
repo=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/'src/quant/data').exists()),None)
assert repo is not None
sys.path.insert(0,str(repo/'EDA/Final_Report'))
from build_final import run
results=run()
'''),nbformat.v4.new_code_cell('''from IPython.display import display,Markdown,Image
import pandas as pd
out=repo/'EDA/Final_Report'
document=json.loads((out/'Report_Content.json').read_text(encoding='utf-8'))
for block in document['blocks']:
    if block['kind']=='heading':
        display(Markdown('#'*(block['level']+1)+' '+block['text']))
    elif block['kind'] in ['paragraph','warning']:
        display(Markdown(('**'+block['text']+'**') if block['kind']=='warning' else block['text']))
    elif block['kind']=='table':
        display(Markdown('**Table '+str(block['number'])+'. '+block['title']+'**'))
        display(pd.read_csv(out/block['file'],float_precision='round_trip'))
    elif block['kind']=='figure':
        display(Markdown('**Figure '+str(block['number'])+'. '+block['caption']+'**'))
        display(Image(filename=str(out/block['file'])))
        display(Markdown(block['explanation']))
'''),nbformat.v4.new_code_cell('''for name in ['EDA_Executive_Summary.md','Forecasting_Handover.md']:
    display(Markdown((out/name).read_text(encoding='utf-8')))
assert results['chapters']==7 and results['figures']==24
assert results['availability']=='NOT TESTABLE'
assert results['cpi_cot_predictive_availability']=='FAIL'
assert results['original_and_prior_deliverables_unchanged']
assert not results['models_trained'] and not results['horizon_finalized']
print('Final documentation executed. UNVERIFIED provenance; forecasting NOT CLEARED; critical availability unresolved.')
''')]
    path=HERE/'Gold_EDA_Final.ipynb';nbformat.write(notebook,path)
    try:NotebookClient(notebook,timeout=360,kernel_name='python3',resources={'metadata':{'path':str(HERE)}}).execute()
    finally:nbformat.write(notebook,path)
    assert not any(o.output_type=='error' for cell in notebook.cells if cell.cell_type=='code' for o in cell.outputs)
    from pypdf import PdfReader
    result=json.loads((HERE/'Final_Report_Results.json').read_text());content=json.loads((HERE/'Report_Content.json').read_text())
    h=(HERE/'Gold_EDA_Final_Report.html').read_text(encoding='utf-8')
    pdf=PdfReader(HERE/'Gold_EDA_Final_Report.pdf');pages=[p.extract_text() for p in pdf.pages];ptext='\n'.join(pages)
    figs=[b for b in content['blocks'] if b['kind']=='figure'];tables=[b for b in content['blocks'] if b['kind']=='table']
    assert len(figs)==24 and len(tables)==20
    for f in figs:
        assert f'Figure {f["number"]}.' in h and f'Figure {f["number"]}.' in ptext and (HERE/f['file']).is_file()
        assert hashlib.sha256((HERE/f['file']).read_bytes()).hexdigest()==f['sha256']
    for t in tables:assert f'Table {t["number"]}.' in h and f'Table {t["number"]}.' in ptext
    assert all('UNVERIFIED' in page for page in pages)
    assert all('Chapter '+str(i)+'.' in ptext for i in range(1,8))
    assert all(token in ptext for token in ['NOT TESTABLE','FAIL','NOT CLEARED','0.0312425','0.4408829','514'])
    assert all(token in h for token in ['NOT TESTABLE','FAIL','NOT CLEARED','0.0312425','0.4408829','514'])
    handover=(HERE/'Forecasting_Handover.md').read_text(encoding='utf-8')
    assert len(re.findall(r'^## \d+\.',handover,flags=re.M))==14
    assert all(token in handover for token in ['market_prices','XAUUSD','17:00','514','native','NOT TESTABLE','FAIL','20 native sessions','vintage','Chronological'])
    upstream=json.loads((HERE/'Upstream_Hashes.json').read_text())['files']
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==digest for p,digest in upstream.items())
    verification=dict(provenance_status='UNVERIFIED',final_notebook_fresh_kernel='PASS',error_outputs=0,report_notebook_content_shared='PASS',report_values_match_audited_inputs='PASS',all_24_corrected_figures_in_html_pdf='PASS',all_20_tables_numbered_and_present='PASS',all_7_chapters_present='PASS',handover_14_sections='PASS',availability_warning='NOT TESTABLE',cpi_cot_predictive_gate='FAIL',forecasting_clearance='NOT CLEARED',upstream_files_unchanged='PASS',pdf_pages=len(pages),pdf_visual_review='PENDING',models_trained=False,horizon_finalized=False)
    (HERE/'Final_Verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    print(json.dumps(verification,indent=2))

if __name__=='__main__':main()
