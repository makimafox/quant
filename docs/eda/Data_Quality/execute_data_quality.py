"""Create/execute the new Data Quality notebook and verify its report artifacts.

UNVERIFIED provenance: TradingView XAUUSD (OANDA-configured) daily close.
Run from repository root: .venv/Scripts/python.exe -B EDA/Data_Quality/execute_data_quality.py
This runner only replaces its own generated Data Quality outputs inside EDA/.
"""
from pathlib import Path
import os,sys,json,hashlib
HERE=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(HERE/'.mplconfig')
os.environ['IPYTHONDIR']=str(HERE/'.ipython')
os.environ['JUPYTER_RUNTIME_DIR']=str(HERE/'.jupyter_runtime')
os.environ['JUPYTER_DATA_DIR']=str(HERE/'.jupyter_data')
import nbformat
from nbclient import NotebookClient

def main():
    nb=nbformat.v4.new_notebook()
    nb.metadata={'kernelspec':{'display_name':'Python (project environment)','language':'python','name':'python3'},
                 'language_info':{'name':'python','version':sys.version.split()[0]},
                 'provenance_status':'UNVERIFIED','stage':'A only'}
    nb.cells=[nbformat.v4.new_markdown_cell('''# TradingView XAUUSD — Data Quality
**UNVERIFIED provenance: OANDA-configured daily close; expected USD/troy ounce, unit/quote basis/session close unverified.**

Native-grain data understanding, quality, timestamp hypothesis audit, Sunday exclusions, and descriptive level distributions only. No source-date shifting, deletion, imputation, returns analysis, tests, correlations, or models. Time Series/Relationships require separate review.

Reproduce from the repository root using `EDA/Data_Quality/execute_data_quality.py`. Notebook and HTML use the same saved results. CSVs and figures carry the unverified provenance flag.
'''),nbformat.v4.new_code_cell('''from pathlib import Path
import sys, json
repo = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / 'src/quant/data').exists()), None)
assert repo is not None, 'Repository root not found'
sys.path.insert(0, str(repo / 'EDA/Data_Quality'))
import data_quality_analysis
results = data_quality_analysis.run()
'''),nbformat.v4.new_code_cell('''import pandas as pd
from IPython.display import display, Markdown, Image
display(Markdown((repo/'EDA/Data_Quality/EDA_Executive_Summary.md').read_text(encoding='utf-8')))
for filename in ['Dataset_Inventory.csv', 'Series_Coverage.csv', 'Timestamp_Exceptions.csv',
                 'Timestamp_Exception_Neighbors.csv', 'Weekday_Label_Counts.csv',
                 'Gold_Label_Intervals.csv', 'Descriptive_Statistics.csv']:
    print(filename, '| UNVERIFIED provenance')
    display(pd.read_csv(repo/'EDA/Data_Quality'/filename))
quality = pd.read_csv(repo/'EDA/Data_Quality/Data_Quality_Report.csv')
display(quality.loc[quality.affected_records.gt(0)])
'''),nbformat.v4.new_code_cell('''for filename in results['figures']:
    display(Image(filename=str(repo/'EDA/Data_Quality/figures'/filename)))
assert results['source_files_unchanged']
assert results['gold_native_rows'] == results['wide_rows'] + results['excluded_sundays']
assert results['stage'] == 'A only; B/C not executed'
print('Data Quality complete. UNVERIFIED provenance. Awaiting review before Time Series.')
''')]
    path=HERE/'Gold_Data_Quality.ipynb'
    nbformat.write(nb,path)
    client=NotebookClient(nb,timeout=240,kernel_name='python3',resources={'metadata':{'path':str(HERE.parents[1])}})
    try:
        client.execute()
    finally:
        nbformat.write(nb,path)
    assert not any(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs)
    results=json.loads((HERE/'Data_Quality_Results.json').read_text())
    stats=pd_read('Descriptive_Statistics.csv')
    gold=stats.loc[(stats.dataset=='XAUUSD') & (stats.column=='close')].iloc[0]
    assert int(gold.n)==results['gold_native_rows']
    assert abs(gold['mean']-results['gold_level_statistics']['mean'])<1e-8
    report=(HERE/'Gold_Data_Quality_Report.html').read_text(encoding='utf-8')
    for f in results['figures']: assert 'figures/'+f in report and (HERE/'figures'/f).stat().st_size>1000
    assert 'UNVERIFIED' in report
    protected=json.loads((HERE/'Source_Hashes.json').read_text())['files']
    assert all(hashlib.sha256((HERE.parents[1]/p).read_bytes()).hexdigest()==h for p,h in protected.items())
    verification={'provenance_status':'UNVERIFIED','notebook_executed':True,'code_cells':sum(c.cell_type=='code' for c in nb.cells),
       'error_outputs':0,'report_csv_statistics_agree':True,'all_figures_referenced':True,'protected_source_hashes_unchanged':True,
       'notebook_results_match_json':any('ny17_matches' in str(o) and str(results['ny17_matches']) in str(o) for c in nb.cells if c.cell_type=='code' for o in c.outputs)}
    assert verification['notebook_results_match_json']
    (HERE/'Data_Quality_Verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    print(json.dumps(verification,indent=2))

def pd_read(name):
    import pandas as pd
    return pd.read_csv(HERE/name)

if __name__=='__main__':main()
