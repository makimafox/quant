"""Execute and verify Time Series notebook only. UNVERIFIED gold provenance."""
from pathlib import Path
import os,sys,json,hashlib
HERE=Path(__file__).resolve().parent
for key,folder in [('MPLCONFIGDIR','.mplconfig'),('IPYTHONDIR','.ipython'),('JUPYTER_RUNTIME_DIR','.jupyter_runtime'),('JUPYTER_DATA_DIR','.jupyter_data')]:os.environ[key]=str(HERE/folder)
import nbformat
from nbclient import NotebookClient

def main():
    nb=nbformat.v4.new_notebook()
    nb.metadata={'kernelspec':{'display_name':'Python (project environment)','language':'python','name':'python3'},'language_info':{'name':'python','version':sys.version.split()[0]},'provenance_status':'UNVERIFIED','stage':'B only'}
    nb.cells=[nbformat.v4.new_markdown_cell('''# TradingView XAUUSD — Time Series
**UNVERIFIED provenance | OANDA-configured daily close; expected USD/troy ounce, quote basis and historical actual close/availability unverified.**

The accepted opening-label hypothesis is used as an analytical convention. For every unchanged source date, construct a **separate derived close: next calendar date at 17:00 America/New_York**, localizing after calendar arithmetic to handle daylight saving. This is not a claim that holiday early closes have been verified. Original source files and all Data Quality files remain unchanged.

Native consecutive observations define returns. Initial row has no return. Windows 20/60/252 count observations, not calendar days. No imputation, resampling, forecasting model or final prediction target. Formal break, block-bootstrap and calendar-effect tests are omitted. Stop for review before Relationships.
'''),nbformat.v4.new_code_cell('''from pathlib import Path
import sys, json
repo=next((p for p in [Path.cwd(), *Path.cwd().parents] if (p/'src/quant/data').exists()), None)
assert repo is not None, 'Repository root not found'
sys.path.insert(0,str(repo/'EDA/Time_Series'))
import time_series_analysis
results=time_series_analysis.run()
'''),nbformat.v4.new_markdown_cell('''## Explicit session mapping and elapsed time
`derived_session_close_new_york = (source_label_date + one calendar day + 17 hours).tz_localize('America/New_York')`.
Convert this localized instant to UTC/Bangkok. Do not add 24 UTC hours to a timestamp. The 2024-11-28 exceptional 18:00 New York label is retained and assigned next-day 17:00 by the same convention.

Simple return: `P_t/P_(t-1)-1`. Log return: `ln(P_t/P_(t-1))`. These are close-to-close native-observation returns with unequal elapsed time. Weekend hours are closed-market time, not equivalent trading exposure. Unclassified gaps are not automatically called missing bars or holidays.
'''),nbformat.v4.new_code_cell('''import pandas as pd
from IPython.display import display, Markdown, Image
out=repo/'EDA/Time_Series'
sessions=pd.read_csv(out/'Gold_Native_Sessions_And_Returns.csv')
display(sessions[['source_label_date','source_open_label_new_york','derived_session_close_new_york','elapsed_derived_close_hours','simple_return','log_return']].head(8))
for name in ['Session_Mapping_Exceptions.csv','Elapsed_Time_Summary.csv','Return_By_Interval_Group.csv','Return_Descriptive_Statistics.csv','Largest_Absolute_Returns.csv']:
    print(name, '| UNVERIFIED provenance');display(pd.read_csv(out/name))
'''),nbformat.v4.new_markdown_cell('''## Statistical tests and rolling summaries
ADF null: unit root. KPSS null: level/trend stationarity under specified deterministic terms. Price/log price use constant and linear-trend sensitivity specifications; log returns use a constant. Lag selection and critical values are recorded. KPSS interpolation warnings indicate bounded p-values, not exact probabilities.

Ljung–Box null: joint zero autocorrelation through lag 5/10/20, tested separately on log returns and squared log returns. ARCH-LM null: no ARCH effects through selected lag, tested on demeaned percent log returns (ddof=1). Holm corrections cover six Ljung–Box and three ARCH-LM p-values separately. Rejecting serial independence does not prove forecastability; changing variance affects classical inference.

ACF/PACF have nominal pointwise bands, 40 native-observation lags. Rolling full-window means/SD use 20/60/252 observations. Volatility is not annualized.
'''),nbformat.v4.new_code_cell('''for name in ['Stationarity_Tests.csv','Ljung_Box_Tests.csv','ARCH_LM_Tests.csv','Rolling_Volatility_Summary.csv']:
    print(name, '| UNVERIFIED provenance');display(pd.read_csv(out/name))
display(Markdown((out/'Time_Series_Findings.md').read_text(encoding='utf-8')))
'''),nbformat.v4.new_code_cell('''for name in results['figures']:
    display(Image(filename=str(out/'figures'/name)))
assert results['n_returns']==results['n_prices']-1
assert results['protected_files_unchanged']
print('Time Series complete; UNVERIFIED provenance. Awaiting review before Relationships.')
''')]
    path=HERE/'Gold_Time_Series.ipynb';nbformat.write(nb,path)
    try:NotebookClient(nb,timeout=300,kernel_name='python3',resources={'metadata':{'path':str(HERE.parents[1])}}).execute()
    finally:nbformat.write(nb,path)
    import pandas as pd
    import numpy as np
    assert not any(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs)
    r=json.loads((HERE/'Time_Series_Results.json').read_text())
    g=pd.read_csv(HERE/'Gold_Native_Sessions_And_Returns.csv')
    assert len(g)==r['n_prices'] and g.log_return.notna().sum()==r['n_returns']
    assert np.allclose(np.log(g.close.to_numpy()[1:]/g.close.to_numpy()[:-1]),g.log_return.iloc[1:],rtol=1e-12,atol=1e-14)
    expected=(pd.to_datetime(g.source_label_date)+pd.Timedelta(days=1,hours=17)).dt.tz_localize('America/New_York').dt.tz_convert('UTC')
    actual=pd.to_datetime(g.derived_session_close_utc,utc=True)
    assert (expected==actual).all()
    for n in [20,60,252]:
        assert np.allclose(g[f'log_return_volatility_{n}'],g.log_return.rolling(n,min_periods=n).std(ddof=1),rtol=1e-10,atol=1e-14,equal_nan=True)
    s=pd.read_csv(HERE/'Stationarity_Tests.csv')
    assert len(s)==10 and set(s.series)=={'close','log_price','log_return'}
    assert np.allclose(s.statistic,[row['statistic'] for row in r['stationarity']])
    report=(HERE/'Gold_Time_Series_Report.html').read_text(encoding='utf-8')
    assert all('figures/'+name in report and (HERE/'figures'/name).stat().st_size>1000 for name in r['figures'])
    protected=json.loads((HERE/'Protected_Input_Hashes.json').read_text())['files']
    assert all(hashlib.sha256((HERE.parents[1]/p).read_bytes()).hexdigest()==h for p,h in protected.items())
    verification=dict(provenance_status='UNVERIFIED',notebook_executed=True,error_outputs=0,
       native_return_formula_verified=True,derived_session_close_mapping_verified=True,rolling_volatility_verified=True,
       csv_json_test_statistics_agree=True,all_figures_referenced=True,source_and_data_quality_hashes_unchanged=True,
       notebook_results_match_json=any('n_returns' in str(o) and str(r['n_returns']) in str(o) for c in nb.cells if c.cell_type=='code' for o in c.outputs))
    assert verification['notebook_results_match_json']
    (HERE/'Time_Series_Verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    print(json.dumps(verification,indent=2))

if __name__=='__main__':main()
