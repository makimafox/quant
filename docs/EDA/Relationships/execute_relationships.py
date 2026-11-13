"""Execute and verify Relationships only. UNVERIFIED gold instrument provenance."""
from pathlib import Path
import os,sys,json,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for key,name in [('MPLCONFIGDIR','.mplconfig'),('IPYTHONDIR','.ipython'),('JUPYTER_RUNTIME_DIR','.jupyter_runtime'),('JUPYTER_DATA_DIR','.jupyter_data')]:os.environ[key]=str(HERE/name)
import nbformat
from nbclient import NotebookClient

def main():
    nb=nbformat.v4.new_notebook()
    nb.metadata={'kernelspec':{'display_name':'Python (project environment)','language':'python','name':'python3'},'language_info':{'name':'python','version':sys.version.split()[0]},'provenance_status':'UNVERIFIED','stage':'C'}
    nb.cells=[nbformat.v4.new_markdown_cell('''# Gold Relationships — relationships and forecasting readiness
**UNVERIFIED provenance | TradingView XAUUSD (OANDA-configured) daily close.**

Time Series derived gold close = source label + next calendar day at 17:00 New York. Historical availability remains unverified. External timings are documented clocks/proxies, never asserted historical release timestamps. All correlations use returns/changes. CPI stays monthly and COT weekly. No model, final target, random split or modification of earlier stages.

Lags are prespecified 0–5 on gold/month/report grids, keeping missing slots before shifting. Lag 0 is descriptive and positive lags are not certified leakage-safe. No iid significance claims; optional bootstrap, break and calendar-effect tests are not run.
'''),nbformat.v4.new_code_cell('''from pathlib import Path
import sys,json
repo=next((p for p in [Path.cwd(), *Path.cwd().parents] if (p/'src/quant/data').exists()), None)
assert repo is not None, 'Repository root not found'
sys.path.insert(0,str(repo/'EDA/Relationships'))
import relationships_analysis
results=relationships_analysis.run()
'''),nbformat.v4.new_markdown_cell('''## Timing and alignment audit
Each fresh external additive native change is assigned to the first gold UTC cutoff at/after its declared proxy clock, with proxy in `(previous gold close, current gold close]`. Multiple changes in an interval are summed only if every constituent exists. No fresh event means missing, not zero/carry. Actual availability remains blank because historical evidence is absent.

S&P/VIX use normal close proxies; real yield uses H.15 scheduled publication; DFF next-weekday 09:00 omits historical holidays; DXY day-end is an explicit stress assumption, with alternate clocks tested. Those proxies do not authenticate source data. External return start windows can differ from gold's start by intraday offsets.

Existing-wide source changes are looked up on their native calendars before selecting source dates; carried source returns may repeat. Never difference after removing Sundays. Shared-row comparisons control membership, not all interval/aggregation differences.
'''),nbformat.v4.new_code_cell('''import pandas as pd
from IPython.display import display,Markdown,Image
out=repo/'EDA/Relationships'
for name in ['External_Timing_Ledger.csv','Gold_External_Correlations.csv','Alignment_Sensitivity.csv','Clock_Proxy_Sensitivity.csv','CPI_Monthly_Alignment_Sensitivity.csv','Unavailable_Wide_Comparisons.csv']:
    print(name,'| UNVERIFIED provenance');display(pd.read_csv(out/name))
display(pd.read_csv(out/'Daily_Pair_Alignment_Audit.csv').head(12))
display(pd.read_csv(out/'CPI_Native_Monthly_Pairs.csv').head(8))
display(pd.read_csv(out/'COT_Native_Weekly_Pairs.csv').head(8))
'''),nbformat.v4.new_code_cell('''for name in ['Alignment_Methodology.md','EDA_Executive_Summary.md','Forecasting_Readiness_Report.md']:
    display(Markdown((out/name).read_text(encoding='utf-8')))
display(pd.read_csv(out/'Prespecified_Lag_Correlations.csv'))
display(pd.read_csv(out/'Findings_And_Recommendations.csv'))
'''),nbformat.v4.new_code_cell('''for name in results['figures']:
    display(Image(filename=str(out/'figures'/name)))
assert results['protected_inputs_unchanged']
assert not results['models_trained'] and not results['forecast_target_finalized']
print('Relationships computations executed. UNVERIFIED provenance/timing; critical availability clearance unresolved.')
''')]
    path=HERE/'Gold_Relationships.ipynb';nbformat.write(nb,path)
    try:NotebookClient(nb,timeout=300,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    finally:nbformat.write(nb,path)
    import pandas as pd
    import numpy as np
    assert not any(o.output_type=='error' for c in nb.cells if c.cell_type=='code' for o in c.outputs)
    r=json.loads((HERE/'Relationships_Results.json').read_text())
    corr=pd.read_csv(HERE/'Gold_External_Correlations.csv',float_precision='round_trip');panel=pd.read_csv(HERE/'Native_Daily_Changes_Panel.csv',float_precision='round_trip')
    for row in corr.itertuples():
        if row.feature in stage_features():d=panel[[row.feature,'gold_log_return_pct']].rename(columns={row.feature:'x'})
        elif row.feature=='cpi_mom':d=pd.read_csv(HERE/'CPI_Native_Monthly_Pairs.csv',float_precision='round_trip')
        else:
            d=pd.read_csv(HERE/'COT_Native_Weekly_Pairs.csv',float_precision='round_trip');d=d.loc[d.feature.eq(row.feature)]
        z=d[['x','gold_log_return_pct']].dropna();assert len(z)==row.n
        assert np.isclose(z.x.corr(z.gold_log_return_pct),row.pearson,atol=1e-12)
        assert np.isclose(z.x.corr(z.gold_log_return_pct,method='spearman'),row.spearman,atol=1e-12)
        assert row.carried_pair_count==0
    ev=pd.read_csv(HERE/'Native_Event_Clock_Audit.csv',float_precision='round_trip')
    event=pd.to_datetime(ev.event_clock_proxy_utc,utc=True);prev=pd.to_datetime(ev.previous_gold_close_utc,utc=True);end=pd.to_datetime(ev.gold_close_utc,utc=True)
    assert (event>prev).all() and (event<=end).all()
    assert ev.actual_historical_availability_utc.isna().all()
    for feature in stage_features():
        group=ev.loc[ev.feature.eq(feature)].groupby('source_label_date').change
        totals=group.sum().where(group.count().eq(group.size()))
        if feature in ['real_yield','fed_funds']:totals=totals.round(10)
        expected=panel.source_label_date.map(totals)
        assert np.allclose(expected,panel[feature],atol=1e-12,rtol=1e-12,equal_nan=True)
    rolling=pd.read_csv(HERE/'Rolling_Correlations.csv')
    assert rolling.pearson.dropna().abs().le(1+1e-9).all()
    lag=pd.read_csv(HERE/'Prespecified_Lag_Correlations.csv');assert set(lag.lag)==set(range(6)) and len(lag)==54
    for f in stage_features():
        for k in range(6):
            x=panel[f].shift(k);y=panel.gold_log_return_pct;z=pd.concat([x,y],axis=1).dropna()
            row=lag.loc[lag.feature.eq(f)&lag.lag.eq(k)].iloc[0];assert len(z)==row.n
            assert np.isclose(z.iloc[:,0].corr(z.iloc[:,1]),row.pearson,atol=1e-12)
    monthly=pd.read_csv(HERE/'CPI_Native_Monthly_Pairs.csv');weekly=pd.read_csv(HERE/'COT_Native_Weekly_Pairs.csv')
    assert monthly.period.is_unique and weekly[['feature','report_date']].duplicated().sum()==0
    assert monthly.actual_release_utc.isna().all() and weekly.actual_release_utc.isna().all()
    assert len(monthly)<130 and len(weekly)/2<530
    protected=json.loads((HERE/'Protected_Input_Hashes.json').read_text())['files']
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in protected.items())
    report=(HERE/'Gold_Relationships_Report.html').read_text(encoding='utf-8')
    assert all('figures/'+name in report and (HERE/'figures'/name).stat().st_size>1000 for name in r['figures'])
    assert np.allclose(corr.pearson,[x['pearson'] for x in r['correlations']])
    checks=dict(provenance_status='UNVERIFIED',notebook_executed=True,error_outputs=0,all_n_pearson_spearman_recomputed=True,
      event_proxy_windows_verified=True,native_event_change_aggregation_verified=True,historical_availability_not_fabricated=True,lag_grid_and_sample_counts_verified=True,
      cpi_cot_not_daily_expanded=True,native_correlations_have_no_carry=True,source_and_earlier_stage_hashes_unchanged=True,
      csv_json_report_consistent=True,all_figures_referenced=True,models_trained=False,target_or_horizon_finalized=False)
    (HERE/'Relationships_Verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8');print(json.dumps(checks,indent=2))

def stage_features():return ['silver','sp500','vix','dxy','real_yield','fed_funds']
if __name__=='__main__':main()
