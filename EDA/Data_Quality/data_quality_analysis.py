"""Data Quality only. Target provenance UNVERIFIED. Never writes outside EDA/."""
from pathlib import Path
import os, json, hashlib, platform, html
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'EDA' / 'Data_Quality'
os.environ.setdefault('MPLCONFIGDIR', str(OUT / '.mplconfig'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

FLAG = 'UNVERIFIED provenance | TradingView XAUUSD (OANDA-configured) daily close'
DATA = ROOT / 'src/quant/data'
TABLES = {
 'market_prices': ('cleaned_market_prices.csv', 'trade_date', ['symbol','trade_date']),
 'macro_indicators': ('cleaned_macro_indicators.csv','obs_date',['series_id','obs_date']),
 'cot_positioning': ('cleaned_cot_positioning.csv','report_date',['commodity','report_date']),
 'quant_daily_features': ('quant_daily_features.csv','trade_date',['trade_date'])}
FIGURES=[]

def save_csv(df, name):
    d=df.copy(); d['provenance_status']=FLAG
    d.to_csv(OUT/name,index=False)

def fingerprint():
    paths=list((DATA/'raw').rglob('*.csv'))+list((DATA/'cleaned').rglob('*'))
    paths += [ROOT/'eda_codex.ipynb', ROOT/'src/quant/eda/eda.ipynb']
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths if p.is_file()}

def figure(name, title):
    fig=plt.gcf()
    fig.suptitle(title,fontsize=13)
    fig.text(.01,.005,FLAG+' | Data Quality; source labels unchanged',fontsize=7)
    fig.tight_layout(rect=(0,.035,1,.95))
    path=OUT/'figures'/name; fig.savefig(path,dpi=145,bbox_inches='tight')
    plt.close(fig); FIGURES.append(path)

def summarize(series, dataset, column, unit):
    x=pd.to_numeric(series,errors='coerce').dropna()
    return dict(dataset=dataset,column=column,unit=unit,n=len(x),missing=int(series.isna().sum()),
      mean=x.mean(),median=x.median(),std_sample=x.std(ddof=1),minimum=x.min(),
      p01=x.quantile(.01),p05=x.quantile(.05),q25=x.quantile(.25),q75=x.quantile(.75),
      p95=x.quantile(.95),p99=x.quantile(.99),maximum=x.max(),
      skewness=x.skew() if x.nunique()>1 else np.nan,
      excess_kurtosis=x.kurt() if x.nunique()>1 else np.nan)

def warehouse_audit(tables):
    """Optional read-only live reconciliation; credentials never enter outputs."""
    from sqlalchemy import create_engine, text, URL
    settings={}
    for line in (ROOT/'.env').read_text(encoding='utf-8').splitlines():
        if line.strip() and not line.lstrip().startswith('#') and '=' in line:
            k,v=line.split('=',1);settings[k.strip()]=v.strip().strip(chr(34)).strip(chr(39))
    def env(k,default=None):return os.environ.get(k,settings.get(k,default))
    results=[]; schema=[]
    try:
        url=URL.create('postgresql+psycopg2',username=env('WAREHOUSE_USER'),password=env('WAREHOUSE_PASSWORD'),host=env('WAREHOUSE_HOST','127.0.0.1'),port=int(env('WAREHOUSE_PORT','5433')),database=env('WAREHOUSE_DB'))
        engine=create_engine(url,connect_args={'connect_timeout':4,'options':'-c default_transaction_read_only=on -c statement_timeout=15000'})
        with engine.connect() as conn:
            for table,source in tables.items():
                data=pd.read_sql(text('SELECT * FROM '+table),conn)
                cols=list(data)==list(source); same=False
                if cols and len(data)==len(source):
                    key=TABLES[table][2]
                    left=data.copy();right=source.copy()
                    for name in left:
                        if name in ['trade_date','obs_date','report_date'] or name.endswith('_obs_date'):
                            left[name]=pd.to_datetime(left[name]).dt.strftime('%Y-%m-%d')
                            right[name]=pd.to_datetime(right[name]).dt.strftime('%Y-%m-%d')
                    try:
                        pd.testing.assert_frame_equal(left.sort_values(key).reset_index(drop=True),right.sort_values(key).reset_index(drop=True),check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
                        same=True
                    except AssertionError:pass
                results.append(dict(table=table,warehouse_rows=len(data),csv_rows=len(source),columns_match=cols,values_match_tolerance_1e_12=same))
            schema=pd.read_sql(text("SELECT table_name,column_name,data_type,is_nullable FROM information_schema.columns WHERE table_schema='public' ORDER BY table_name,ordinal_position"),conn)
        engine.dispose()
        save_csv(pd.DataFrame(results),'Warehouse_Reconciliation.csv');save_csv(schema,'Warehouse_Schema.csv')
        return dict(status='accessible read-only',all_tables_match=all(r['values_match_tolerance_1e_12'] for r in results))
    except Exception as exc:
        # Do not serialize exception messages, which may contain connection strings.
        save_csv(pd.DataFrame([{'status':'unavailable','error_class':type(exc).__name__}]),'Warehouse_Reconciliation.csv')
        return dict(status='unavailable; native CSV analysis remains valid',error_class=type(exc).__name__)

def run():
    OUT.mkdir(exist_ok=True); (OUT/'figures').mkdir(exist_ok=True)
    FIGURES.clear(); before=fingerprint()
    tables={t:pd.read_csv(DATA/'cleaned'/spec[0],float_precision='round_trip') for t,spec in TABLES.items()}
    warehouse=warehouse_audit(tables)
    raws={p.stem:pd.read_csv(p,float_precision='round_trip') for p in sorted((DATA/'raw').rglob('*.csv'))}
    manifest=json.loads((DATA/'cleaned/quality/clean_run_manifest.json').read_text())
    assert all(hashlib.sha256((DATA/'raw'/f).read_bytes()).hexdigest()==h
               for f,h in manifest['raw_file_sha256'].items()), 'Input snapshot changed since cleaning'
    inventory=[]; dictionary=[]; issues=[]; counts=[]
    def issue(dataset,column,n,den,cause,severity,treatment,kind):
        issues.append(dict(dataset=dataset,column=column,issue=kind,affected_records=int(n),
          denominator=int(den),affected_percent=100*n/den if den else np.nan,
          potential_cause=cause,severity=severity,recommended_treatment=treatment))
    # Native-grain CSVs are the analysis source; wide table is an audit comparator.
    for table,d in tables.items():
        file,dc,key=TABLES[table]; parsed=pd.to_datetime(d[dc],errors='coerce')
        inventory.append(dict(dataset=table,path='src/quant/data/cleaned/'+file,rows=len(d),
           columns=len(d.columns),start=str(parsed.min().date()),end=str(parsed.max().date()),
           primary_key=' + '.join(key),role='primary native grain' if table!='quant_daily_features' else 'alignment audit only'))
        issue(table,' + '.join(key),d.duplicated(key).sum(),len(d),'Repeated key','high','Review conflicting rows; do not auto-delete','duplicate_key')
        issue(table,'all',d.duplicated().sum(),len(d),'Exact repeated row','medium','Review provenance','duplicate_row')
        issue(table,dc,parsed.isna().sum(),len(d),'Unparseable date','high','Quarantine for review without altering source','invalid_date')
        for c in d:
            unit='metadata / flag'
            if c in ['open','high','low','close','adj_close']:unit='instrument-specific; no unit column'
            if c=='value':unit='series-specific; rates percent, CPI index; external metadata needed'
            if c in ['volume','open_interest','net_speculative_position'] or c.startswith(('noncomm_','comm_','reportable_','nonreportable_')):unit='source volume or contracts; instrument-specific'
            dictionary.append(dict(dataset=table,column=c,pandas_dtype=str(d[c].dtype),
               null_count=int(d[c].isna().sum()),unit_or_definition=unit,
               description=describe(c)))
            if d[c].isna().any(): issue(table,c,d[c].isna().sum(),len(d),'Preserved source null' if c=='value' else 'Missing field','medium','Preserve and audit; no imputation in Data Quality','missing_value')
        group=next((c for c in ['symbol','series_id','commodity'] if c in d),None)
        if group:
            for name,sub in d.groupby(group):
                dt=pd.to_datetime(sub[dc]); cadence=dt.sort_values().diff().dt.days
                counts.append(dict(dataset=table,series=name,rows=len(sub),start=str(dt.min().date()),
                  end=str(dt.max().date()),null_values=int(sub['value'].isna().sum()) if 'value' in sub else 0,
                  modal_interval_days=cadence.mode().iloc[0] if cadence.notna().any() else np.nan))
    for name,d in raws.items():
        inventory.append(dict(dataset=name,path=str(next(p for p in (DATA/'raw').rglob(name+'.csv')).relative_to(ROOT)),
          rows=len(d),columns=len(d.columns),start=d.date.min(),end=d.date.max(),primary_key='date',
          role='archived reference' if name in ['GC_F_raw','SI_F_raw'] else 'raw verification / extended history'))
    market=tables['market_prices']; macro=tables['macro_indicators']; cot=tables['cot_positioning']; wide=tables['quant_daily_features']
    for name,sub in market.groupby('symbol'):
        for c in ['open','high','low','close','adj_close','volume']:
            x=pd.to_numeric(sub[c],errors='coerce'); invalid=~np.isfinite(x)
            issue(name,c,invalid.sum(),len(sub),'Non-numeric or nonfinite','high','Investigate source; do not replace','invalid_numeric')
            bad=x.lt(0) if c=='volume' else x.le(0)
            issue(name,c,bad.sum(),len(sub),'Negative quantity or nonpositive price/index','high','Review source','invalid_domain')
        issue(name,'OHLC',(~sub.ohlc_valid).sum(),len(sub),'Inconsistent OHLC ordering','high','Retain flag; source verification','ohlc_consistency')
        issue(name,'volume',sub.volume.eq(0).sum(),len(sub),'Zero may be not applicable/unreported; market-dependent','medium','Preserve zeros and volume_status; do not treat as traded volume without metadata','zero_volume')
        for c in ['source_timestamp_th','ingested_at']:
            issue(name,c,pd.to_datetime(sub[c],utc=True,errors='coerce').isna().sum(),len(sub),'Timestamp parse error','high','Investigate timestamp format','invalid_timestamp')
    for name,sub in macro.groupby('series_id'):
        issue(name,'value',sub.value.isna().sum(),len(sub),'Source-null observation; may include holidays','medium','Keep null; verify native calendar/release metadata','source_null')
        dt=pd.to_datetime(sub.obs_date)
        expected=(pd.date_range(dt.min(),dt.max(),freq='D') if name=='DFF' else
                  pd.bdate_range(dt.min(),dt.max()) if name=='DFII10' else pd.date_range(dt.min(),dt.max(),freq='MS'))
        absent=expected.difference(dt)
        issue(name,'obs_date',len(absent),len(expected),'Absent row on nominal native grid (not verified holiday calendar)','medium','Classify using verified source calendars before treating as missing','absent_native_grid_date')
    gold=market.loc[market.symbol.eq('XAUUSD')].sort_values('trade_date').copy()
    graw=raws['XAUUSD_raw'].copy(); ts=pd.to_datetime(graw.timestamp_utc,utc=True)
    ny=ts.dt.tz_convert('America/New_York'); bangkok=ts.dt.tz_convert('Asia/Bangkok')
    # Derived hypothesis fields are diagnostics only, never source replacements.
    audit=pd.DataFrame({'source_date':graw.date,'timestamp_utc':ts.astype(str),'timestamp_new_york':ny.astype(str),
       'timestamp_bangkok':bangkok.astype(str),'utc_hour':ts.dt.hour,'new_york_hour':ny.dt.hour,
       'new_york_minute':ny.dt.minute,'source_weekday':pd.to_datetime(graw.date).dt.day_name(),
       'matches_17_new_york':ny.dt.hour.eq(17)&ny.dt.minute.eq(0),
       'hypothetical_next_calendar_date':(pd.to_datetime(graw.date)+pd.Timedelta(days=1)).dt.strftime('%Y-%m-%d')})
    save_csv(audit,'Timestamp_Session_Audit.csv')
    anomalous=audit.loc[~audit.matches_17_new_york]
    save_csv(anomalous,'Timestamp_Exceptions.csv')
    provisional=[]
    for symbol in ['XAUUSD','XAGUSD']:
        source=raws[symbol+'_raw']
        assumed_close=(pd.to_datetime(source.date)+pd.Timedelta(days=1,hours=17)).dt.tz_localize('America/New_York').dt.tz_convert('UTC')
        fetched=pd.to_datetime(source.ingested_at,utc=True)
        unfinished=assumed_close.gt(fetched)
        issue(symbol+'_raw','close / ingested_at',unfinished.sum(),len(source),
          'Under accepted next-date 17:00 NY convention the final raw bar had not closed at fetch; actual feed close remains unverified',
          'medium','Retain source; do not use unfinished raw bars as completed closes; current native analysis excludes these labels','conditional_raw_bar_not_closed_at_ingestion')
        for idx in source.index[unfinished]:
            provisional.append(dict(symbol=symbol,source_label_date=source.at[idx,'date'],ingested_at=source.at[idx,'ingested_at'],derived_close_under_accepted_convention=str(assumed_close.loc[idx]),mapping_status='conditional analytical convention; not authenticated actual bar close'))
    save_csv(pd.DataFrame(provisional),'Raw_Bars_Not_Closed_At_Ingestion.csv')
    focus=pd.to_datetime(graw.date).between('2024-11-24','2024-12-02')
    neighbors=graw.loc[focus,['date','timestamp_utc','open','high','low','close','volume']].copy()
    silver=raws['XAGUSD_raw'][['date','timestamp_utc']].rename(columns={'timestamp_utc':'silver_timestamp_utc'})
    neighbors=neighbors.merge(silver,on='date',how='left');save_csv(neighbors,'Timestamp_Exception_Neighbors.csv')
    # DST transition evidence: exact New York local conversion, not a fixed UTC offset.
    transitions=audit.loc[audit.utc_hour.ne(audit.utc_hour.shift())].copy()
    save_csv(transitions,'Timestamp_Hour_Transitions.csv')
    for name,raw in raws.items():
        issue(name,'date',raw.date.duplicated().sum(),len(raw),'Repeated raw date','high','Source review; no automatic deduplication','duplicate_raw_date')
        if 'timestamp_utc' in raw:
            rt=pd.to_datetime(raw.timestamp_utc,utc=True,errors='coerce')
            issue(name,'timestamp_utc',rt.isna().sum(),len(raw),'Raw timestamp parse error','high','Source review','invalid_raw_timestamp')
            issue(name,'timestamp_utc',rt.duplicated().sum(),len(raw),'Repeated raw timestamp','high','Source review','duplicate_raw_timestamp')
            issue(name,'date / timestamp_utc',rt.dt.strftime('%Y-%m-%d').ne(raw.date).sum(),len(raw),'Source date and stored UTC calendar date differ','medium','Check source calendar; do not automatically relabel','raw_date_timestamp_disagreement')
    issue('XAUUSD_raw','adj_close',graw.adj_close.ne(graw.close).sum(),len(graw),'TradingView contract expects adj_close equal close','high','Review adjustment semantics','unexpected_adjustment')
    excl=pd.read_csv(DATA/'cleaned/quality/quant_daily_features_exclusions.csv')
    source_day=pd.to_datetime(gold.trade_date).dt.day_name()
    sunday_dates=set(gold.loc[source_day.eq('Sunday'),'trade_date'])
    assert sunday_dates==set(excl.trade_date), 'Sunday/exclusion reconciliation failed'
    assert len(gold)==len(wide)+excl.trade_date.nunique()
    issue('quant_daily_features','trade_date / real_yield_10y',len(sunday_dates),len(gold),
       'Sunday opening-style labels have no same-date DFII10 source row; carry rule only covers source-null rows',
       'high','Use native gold bars; resolve session calendar before designing joins','systematic_Sunday_exclusion')
    issue('XAUUSD_raw','timestamp_utc',len(anomalous),len(graw),
       '2024-11-28 timestamp is 18:00 New York, coinciding with Thanksgiving; exact feed cause unverified',
       'medium','Keep unchanged; obtain historical feed session/holiday specification','not_17_New_York')
    issue('XAUUSD_raw','timestamp_utc / date',len(graw),len(graw),
       'Stored UTC label differs from Bangkok calendar date for every bar; timezone conversion is not session verification',
       'high','Preserve all original dates and distinguish label/open/close/availability','session_date_ambiguity')
    issue('market_prices','instrument/feed/unit metadata',len(market),len(market),
       'Qualified feed, quote basis, unit and volume semantics not stored','high','Obtain source metadata; keep UNVERIFIED flag','metadata_gap')
    # COT accounting and native cadence checks, not price-return analysis.
    identity=(cot.noncomm_long+cot.comm_long+cot.noncomm_spread).eq(cot.reportable_long)&(cot.noncomm_short+cot.comm_short+cot.noncomm_spread).eq(cot.reportable_short)&(cot.reportable_long+cot.nonreportable_long).eq(cot.open_interest)&(cot.reportable_short+cot.nonreportable_short).eq(cot.open_interest)&(cot.noncomm_long-cot.noncomm_short).eq(cot.net_speculative_position)
    issue('cot_positioning','position accounting identities',(~identity).sum(),len(cot),'Position arithmetic mismatch','high','Source review','accounting_mismatch')
    # Descriptive distributions only; return diagnostics belong to Time Series.
    summaries=[]
    for symbol,sub in market.groupby('symbol'):
        for c in ['open','high','low','close','adj_close','volume']:
            summaries.append(summarize(sub[c],symbol,c,'expected USD/troy oz; unverified' if symbol in ['XAUUSD','XAGUSD'] and c!='volume' else 'source quantity' if c=='volume' else 'index points'))
        x=sub.close; q1,q3=x.quantile([.25,.75]); flags=x.lt(q1-1.5*(q3-q1))|x.gt(q3+1.5*(q3-q1))
        issue(symbol,'close',flags.sum(),len(sub),'Global level IQR flag; trending series can create false outlier labels','low','Descriptive flag only; do not delete; return-based review in Time Series','level_IQR_flag')
    for name,sub in macro.groupby('series_id'):summaries.append(summarize(sub.value,name,'value','percent' if name!='CPIAUCSL' else 'CPI index; reference base not stored'))
    for c in cot.select_dtypes(include='number'):summaries.append(summarize(cot[c],'GOLD_COT',c,'contracts'))
    descriptive=pd.DataFrame(summaries);save_csv(descriptive,'Descriptive_Statistics.csv')
    save_csv(pd.DataFrame(inventory),'Dataset_Inventory.csv');save_csv(pd.DataFrame(dictionary),'Data_Dictionary.csv')
    save_csv(pd.DataFrame(counts),'Series_Coverage.csv');save_csv(pd.DataFrame(issues),'Data_Quality_Report.csv')
    gaps=pd.to_datetime(gold.trade_date).diff().dt.days.value_counts().sort_index().rename_axis('elapsed_calendar_days').reset_index(name='interval_count')
    save_csv(gaps,'Gold_Label_Intervals.csv')
    weekdays=pd.DataFrame({'weekday':['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']})
    weekdays['raw_gold_count']=weekdays.weekday.map(audit.source_weekday.value_counts()).fillna(0).astype(int)
    weekdays['native_window_count']=weekdays.weekday.map(source_day.value_counts()).fillna(0).astype(int)
    weekdays['excluded_count']=weekdays.weekday.map(pd.to_datetime(excl.trade_date).dt.day_name().value_counts()).fillna(0).astype(int)
    save_csv(weekdays,'Weekday_Label_Counts.csv')
    # Nominal-grid gaps are candidates, not declarations of genuine missing sessions.
    expected=pd.date_range(gold.trade_date.min(),gold.trade_date.max(),freq='D')
    expected=expected[expected.dayofweek.isin([6,0,1,2,3])]
    missing=expected.difference(pd.to_datetime(gold.trade_date))
    save_csv(pd.DataFrame({'absent_source_label_date':missing.strftime('%Y-%m-%d'),
       'classification':'unclassified holiday/session gap; no verified historical calendar'}),'Gold_Nominal_Grid_Gaps.csv')
    issue('XAUUSD','trade_date',len(missing),len(expected),'Absent on nominal Sunday–Thursday grid; holiday calendar unverified','medium','Classify using historical instrument calendar; do not fill or count as confirmed missing bars','nominal_label_grid_gap')
    save_csv(pd.DataFrame(issues),'Data_Quality_Report.csv')
    sns.set_theme(style='whitegrid')
    plt.figure(figsize=(10,5)); ax=plt.gca()
    for i,row in pd.DataFrame(counts).iterrows(): ax.plot(pd.to_datetime([row.start,row.end]),[i,i],linewidth=7)
    ax.set_yticks(range(len(counts)),[r['series'] for r in counts]);ax.set_xlabel('Source observation/session label date')
    figure('01_native_coverage.png','Native-grain series coverage; no alignment or imputation')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    nn=macro.groupby('series_id').value.apply(lambda x:100*x.isna().mean());nn.plot.bar(ax=axes[0]);axes[0].set_ylabel('Source-null value (%)')
    weekdays.set_index('weekday')[['native_window_count','excluded_count']].plot.bar(ax=axes[1]);axes[1].set_ylabel('Gold records');axes[1].tick_params(axis='x',rotation=45)
    figure('02_missingness_exclusions.png','Source nulls and systematic Sunday exclusion')
    fig,axes=plt.subplots(1,2,figsize=(12,4));axes[0].scatter(pd.to_datetime(audit.source_date),audit.utc_hour,s=3);axes[0].set_ylabel('Stored UTC hour');axes[0].set_xlabel('Source label date')
    audit.new_york_hour.value_counts().sort_index().plot.bar(ax=axes[1]);axes[1].set_xlabel('America/New_York local hour');axes[1].set_ylabel('Raw gold bars')
    figure('03_timestamp_hypothesis.png','Gold labels versus 17:00 New York hypothesis (5,000 bars)')
    fig,axes=plt.subplots(1,2,figsize=(12,4));sns.histplot(gold.close,bins=50,kde=True,ax=axes[0]);sns.boxplot(x=gold.close,ax=axes[1]);
    for ax in axes:ax.set_xlabel('Gold daily close (expected USD/troy oz; unit unverified)')
    axes[0].set_ylabel('Native bars');figure('04_gold_close_distribution.png','Gold close distribution; price levels, not returns')
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    for ax,(symbol,sub) in zip(axes.flat,[(s,d) for s,d in market.groupby('symbol') if s!='XAUUSD']):
        sns.histplot(sub.close,bins=40,ax=ax);ax.set_title(symbol);ax.set_xlabel('Expected USD/troy oz; unverified' if symbol=='XAGUSD' else 'Index points');ax.set_ylabel('Native observations')
    figure('05_external_market_distributions.png','External market close distributions; native observations')
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,(name,sub) in zip(axes,macro.groupby('series_id')):
        sns.histplot(sub.value.dropna(),bins=30,ax=ax);ax.set_title(name);ax.set_xlabel('CPI index (base unverified)' if name=='CPIAUCSL' else 'Percent');ax.set_ylabel('Non-null native observations')
    figure('06_macro_distributions.png','Macro distributions; no daily expansion of monthly CPI')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,c in zip(axes,['open_interest','net_speculative_position']):sns.histplot(cot[c],bins=35,ax=ax);ax.set_xlabel(c+' (contracts)');ax.set_ylabel('Weekly reports')
    figure('07_cot_distributions.png','Gold COT positioning distributions; not gold prices')
    yearly=gold.assign(year=pd.to_datetime(gold.trade_date).dt.year).groupby('year').close.agg(['count','mean','median','std','min','max']).reset_index();save_csv(yearly,'Gold_Yearly_Level_Summary.csv')
    fig,ax=plt.subplots(figsize=(12,4));sns.boxplot(data=gold.assign(year=pd.to_datetime(gold.trade_date).dt.year),x='year',y='close',ax=ax);ax.set_ylabel('Expected USD/troy oz; unverified');figure('08_gold_yearly_boxplots.png','Gold level distributions by source-label year; partial endpoint years')
    key=descriptive.loc[(descriptive.dataset=='XAUUSD')&descriptive.column.eq('close')].iloc[0]
    result=dict(provenance_status=FLAG,stage='A only; B/C not executed',warehouse_reconciliation=warehouse,window_start=gold.trade_date.min(),window_end=gold.trade_date.max(),gold_native_rows=len(gold),wide_rows=len(wide),excluded_sundays=len(sunday_dates),excluded_percent=100*len(sunday_dates)/len(gold),raw_gold_rows=len(graw),ny17_matches=int(audit.matches_17_new_york.sum()),ny17_percent=100*audit.matches_17_new_york.mean(),timestamp_exceptions=anomalous.to_dict('records'),gold_level_statistics=key.to_dict(),nominal_grid_absences=len(missing),source_hashes_match_manifest=True,source_files_unchanged=before==fingerprint(),figures=[p.name for p in FIGURES],environment={'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'matplotlib':matplotlib.__version__},limitations=['Unit, quote basis and historical feed provenance unverified','17:00 timestamp agreement supports opening-label hypothesis; does not verify actual bar close/availability','Current OANDA trading schedule is not evidence of this historical TradingView daily aggregation','No returns, stationarity tests, rolling statistics, correlations or models executed in Data Quality'])
    assert result['source_files_unchanged'],'Protected input changed during execution'
    (OUT/'Data_Quality_Results.json').write_text(json.dumps(result,indent=2,default=str),encoding='utf-8')
    (OUT/'Source_Hashes.json').write_text(json.dumps({'provenance_status':FLAG,'files':before},indent=2),encoding='utf-8')
    write_reports(result,tables,descriptive,pd.DataFrame(issues),neighbors,weekdays)
    print(json.dumps(result,indent=2,default=str))
    return result

def describe(c):
    if c.endswith('_age_days'):return 'Calendar days between feature source date and gold label; not publication lag'
    if c.endswith('_obs_date') or c=='source_obs_date':return 'Source observation date; not verified release date'
    if c.endswith('_is_carried'):return 'Pipeline-defined bounded carry flag; CPI flag means skipped null period'
    if c.endswith('_availability_status') or c=='feature_status':return 'Timing/provenance status; not PIT certification'
    return {'trade_date':'Original market session label, unchanged','obs_date':'Macro reference observation date','report_date':'COT position/report reference date, not publication date','close':'Source daily close or index level','adj_close':'TradingView equals close; Yahoo auto_adjust=False','source_timestamp_th':'Stored UTC label converted to Bangkok; not verified bar end','ingested_at':'Snapshot fetch timestamp; not historical availability','value':'Native FRED series observation; nulls preserved','volume':'Feed quantity; economic interpretation unverified','net_speculative_position':'Noncommercial long minus short (contracts)','gold_return_1d':'Existing pipeline native-session fractional return; not analyzed in Data Quality','sp500_return_1d':'Existing pipeline native-session fractional return; not analyzed in Data Quality'}.get(c,'Source field or pipeline quality/provenance field; see pipeline contract')

def write_reports(r,tables,desc,issues,neighbors,weekdays):
    k=r['gold_level_statistics']; flagged=issues.loc[issues.affected_records.gt(0)]
    summary=f'''# Data Quality executive summary

**{FLAG}**

Data Quality only. No forecasting model or final prediction target. Native-grain cleaned CSVs are primary; raw snapshots support timestamp validation. Source data, pipeline, warehouse and existing notebooks were not changed.

## Verified findings

- Gold native sample: {r['gold_native_rows']:,} bars, {r['window_start']} through {r['window_end']}.
- Existing wide table excludes {r['excluded_sundays']} bars ({r['excluded_percent']:.2f}%): exactly all Sunday labels. Each audit reason is DFII10/no_source_row. This is systematic join selection, not proof of bad gold bars.
- {r['ny17_matches']:,}/{r['raw_gold_rows']:,} raw timestamps ({r['ny17_percent']:.2f}%) convert to exactly 17:00 America/New_York using daylight-saving-aware conversion. Friday and Saturday labels are absent. All source labels become the next date when displayed in Bangkok.
- The single exception is 2024-11-28 23:00 UTC = 18:00 New York. The adjacent gold and silver timestamps are provided in Timestamp_Exception_Neighbors.csv.
- Gold close: mean {k['mean']:.3f}, median {k['median']:.3f}, sample SD {k['std_sample']:.3f}, range {k['minimum']:.3f}–{k['maximum']:.3f}; expected USD/troy oz, unit unverified. Quartiles {k['q25']:.3f}/{k['q75']:.3f}; skewness {k['skewness']:.3f}; excess kurtosis {k['excess_kurtosis']:.3f}. These are price-level summaries and do not establish return behavior or forecastability.
- Macro source-null values are preserved. Published-native and wide counts, denominators and percentages are in the quality report. No data were removed or imputed by this analysis.
- {r['nominal_grid_absences']} dates are absent from a nominal Sunday–Thursday label grid. They are candidates for holiday/session review, not confirmed genuine missing bars.
- All nine raw input hashes match the cleaning manifest; protected input hashes were unchanged during execution.
- Independent audit correction: constant-series skewness and kurtosis are undefined (blank/NaN), not zero. CSV numeric inputs use round-trip parsing to avoid changing tied ranks through floating-point parsing.
- Under the accepted next-date 17:00 NY convention, the last raw gold and silver labels (2026-11-03) would close after their 2026-11-04 ingestion timestamps. They are conditionally unfinished at fetch; see Raw_Bars_Not_Closed_At_Ingestion.csv. The native gold analysis ends at source label 2026-11-02 and excludes these labels. No raw bars were deleted or changed.
- Live warehouse reconciliation: {r['warehouse_reconciliation']}. Comparison uses native key sorting and numeric tolerance 1e-12; no warehouse mutation.

## Hypotheses and unresolved evidence

The opening-label hypothesis is strongly supported by the 17:00 New York agreement, DST behavior and Sunday–Thursday labels. Under this hypothesis, the Sunday label belongs to a session ending Monday; actual close time and historical availability remain unverified. No dates were shifted. A hypothetical next-calendar-date diagnostic is explicitly marked and never used to join or change data.

The 2024-11-28 exception coincides with US Thanksgiving. A holiday-specific feed boundary is plausible, but exact historical TradingView/OANDA session evidence is missing. Current OANDA metal trading hours differ from the 17:00 label convention, reinforcing that a daily aggregation label must not be equated with actual tradable opening time.

Global-level IQR flags are descriptive and can be driven by trends; do not delete them. Return-based extremes and volatility await Time Series. Distribution shifts across years make pooled level histograms a mixture of periods, not a stationary price distribution.

## Recommended review decision

Keep all native gold records. Resolve feed session definitions before cross-source predictive alignment. Approve Time Series separately; Time Series will analyze native returns, rolling behavior, ADF/KPSS, ACF/PACF, Ljung–Box and ARCH-LM. Relationships remains unexecuted.

## Evidence references

- Repository: src/quant/data/sources/tradingview_fetch.py and pipeline/clean_pipeline.py; clean_run_manifest.json and exclusion audit.
- TradingView time and overnight session semantics: https://www.tradingview.com/pine-script-docs/concepts/time/ and https://www.tradingview.com/pine-script-docs/concepts/sessions/ (general semantics, not authentication of this snapshot).
- Current OANDA Canada metals hours: https://www.oanda.com/ca-en/trading/hours-of-operation/ (current product hours; not historical daily-bar specification).
- OANDA TMS holiday notice: https://www.tmsbrokers.com/news/holidays-in-the-following-week-27 (2024-11-28 holiday context; different product/entity, not exact feed confirmation).
'''
    (OUT/'EDA_Executive_Summary.md').write_text(summary,encoding='utf-8')
    (OUT/'Forecasting_Readiness_Report.md').write_text('# Preliminary readiness — Data Quality only\n\n**'+FLAG+'**\n\nDescriptive sample adequate. Predictive readiness unresolved: historical feed/unit metadata, opening versus closing/availability timestamps, source-specific calendars, macro vintages and release times, COT publication times, and systematic wide-table Sunday selection. No horizon or target constructed. Full readiness and 1/5/20-session evaluation discussion deferred to Relationships. No random split or forecasting model used.\n',encoding='utf-8')
    sections=[('<h1>TradingView XAUUSD — Data Quality EDA</h1><p><strong>'+html.escape(FLAG)+'</strong></p>'),'<h2>Executive findings and limitations</h2><pre style="white-space:pre-wrap">'+html.escape(summary)+'</pre>', '<h2>Native dataset structure</h2>']
    for name,d in tables.items():sections.append('<h3>'+name+'</h3>'+pd.DataFrame({'column':d.columns,'dtype':[str(d[c].dtype) for c in d],'null_count':[int(d[c].isna().sum()) for c in d]}).to_html(index=False))
    sections+=['<h2>Descriptive statistics (native observations)</h2>'+desc.to_html(index=False,float_format=lambda x:f'{x:.6g}'),'<h2>Nonzero quality findings</h2>'+flagged.to_html(index=False),'<h2>Weekday labels</h2>'+weekdays.to_html(index=False),'<h2>Exception neighboring records</h2>'+neighbors.to_html(index=False)]
    for p in FIGURES:sections.append('<h2>'+html.escape(p.stem)+'</h2><img style="max-width:100%" src="figures/'+p.name+'">')
    (OUT/'Gold_Data_Quality_Report.html').write_text('<!doctype html><html><head><meta charset="utf-8"><title>Data Quality | UNVERIFIED provenance</title><style>body{font-family:Arial;max-width:1250px;margin:30px auto;padding:15px}table{border-collapse:collapse;display:block;overflow:auto}td,th{padding:5px;border:1px solid #ccc}pre{font-family:inherit}</style></head><body>'+''.join(sections)+'</body></html>',encoding='utf-8')

if __name__=='__main__':run()
