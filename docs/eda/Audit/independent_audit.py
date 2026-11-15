LAYOUT={'A':'Data_Quality','B':'Time_Series','C':'Relationships'}
"""Independent source-first audit. UNVERIFIED provenance. Writes only EDA/."""
from pathlib import Path
from datetime import datetime,date,time,timedelta,timezone
from zoneinfo import ZoneInfo
from bisect import bisect_left
import json,hashlib,zipfile,sys,warnings,re,ast,platform
import numpy as np
import pandas as pd
from scipy import stats,linalg
from statsmodels.tsa.stattools import adfuller,kpss
from statsmodels.stats.diagnostic import het_arch

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DATA=ROOT/'src/quant/data'
NY=ZoneInfo('America/New_York');UTC=timezone.utc
FLAG='UNVERIFIED provenance | TradingView XAUUSD (OANDA-configured) daily close'
CHECKS=[]

def read(p):return pd.read_csv(p,float_precision='round_trip')
def save(d,name):
    d=d.copy();d['provenance_status']=FLAG;d.to_csv(HERE/name,index=False)
def check(name,ok,evidence,category='numerical',severity='High',status=None):
    CHECKS.append(dict(check=name,category=category,status=status or ('PASS' if ok else 'FAIL'),severity=severity,evidence=str(evidence)))
def equal(a,b,atol=1e-9):return bool(np.allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),atol=atol,rtol=1e-7,equal_nan=True))
def hashfile(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def baseline():
    archive=HERE/'Original_Deliverables.zip'
    if archive.exists():raise RuntimeError('Original audit baseline already exists; preserve it')
    paths=[p for p in (ROOT/'EDA').rglob('*') if p.is_file() and HERE not in p.parents and not any(s.startswith('.') or s=='__pycache__' for s in p.relative_to(ROOT/'EDA').parts)]
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in paths:z.write(p,str(p.relative_to(ROOT)))
    protected=list(DATA.rglob('*'))+[ROOT/'docker-compose.yml',ROOT/'pyproject.toml',ROOT/'uv.lock',ROOT/'eda_codex.ipynb',ROOT/'src/quant/eda/eda.ipynb']+list((ROOT/'dags').glob('*.py'))
    source={str(p.relative_to(ROOT)):hashfile(p) for p in protected if p.is_file() and '__pycache__' not in p.parts}
    (HERE/'Pre_Audit_Source_Hashes.json').write_text(json.dumps({'provenance_status':FLAG,'files':source},indent=2),encoding='utf-8')
    print('Archived',len(paths),'original EDA files; protected',len(source),'source files')

def coefficient(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float);valid=np.isfinite(x)&np.isfinite(y);x=x[valid];y=y[valid]
    if len(x)<3 or np.ptp(x)==0 or np.ptp(y)==0:return len(x),np.nan,np.nan
    return len(x),float(np.corrcoef(x,y)[0,1]),float(np.corrcoef(stats.rankdata(x),stats.rankdata(y))[0,1])

def independent_sessions(market):
    gold=market.loc[market.symbol.eq('XAUUSD')].sort_values('trade_date').reset_index(drop=True)
    closes=[datetime.combine(date.fromisoformat(label)+timedelta(days=1),time(17),tzinfo=NY).astimezone(UTC) for label in gold.trade_date]
    p=gold.close.to_numpy(float);ret=np.r_[np.nan,np.log(p[1:]/p[:-1])]
    return gold,closes,ret

def event_panel(gold,closes,market,macro,feature,alternative=False):
    symbols={'silver':'XAGUSD','sp500':'^GSPC','vix':'^VIX','dxy':'DX-Y.NYB','real_yield':'DFII10','fed_funds':'DFF'}
    rate=feature in ['real_yield','fed_funds'];symbol=symbols[feature]
    d=macro.loc[macro.series_id.eq(symbol)].sort_values('obs_date') if rate else market.loc[market.symbol.eq(symbol)].sort_values('trade_date')
    dates=d.obs_date.tolist() if rate else d.trade_date.tolist();values=d.value.to_numpy(float) if rate else d.close.to_numpy(float)
    changes=np.r_[np.nan,np.diff(values)] if rate or feature=='vix' else np.r_[np.nan,100*np.log(values[1:]/values[:-1])]
    if rate:changes=np.round(changes,10)
    buckets={};details=[]
    for label,change in zip(dates,changes):
        day=date.fromisoformat(label)
        if alternative and feature=='dxy':h,m=17,0
        elif alternative:day+=timedelta(days=1);h,m=23,59
        elif feature=='silver':day+=timedelta(days=1);h,m=17,0
        elif feature=='sp500':h,m=16,0
        elif feature in ['vix','real_yield']:h,m=16,15
        elif feature=='dxy':h,m=23,59
        else:
            day+=timedelta(days=1)
            while day.weekday()>=5:day+=timedelta(days=1)
            h,m=9,0
        instant=datetime.combine(day,time(h,m),tzinfo=NY).astimezone(UTC)
        i=bisect_left(closes,instant)
        if i==0 or i>=len(closes) or instant<=closes[i-1]:continue
        buckets.setdefault(i,[]).append(change)
        details.append(dict(feature=feature,scenario='alternative' if alternative else 'baseline',source_reference_date=label,event_clock_proxy_utc=instant.isoformat(),gold_label=gold.trade_date.iloc[i],gold_close_utc=closes[i].isoformat(),change=change,actual_availability='UNKNOWN'))
    result=np.full(len(gold),np.nan)
    for i,values in buckets.items():
        if np.isfinite(values).all():result[i]=round(float(np.sum(values)),10) if rate else np.sum(values)
    return result,pd.DataFrame(details)

def verify():
    CHECKS.clear();market=read(DATA/'cleaned/cleaned_market_prices.csv');macro=read(DATA/'cleaned/cleaned_macro_indicators.csv');cot=read(DATA/'cleaned/cleaned_cot_positioning.csv');wide=read(DATA/'cleaned/quant_daily_features.csv')
    gold,closes,ret=independent_sessions(market);y=100*ret
    raw=read(DATA/'raw/XAUUSD_raw.csv');source_times=[datetime.fromisoformat(x).astimezone(NY) for x in raw.timestamp_utc]
    opening_matches=sum(t.hour==17 and t.minute==0 for t in source_times)
    check('Gold opening-label arithmetic',opening_matches==4999,f'{opening_matches}/{len(raw)} at 17:00 NY; one exception 2024-11-28 18:00','target')
    check('Configured symbol/source',set(raw.symbol)=={'XAUUSD'} and set(raw.source)=={'tradingview'},'Source-first CSV metadata agrees; connector defaults OANDA; exchange identity not retained','target')
    check('Historical qualified feed, quote basis and USD/troy-ounce specification',False,'No per-record exchange/feed, quote basis or unit metadata in source snapshot','target','High','NOT TESTABLE')
    check('True historical bar close including early closes',False,'Next-calendar-day 17:00 NY is accepted analytical mapping, not authenticated source close','target','High','NOT TESTABLE')
    q=read(ROOT/'EDA/Data_Quality/Data_Quality_Report.csv')
    raw_sources={path.stem:read(path) for path in (DATA/'raw').rglob('*.csv')}
    countmatch=[];pctmatch=[]
    table_specs={'market_prices':(market,'trade_date',['symbol','trade_date']),'macro_indicators':(macro,'obs_date',['series_id','obs_date']),'cot_positioning':(cot,'report_date',['commodity','report_date']),'quant_daily_features':(wide,'trade_date',['trade_date'])}
    for name,(d,dc,key) in table_specs.items():
        check(name+' native schema/date/key integrity',pd.to_datetime(d[dc],errors='coerce').notna().all() and not d.duplicated(key).any(),f'n={len(d)}; key={key}; range={d[dc].min()}..{d[dc].max()}','quality')
    for row in q.itertuples():
        pctmatch.append(np.isclose(row.affected_percent,100*row.affected_records/row.denominator) if row.denominator else np.isnan(row.affected_percent))
        n=None
        if row.dataset in table_specs:
            d,dc,key=table_specs[row.dataset]
            if row.issue=='duplicate_key':n=d.duplicated(key).sum()
            elif row.issue=='duplicate_row':n=d.duplicated().sum()
            elif row.issue=='invalid_date':n=pd.to_datetime(d[dc],errors='coerce').isna().sum()
            elif row.issue=='missing_value':n=d[row.column].isna().sum()
        elif row.dataset in set(market.symbol):
            d=market.loc[market.symbol.eq(row.dataset)]
            if row.issue=='zero_volume':n=d.volume.eq(0).sum()
            elif row.issue=='invalid_numeric':n=(~np.isfinite(d[row.column])).sum()
            elif row.issue=='invalid_domain':n=(d[row.column]<0).sum() if row.column=='volume' else (d[row.column]<=0).sum()
            elif row.issue=='ohlc_consistency':n=((d.high<d[['open','low','close']].max(axis=1))|(d.low>d[['open','high','close']].min(axis=1))).sum()
            elif row.issue=='invalid_timestamp':n=pd.to_datetime(d[row.column],utc=True,errors='coerce').isna().sum()
            elif row.issue=='level_IQR_flag':
                lo,hi=np.quantile(d.close,[.25,.75]);n=((d.close<lo-1.5*(hi-lo))|(d.close>hi+1.5*(hi-lo))).sum()
        elif row.dataset in set(macro.series_id):
            sub=macro.loc[macro.series_id.eq(row.dataset)]
            if row.issue=='source_null':n=sub.value.isna().sum()
            elif row.issue=='absent_native_grid_date':
                dt=pd.to_datetime(sub.obs_date)
                grid=pd.date_range(dt.min(),dt.max(),freq='D' if row.dataset=='DFF' else 'B' if row.dataset=='DFII10' else 'MS')
                n=len(grid.difference(dt))
        elif row.dataset in raw_sources:
            sub=raw_sources[row.dataset]
            if row.issue=='duplicate_raw_date':n=sub.date.duplicated().sum()
            elif row.issue=='invalid_raw_timestamp':n=pd.to_datetime(sub.timestamp_utc,utc=True,errors='coerce').isna().sum()
            elif row.issue=='duplicate_raw_timestamp':n=pd.to_datetime(sub.timestamp_utc,utc=True).duplicated().sum()
            elif row.issue=='raw_date_timestamp_disagreement':n=pd.to_datetime(sub.timestamp_utc,utc=True).dt.strftime('%Y-%m-%d').ne(sub.date).sum()
            elif row.issue=='unexpected_adjustment':n=sub.adj_close.ne(sub.close).sum()
            elif row.issue=='not_17_New_York':n=len(raw)-opening_matches
            elif row.issue=='session_date_ambiguity':n=pd.to_datetime(sub.timestamp_utc,utc=True).dt.tz_convert('Asia/Bangkok').dt.strftime('%Y-%m-%d').ne(sub.date).sum()
            elif row.issue=='conditional_raw_bar_not_closed_at_ingestion':
                mapped=[datetime.combine(date.fromisoformat(d)+timedelta(days=1),time(17),tzinfo=NY).astimezone(UTC) for d in sub.date]
                n=sum(t>datetime.fromisoformat(fetched) for t,fetched in zip(mapped,sub.ingested_at))
        if row.issue=='systematic_Sunday_exclusion':n=sum(date.fromisoformat(v).weekday()==6 for v in gold.trade_date)
        if row.issue=='metadata_gap':n=len(market) if not {'currency','unit','exchange','quote_basis'}.issubset(market.columns) else 0
        if row.issue=='nominal_label_grid_gap':
            grid=pd.date_range(gold.trade_date.min(),gold.trade_date.max(),freq='D');grid=grid[grid.dayofweek.isin([6,0,1,2,3])]
            n=len(grid.difference(pd.to_datetime(gold.trade_date)))
        if row.issue=='accounting_mismatch':
            valid=(cot.noncomm_long+cot.comm_long+cot.noncomm_spread).eq(cot.reportable_long)&(cot.noncomm_short+cot.comm_short+cot.noncomm_spread).eq(cot.reportable_short)&(cot.reportable_long+cot.nonreportable_long).eq(cot.open_interest)&(cot.reportable_short+cot.nonreportable_short).eq(cot.open_interest)&(cot.noncomm_long-cot.noncomm_short).eq(cot.net_speculative_position)
            n=(~valid).sum()
        if n is not None:countmatch.append(n==row.affected_records)
    check('Quality count recomputation',all(countmatch),f'{len(countmatch)} count rows independently recalculated; remaining mechanism/metadata rows inspected separately','quality')
    check('Quality percentages and denominators',all(pctmatch),f'{len(pctmatch)} reported percentages checked; issue rows overlap and must not be summed','quality')
    exclusions=read(DATA/'cleaned/quality/quant_daily_features_exclusions.csv');sundays={d for d in gold.trade_date if date.fromisoformat(d).weekday()==6}
    check('Sunday exclusions',sundays==set(exclusions.trade_date) and len(gold)==len(wide)+len(sundays),f'{len(sundays)} / {len(gold)} = {100*len(sundays)/len(gold):.8f}%; no source-date correction justified','quality')
    raw_by_label=raw.set_index('date')
    check('Native gold bars completed before fetch under accepted mapping',all(t<=datetime.fromisoformat(raw_by_label.loc[label,'ingested_at']) for label,t in zip(gold.trade_date,closes)), 'The native analysis excludes source label 2026-11-03, conditionally unfinished at fetch under the accepted 17:00 NY convention; actual close remains unverified','quality')
    check('Holidays versus truly missing bars',False,'28 nominal Sunday–Thursday grid absences; historical instrument calendar absent; classification remains unverified','quality','Medium','NOT TESTABLE')
    descriptive=read(ROOT/'EDA/Data_Quality/Descriptive_Statistics.csv');desccheck=[]
    for row in descriptive.itertuples():
        if row.dataset in set(market.symbol):x=market.loc[market.symbol.eq(row.dataset),row.column].dropna().to_numpy(float)
        elif row.dataset in set(macro.series_id):x=macro.loc[macro.series_id.eq(row.dataset),'value'].dropna().to_numpy(float)
        else:x=cot[row.column].dropna().to_numpy(float)
        want=[np.mean(x),np.median(x),np.std(x,ddof=1),np.min(x),np.max(x),stats.skew(x,bias=False),stats.kurtosis(x,bias=False,fisher=True)]
        got=[row.mean,row.median,row.std_sample,row.minimum,row.maximum,row.skewness,row.excess_kurtosis]
        desccheck.append(equal(want,got))
        desccheck.append(equal(np.quantile(x,[.01,.05,.25,.75,.95,.99]),[row.p01,row.p05,row.q25,row.q75,row.p95,row.p99]))
    check('Data Quality descriptive statistics',all(desccheck),f'{len(descriptive)} source series/columns; NumPy quantiles/SD and SciPy unbiased skew/kurtosis','statistics')
    b=read(ROOT/'EDA/Time_Series/Gold_Native_Sessions_And_Returns.csv')
    check('Gold session mapping, all records',[t.to_pydatetime() for t in pd.to_datetime(b.derived_session_close_utc,utc=True)]==closes and gold.trade_date.tolist()==b.source_label_date.tolist(),'Python datetime + zoneinfo independently creates next local date 17:00; source labels unchanged','session')
    elapsed=np.r_[np.nan,[(closes[i]-closes[i-1]).total_seconds()/3600 for i in range(1,len(closes))]]
    p=gold.close.to_numpy();simple=np.r_[np.nan,(p[1:]-p[:-1])/p[:-1]]
    check('Simple/log returns and elapsed times',equal(b.simple_return,simple) and equal(b.log_return,ret) and equal(b.elapsed_derived_close_hours,elapsed),f'{len(ret)-1} returns; hours={sorted(set(elapsed[1:]))}; 23-hour Thanksgiving bar retained','statistics')
    for w in [20,60,252]:
        for field,x,stat in [('price_mean',p,'mean'),('price_std',p,'std'),('log_return_mean',ret,'mean'),('log_return_volatility',ret,'std')]:
            computed=np.full(len(p),np.nan)
            for i in range(w-1,len(p)):
                values=x[i-w+1:i+1]
                if np.isfinite(values).all():computed[i]=np.mean(values) if stat=='mean' else np.std(values,ddof=1)
            check(f'Rolling {field} {w}',equal(computed,b[f'{field}_{w}'],atol=1e-7),'Independent explicit trailing-window loop; full window and ddof=1','statistics')
    station=read(ROOT/'EDA/Time_Series/Stationarity_Tests.csv');series={'close':p,'log_price':np.log(p),'log_return':ret[1:]};stats_details=[]
    for row in station.itertuples():
        x=series[row.series]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            result=adfuller(x,maxlag=int(row.max_candidate_lag),regression=row.deterministic,autolag='AIC') if row.test=='ADF' else kpss(x,regression=row.deterministic,nlags='auto')
        statistic,pval,lag=result[0:3];crit=result[4] if row.test=='ADF' else result[3]
        ok=equal([statistic,pval,lag],[row.statistic,row.p_value,row.selected_lag]) and equal([crit['1%'],crit['5%'],crit['10%']],[row.critical_1pct,row.critical_5pct,row.critical_10pct])
        check(f'{row.test} {row.series} {row.deterministic}',ok,f'stat={statistic:.12g}; p={pval:.12g}; lags={lag}; KPSS boundary p-values are bounds','statistics')
        stats_details.append(dict(test=row.test,series=row.series,deterministic=row.deterministic,statistic=statistic,p_value=pval,lag=lag))
    coefficients=read(ROOT/'EDA/Time_Series/ACF_PACF_Coefficients.csv');manual_acf={}
    for name in ['close','log_price','log_return','squared_log_return']:
        x=ret[1:]**2 if name=='squared_log_return' else series[name];z=x-np.mean(x);n=len(z)
        covariance=np.array([np.dot(z[k:],z[:n-k])/n for k in range(41)]);a=covariance/covariance[0];pp=[1.]
        for k in range(1,41):pp.append(linalg.solve_toeplitz((covariance[:k],covariance[:k]),covariance[1:k+1])[-1])
        target=coefficients.loc[coefficients.series.eq(name)].sort_values('lag')
        check('Manual ACF/PACF '+name,equal(a,target.acf,atol=1e-8) and equal(pp,target.pacf,atol=1e-8),'ACF from dot-product covariance; PACF from independent Toeplitz Yule–Walker solves','statistics');manual_acf[name]=a
    lb=read(ROOT/'EDA/Time_Series/Ljung_Box_Tests.csv')
    for row in lb.itertuples():
        n=len(ret)-1;k=row.lag;a=manual_acf[row.series];q=n*(n+2)*sum(a[j]**2/(n-j) for j in range(1,k+1));pv=stats.chi2.sf(q,k)
        check(f'Ljung Box {row.series} {k}',equal([q,pv],[row.statistic,row.p_value]),f'independent Q=n(n+2) sum rho²/(n-k): {q:.10g}; p={pv:.5g}','statistics')
    arch=read(ROOT/'EDA/Time_Series/ARCH_LM_Tests.csv');e=100*(ret[1:]-np.mean(ret[1:]));squared=e**2
    for row in arch.itertuples():
        k=row.lag;dependent=squared[k:];design=np.column_stack([np.ones(len(dependent))]+[squared[k-j:len(squared)-j] for j in range(1,k+1)])
        residual=dependent-design@np.linalg.lstsq(design,dependent,rcond=None)[0];r2=1-np.dot(residual,residual)/np.sum((dependent-dependent.mean())**2);lm=(len(dependent)-1)*r2
        check('Manual ARCH-LM '+str(k),equal([lm,stats.chi2.sf(lm,k)],[row.lm_statistic,row.p_value]),'Independent least-squares auxiliary squared-residual regression; intercept-only demeaning ddof=1','statistics')
    for name,frame,column in [('Ljung Box',lb,'p_value_holm_6_tests'),('ARCH LM',arch,'p_value_holm_3_tests')]:
        order=np.argsort(frame.p_value.to_numpy());ordered=frame.p_value.to_numpy()[order]
        adjusted=np.minimum(1,np.maximum.accumulate(ordered*(len(ordered)-np.arange(len(ordered)))))
        target=np.empty(len(ordered));target[order]=adjusted
        check(name+' Holm correction',equal(target,frame[column]),'Independent sorted step-down cumulative maximum','statistics')
    native={};event_frames=[];gold_y=y
    corr=read(ROOT/'EDA/Relationships/Gold_External_Correlations.csv');pan=read(ROOT/'EDA/Relationships/Native_Daily_Changes_Panel.csv')
    dxyrows=[]
    for feature in ['silver','sp500','vix','dxy','real_yield','fed_funds']:
        x,events=event_panel(gold,closes,market,macro,feature);native[feature]=x;event_frames.append(events)
        row=corr.loc[corr.feature.eq(feature)].iloc[0];n,pear,spear=coefficient(x,gold_y)
        check('Source-first daily correlation '+feature,equal(x,pan[feature],atol=1e-10) and equal([n,pear,spear],[row.n,row.pearson,row.spearman]),f'n={n}; Pearson={pear:.12g}; Spearman={spear:.12g}; no Relationships calculation function imported','relationships')
        if feature=='dxy':
            alt,altevents=event_panel(gold,closes,market,macro,feature,alternative=True);event_frames.append(altevents)
            expected=read(ROOT/'EDA/Relationships/Clock_Proxy_Sensitivity.csv').query("feature == 'dxy'")
            common=np.isfinite(x)&np.isfinite(alt)&np.isfinite(gold_y)
            for scenario,values,source_row in [('reference day 23:59 NY',x,expected.iloc[0]),('reference day 17:00 NY',alt,expected.iloc[1])]:
                n,pear,spear=coefficient(values,gold_y)
                check('DXY clock '+scenario,equal([n,pear,spear],[source_row.n,source_row.pearson,source_row.spearman]),f'n={n}; Pearson={pear:.14f}; Spearman={spear:.14f}','DXY')
                for sample,mask in [('full scenario sample',np.ones(len(values),dtype=bool)),('shared valid gold rows',common)]:
                    nn,pe,sp=coefficient(values[mask],gold_y[mask]);dxyrows.append(dict(clock_assumption=scenario,sample=sample,n=nn,pearson=pe,spearman=sp,availability_verified=False))
    save(pd.DataFrame(dxyrows),'DXY_Independent_Recomputation.csv');save(pd.concat(event_frames,ignore_index=True),'Independent_Event_Assignments.csv')
    sensitivity=read(ROOT/'EDA/Relationships/Alignment_Sensitivity.csv');wide_gold_rows={d:i for i,d in enumerate(gold.trade_date)}
    for feature,symbol,widecol in [('silver','XAGUSD','silver_close'),('sp500','^GSPC','sp500_close'),('vix','^VIX','vix_close'),('dxy','DX-Y.NYB','dxy_close'),('real_yield','DFII10','real_yield_10y'),('fed_funds','DFF','fed_funds_rate')]:
        rate=feature in ['real_yield','fed_funds'];d=macro.loc[macro.series_id.eq(symbol)].sort_values('obs_date') if rate else market.loc[market.symbol.eq(symbol)].sort_values('trade_date')
        values=d.value.to_numpy(float) if rate else d.close.to_numpy(float)
        change=np.r_[np.nan,np.diff(values)] if rate or feature=='vix' else np.r_[np.nan,100*np.log(values[1:]/values[:-1])]
        if rate:change=np.round(change,10)
        bydate=dict(zip(d.obs_date if rate else d.trade_date,change));wx=np.full(len(gold),np.nan);carry=np.zeros(len(gold),bool)
        for row in wide.to_dict('records'):
            i=wide_gold_rows[row['trade_date']];wx[i]=bydate.get(row[widecol+'_obs_date'],np.nan);carry[i]=bool(row[widecol+'_is_carried'])
        common=np.isfinite(native[feature])&np.isfinite(wx)&np.isfinite(gold_y)
        for label,xx,mask,carried in [('clock-proxy native; fresh additive changes only',native[feature],np.ones(len(gold),bool),np.zeros(len(gold),bool)),('existing wide source-date selection; carried native changes reused',wx,np.ones(len(gold),bool),carry),('native on shared valid rows',native[feature],common,np.zeros(len(gold),bool)),('wide on shared valid rows',wx,common,carry)]:
            n,pe,sp=coefficient(xx[mask],gold_y[mask]);expected=sensitivity.loc[sensitivity.feature.eq(feature)&sensitivity.alignment.eq(label)].iloc[0];valid=mask&np.isfinite(xx)&np.isfinite(gold_y)
            check('Wide/native sensitivity '+feature+' '+label,equal([n,pe,sp,int(carry[valid].sum()) if carried.any() else 0],[expected.n,expected.pearson,expected.spearman,expected.carried_pair_count]),f'n={n}; carried pairs={int(carried[valid].sum())}; common mask controls row membership only','relationships')
    # Independent monthly reference changes and gold endpoints, no use of exported pair values as inputs.
    month_end={}
    for instant,value in zip(closes,p):month_end[instant.astimezone(NY).strftime('%Y-%m')]=value
    months=pd.period_range(min(month_end),pd.Period(max(month_end),freq='M')-1,freq='M').astype(str).tolist()
    cpival={str(r.obs_date)[:7]:r.value for r in macro.loc[macro.series_id.eq('CPIAUCSL')].itertuples()}
    mx=[];my=[]
    for i,month in enumerate(months):
        previous=months[i-1] if i else None
        mx.append(100*np.log(cpival.get(month,np.nan)/cpival.get(previous,np.nan)) if i else np.nan)
        my.append(100*np.log(month_end[month]/month_end[previous]) if i else np.nan)
    monthly=read(ROOT/'EDA/Relationships/CPI_Native_Monthly_Pairs.csv');n,pe,sp=coefficient(mx,my);row=corr.loc[corr.feature.eq('cpi_mom')].iloc[0]
    check('Independent monthly CPI pairs',months==monthly.period.tolist() and equal(mx,monthly.x) and equal(my,monthly.gold_log_return_pct) and equal([n,pe,sp],[row.n,row.pearson,row.spearman]),f'n={n}; source-null changes retained; gold month keyed by derived NY close','relationships')
    weekly=read(ROOT/'EDA/Relationships/COT_Native_Weekly_Pairs.csv');closing_prices={t:value for t,value in zip(closes,p)};cot=cot.sort_values('report_date').reset_index(drop=True)
    wp=np.array([closing_prices.get(datetime.combine(date.fromisoformat(d),time(17),tzinfo=NY).astimezone(UTC),np.nan) for d in cot.report_date]);wy=np.r_[np.nan,100*np.log(wp[1:]/wp[:-1])]
    native_low={'cpi_mom':(np.asarray(mx),np.asarray(my))}
    for feature,col in [('cot_net_change','net_speculative_position'),('cot_oi_change','open_interest')]:
        xx=np.r_[np.nan,np.diff(cot[col].to_numpy(float))];z=weekly.loc[weekly.feature.eq(feature)];n,pe,sp=coefficient(xx,wy);row=corr.loc[corr.feature.eq(feature)].iloc[0]
        check('Independent weekly '+feature,equal(xx,z.x) and equal(wy,z.gold_log_return_pct) and equal([n,pe,sp],[row.n,row.pearson,row.spearman]),f'n={n}; exact gold report-reference endpoint only; not publication date','relationships');native_low[feature]=(xx,wy)
    lagged=read(ROOT/'EDA/Relationships/Prespecified_Lag_Correlations.csv')
    for row in lagged.itertuples():
        x,yy=(native[row.feature],gold_y) if row.feature in native else native_low[row.feature]
        shifted=np.r_[np.full(row.lag,np.nan),x[:-row.lag]] if row.lag else x
        n,pe,sp=coefficient(shifted,yy)
        check(f'Lag {row.feature} {row.lag}',equal([n,pe,sp],[row.n,row.pearson,row.spearman]),'Independent array shift BEFORE pair deletion; explicit gold/month/report lag units','relationships')
    rolling=read(ROOT/'EDA/Relationships/Rolling_Correlations.csv')
    for feature in list(native)+list(native_low):
        xx,yy=(native[feature],gold_y) if feature in native else native_low[feature]
        window,minimum=(252,126) if feature in native else (36,24) if feature=='cpi_mom' else (52,40)
        z=rolling.loc[rolling.feature.eq(feature)].reset_index(drop=True);values=[];counts=[]
        for i in range(len(xx)):
            xw=xx[max(0,i-window+1):i+1];yw=yy[max(0,i-window+1):i+1];valid=np.isfinite(xw)&np.isfinite(yw);n=int(valid.sum());counts.append(n)
            values.append(coefficient(xw,yw)[1] if n>=minimum else np.nan)
        check('Rolling Pearson '+feature,equal(values,z.pearson,atol=1e-7) and equal(counts,z.valid_pairs),'Explicit pairwise-window loop, preserving missing slots and constant-window undefined correlations','relationships')
    for stage in ['A','B','C']:
        htmlfile=ROOT/f"EDA/{LAYOUT[stage]}/Gold_{LAYOUT[stage]}_Report.html";text=htmlfile.read_text(encoding='utf-8')
        refs=re.findall(r'src="(figures/[^"]+)"',text)
        check('Report figure links '+stage,len(refs)==8 and all((htmlfile.parent/p).is_file() for p in refs),f'{len(refs)} local images; date/unit/axis presentation requires visual review','visualization','Low')
        check('Report provenance flag '+stage,'UNVERIFIED' in text,'Unverified flag retained in HTML','target','Low')
    e=read(ROOT/'EDA/Relationships/Native_Event_Clock_Audit.csv')
    check('Actual external availability <= gold cutoff',False,f'{len(e)} event rows have no authenticated availability timestamp; proxy<=cutoff does NOT prove publication<=cutoff','leakage','Critical','NOT TESTABLE')
    check('CPI/COT contemporaneous reference associations are valid predictive features',False,'CPI reference month and COT Tuesday positions are generally published later; actual releases absent. They are descriptive only.','leakage','High','FAIL')
    reports=' '.join((ROOT/'EDA/Relationships'/p).read_text(encoding='utf-8') for p in ['Alignment_Methodology.md','EDA_Executive_Summary.md','Forecasting_Readiness_Report.md'])
    check('CPI/COT timing-unverified disclosure','timing-unverified' in reports and 'publication' in reports and 'not point-in-time ready' in reports,'Reference-period analysis is disclosed; no PIT-safe model matrix or forecast trained','leakage','Low')
    check('Chronological validation design documented','Never randomly split' in reports and 'Purge' in reports,'Walk-forward and label-overlap purging documented; actual split/model not executed','leakage','Low')
    check('Executed chronological forecasting validation',False,'No forecasting model or finalized target exists; design can be reviewed but empirical validation cannot','leakage','Medium','NOT TESTABLE')
    check('Optional formal structural-break/calendar/bootstrap results',False,'Not executed, as authorized; rolling peaks are not formal break estimates','statistics','Low','NOT TESTABLE')
    save(pd.DataFrame(stats_details),'Independent_Stationarity_Results.csv')
    save(pd.DataFrame(CHECKS),'Audit_Checks.csv')
    (HERE/'Audit_Checks.json').write_text(json.dumps({'provenance_status':FLAG,'checks':CHECKS},indent=2),encoding='utf-8')
    print(pd.DataFrame(CHECKS).groupby(['category','status']).size().to_string())
    numerical_fails=[r for r in CHECKS if r['status']=='FAIL' and r['category'] not in ['leakage']]
    print('NUMERICAL/IMPLEMENTATION FAILURES:',numerical_fails)

if __name__=='__main__':
    if sys.argv[1]=='baseline':baseline()
    elif sys.argv[1]=='verify':verify()
