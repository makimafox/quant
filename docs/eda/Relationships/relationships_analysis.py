"""Relationships: descriptive relationships only. UNVERIFIED provenance throughout."""
from pathlib import Path
import os,json,hashlib,html,platform
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(HERE/'.mplconfig'))
import numpy as np
import pandas as pd
import scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

FLAG='UNVERIFIED provenance | TradingView XAUUSD (OANDA-configured) daily close'
DAILY={'silver':('XAGUSD','silver_close','log return (%)'),
 'sp500':('^GSPC','sp500_close','log return (%)'),
 'vix':('^VIX','vix_close','change (index points)'),
 'dxy':('DX-Y.NYB','dxy_close','log return (%)'),
 'real_yield':('DFII10','real_yield_10y','change (percentage points)'),
 'fed_funds':('DFF','fed_funds_rate','change (percentage points)')}
FIGURES=[]

def clean_json(value):
    if isinstance(value,dict):return {k:clean_json(v) for k,v in value.items()}
    if isinstance(value,list):return [clean_json(v) for v in value]
    if isinstance(value,(float,np.floating)) and not np.isfinite(value):return None
    return value

def save(d,name):
    d=d.copy();d['provenance_status']=FLAG;d.to_csv(HERE/name,index=False)

def fingerprint():
    paths=list((ROOT/'src/quant/data').rglob('*.csv'))+list((ROOT/'src/quant/data').rglob('*.py'))
    paths+=list((ROOT/'EDA').rglob('*'))+[ROOT/'eda_codex.ipynb',ROOT/'src/quant/eda/eda.ipynb',ROOT/'docker-compose.yml']
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file() and HERE not in p.parents and '__pycache__' not in p.parts}

def clock(d,hour,minute=0,day=0,business=False):
    s=pd.to_datetime(d)
    if business:s=s+pd.offsets.BDay(1) # schedule proxy only; no historical holiday certification
    else:s=s+pd.Timedelta(days=day)
    return (s+pd.Timedelta(hours=hour,minutes=minute)).dt.tz_localize('America/New_York').dt.tz_convert('UTC')

def timing_ledger():
    rows=[
      ('silver','XAGUSD','daily','Derived next-date 17:00 NY, same convention as gold','equal to gold close under convention','actual historical close/release unverified','source label +1 day 17:00 NY','https://www.tradingview.com/pine-script-docs/concepts/time/'),
      ('sp500','^GSPC','daily','Normal US cash close 16:00 NY; historical exceptions/vendor finalization absent','normally 1 hour before same-date gold close; conditional','Yahoo historical dissemination unverified','reference date 16:00 NY','https://www.nyse.com/trade/trading-information'),
      ('vix','^VIX','daily','Normal VIX RTH end convention 16:15 NY; historical vendor close unverified','normally 45 minutes before same-date gold close; conditional','Yahoo historical finalization unverified','reference date 16:15 NY','https://www.cboe.com/insights/posts/what-the-vix-and-vix-1-d-indices-attempt-to-measure-and-how-they-differ/'),
      ('dxy','DX-Y.NYB','daily','Exact Yahoo index close/availability unknown; not futures settlement','UNKNOWN; before/after cannot be established','arbitrary reference-day-end clock sensitivity, not an availability bound','reference date 23:59 NY; alternative 17:00 NY','https://www.ice.com/fixed-income-data-services/index-solutions/currency-indices'),
      ('real_yield','DFII10','weekday','H.15 normally posted 16:15 NY; stored FRED publication/vintage times absent','scheduled same-day release would precede 17:00 by 45 minutes; conditional','historical FRED publication/revisions unverified','reference date 16:15 NY; late alternative next date 23:59','https://www.federalreserve.gov/releases/h15/'),
      ('fed_funds','DFF','calendar daily','NY Fed prior-business-day EFFR normally ~09:00 NY; calendar-day FRED dates and holidays complicate mapping','normally after reference-day gold close, before next eligible gold close; conditional','next-weekday proxy ignores release holidays and weekend-reference semantics','next weekday 09:00 NY; late alternative next date 23:59','https://www.newyorkfed.org/markets/reference-rates/effr'),
      ('cpi_mom','CPIAUCSL','monthly','Reference month, not release date; BLS releases generally 08:30 NY later','not available throughout reference month; exact relation to later gold closes UNKNOWN','historical release dates/vintages unavailable; reference-period association only','gold closes grouped by derived NY calendar month; CPI matched to reference month','https://www.bls.gov/news.release/cpi.htm'),
      ('cot_net_change','GOLD_COT','weekly','Tuesday positions; generally Friday 15:30 ET publication; exceptions absent','Tuesday reference information generally published AFTER Tuesday gold close','historical release dates unavailable; timing-unverified reference-week association only','report reference date 17:00 NY diagnostic endpoint, not actual release','https://www.cftc.gov/MarketReports/CommitmentsofTraders/ReleaseSchedule/index.htm'),
      ('cot_oi_change','GOLD_COT','weekly','Same COT report as net position','generally AFTER Tuesday gold close','historical release dates unavailable; timing-unverified reference-week association only','same weekly gold endpoints; no daily expansion','https://www.cftc.gov/MarketReports/CommitmentsofTraders/ReleaseSchedule/index.htm')]
    return pd.DataFrame(rows,columns=['feature','source_symbol','frequency','own_observation_close_or_release','relative_to_gold_17NY','timing_limitation','alignment_rule','evidence_url'])

def inputs():
    g=pd.read_csv(ROOT/'EDA/Time_Series/Gold_Native_Sessions_And_Returns.csv',float_precision='round_trip')
    g['gold_close_utc']=pd.to_datetime(g.derived_session_close_utc,utc=True)
    g['previous_gold_close_utc']=g.gold_close_utc.shift()
    g['gold_log_return_pct']=100*g.log_return
    market=pd.read_csv(ROOT/'src/quant/data/cleaned/cleaned_market_prices.csv',float_precision='round_trip')
    macro=pd.read_csv(ROOT/'src/quant/data/cleaned/cleaned_macro_indicators.csv',float_precision='round_trip')
    cot=pd.read_csv(ROOT/'src/quant/data/cleaned/cleaned_cot_positioning.csv',float_precision='round_trip')
    wide=pd.read_csv(ROOT/'src/quant/data/cleaned/quant_daily_features.csv',float_precision='round_trip')
    return g,market,macro,cot,wide

def native_events(name,market,macro,alternative=False):
    sym,_,unit=DAILY[name]
    if name in ['real_yield','fed_funds']:
        d=macro.loc[macro.series_id.eq(sym)].sort_values('obs_date').copy().rename(columns={'obs_date':'source_date','value':'level'})
        d['change']=d.level.diff().round(10) # retain nulls; remove binary noise far below reported precision before ranking
    else:
        d=market.loc[market.symbol.eq(sym)].sort_values('trade_date').copy().rename(columns={'trade_date':'source_date','close':'level'})
        d['change']=d.level.diff() if name=='vix' else 100*np.log(d.level/d.level.shift())
    d['previous_source_date']=d.source_date.shift()
    if alternative:d['event_clock_proxy_utc']=clock(d.source_date,17) if name=='dxy' else clock(d.source_date,23,59,day=1)
    elif name=='silver':d['event_clock_proxy_utc']=clock(d.source_date,17,day=1)
    elif name=='sp500':d['event_clock_proxy_utc']=clock(d.source_date,16)
    elif name in ['vix','real_yield']:d['event_clock_proxy_utc']=clock(d.source_date,16,15)
    elif name=='dxy':d['event_clock_proxy_utc']=clock(d.source_date,23,59)
    else:d['event_clock_proxy_utc']=clock(d.source_date,9,business=True)
    d['previous_event_clock_proxy_utc']=d.event_clock_proxy_utc.shift()
    d['actual_historical_availability_utc']=pd.NaT
    d['feature']=name;d['change_unit']=unit
    d['clock_is_proxy_not_verified_release']=True
    return d[['feature','source_date','previous_source_date','level','change','change_unit','event_clock_proxy_utc','previous_event_clock_proxy_utc','actual_historical_availability_utc','clock_is_proxy_not_verified_release']]

def align_events(g,events):
    cut=g[['source_label_date','gold_close_utc','previous_gold_close_utc','gold_log_return_pct']].sort_values('gold_close_utc')
    e=pd.merge_asof(events.sort_values(['event_clock_proxy_utc','source_date'],kind='stable'),cut,left_on='event_clock_proxy_utc',right_on='gold_close_utc',direction='forward',allow_exact_matches=True)
    e['inside_gold_interval']=e.event_clock_proxy_utc.gt(e.previous_gold_close_utc)&e.event_clock_proxy_utc.le(e.gold_close_utc)
    # A new source event must occur in the interval; never carry a stale value/return.
    e=e.loc[e.inside_gold_interval & e.gold_close_utc.notna()].copy()
    rows=[]
    for label,s in e.groupby('source_label_date',sort=False):
        ok=s.change.notna().all()
        change=s.change.sum() if ok else np.nan
        if events.feature.iloc[0] in ['real_yield','fed_funds']:change=round(change,10)
        rows.append(dict(source_label_date=label,x=change,native_event_count=len(s),
          missing_constituent_change_count=int(s.change.isna().sum()),first_source_date=s.source_date.iloc[0],last_source_date=s.source_date.iloc[-1],
          first_event_clock_proxy_utc=s.event_clock_proxy_utc.min(),last_event_clock_proxy_utc=s.event_clock_proxy_utc.max(),
          external_change_start_clock_proxy_utc=s.previous_event_clock_proxy_utc.iloc[0],
          last_proxy_to_gold_close_hours=(s.gold_close_utc.iloc[0]-s.event_clock_proxy_utc.max()).total_seconds()/3600,
          carried_forward=False,alignment='sum of fresh additive native changes in (previous gold close, current gold close] using declared clock proxies'))
    return pd.DataFrame(rows),e

def pair_stats(d,feature,frequency,alignment,carry_col='carried_forward',x='x',y='gold_log_return_pct'):
    z=d[[x,y]].dropna();n=len(z);variable=n>=3 and z[x].nunique()>1 and z[y].nunique()>1
    return dict(feature=feature,frequency=frequency,alignment=alignment,n=n,
      pearson=z[x].corr(z[y],method='pearson') if variable else np.nan,
      spearman=z[x].corr(z[y],method='spearman') if variable else np.nan,
      carried_pair_count=int(d.loc[z.index,carry_col].fillna(False).sum()) if carry_col in d else 0,
      carried_values_included=bool(d.loc[z.index,carry_col].fillna(False).any()) if carry_col in d else False,
      interpretation='descriptive; timing-unverified; no predictive/causal claim',inference='no iid p-values or confidence intervals; dependence not ignored by claiming significance')

def daily_panels(g,market,macro,wide):
    base=g[['source_label_date','gold_close_utc','gold_log_return_pct']].copy();native=base.copy();widepanel=base.copy()
    audits=[];events_out=[];metadata=[];sensitivity=[];clock_sensitivity=[];events_by_feature={}
    for name,(_,widecol,_) in DAILY.items():
        ev=native_events(name,market,macro);events_by_feature[name]=ev
        aligned,event_audit=align_events(g,ev)
        native=native.merge(aligned[['source_label_date','x']].rename(columns={'x':name}),on='source_label_date',how='left',validate='one_to_one')
        pairs=base.merge(aligned,on='source_label_date',how='left');pairs['feature']=name
        audits.append(pairs);events_out.append(event_audit)
        meta=pair_stats(pairs,name,'native gold intervals','clock-proxy native; fresh additive changes only')
        meta['native_event_aggregation_pairs']=int(pairs.loc[pairs.x.notna() & pairs.gold_log_return_pct.notna(),'native_event_count'].gt(1).sum())
        meta['missing_or_no_fresh_event_pairs']=int((pairs.x.isna() & pairs.gold_log_return_pct.notna()).sum())
        metadata.append(meta)
        # Existing wide uses source observation dates; reuse source-native changes, never diff after dropping Sunday rows.
        wd=wide[['trade_date',widecol+'_obs_date',widecol+'_is_carried']].rename(columns={'trade_date':'source_label_date',widecol+'_obs_date':'last_source_date',widecol+'_is_carried':'carried_forward'})
        wd=wd.merge(ev[['source_date','change']],left_on='last_source_date',right_on='source_date',how='left',validate='many_to_one').rename(columns={'change':'x'})
        wp=base.merge(wd,on='source_label_date',how='left',validate='one_to_one')
        widepanel[name]=wp.x
        baseline=pair_stats(wp,name,'native gold intervals','existing wide source-date selection; carried native changes reused')
        sensitivity.extend([meta,baseline])
        common=pairs[['source_label_date','x']].rename(columns={'x':'native_x'}).merge(wp[['source_label_date','x','gold_log_return_pct','carried_forward']],on='source_label_date')
        common=common.dropna(subset=['native_x','x','gold_log_return_pct'])
        sensitivity.append(pair_stats(common.rename(columns={'x':'wide_x','native_x':'x'}),name,'native gold intervals','native on shared valid rows',carry_col='no_carry'))
        sensitivity.append(pair_stats(common,name,'native gold intervals','wide on shared valid rows'))
        if name in ['dxy','real_yield','fed_funds']:
            alt,_=align_events(g,native_events(name,market,macro,alternative=True));ap=base.merge(alt,on='source_label_date',how='left')
            clock_sensitivity.extend([dict(**meta,clock_scenario='declared baseline proxy'),dict(**pair_stats(ap,name,'native gold intervals','alternative proxy; not historical availability'),clock_scenario='17:00 same-reference-day' if name=='dxy' else 'next-calendar-day 23:59')])
    return native,widepanel,pd.concat(audits,ignore_index=True),pd.concat(events_out,ignore_index=True),pd.DataFrame(metadata),pd.DataFrame(sensitivity),pd.DataFrame(clock_sensitivity)

def monthly_cpi(g,macro,wide):
    temp=g.copy();temp['month']=temp.gold_close_utc.dt.tz_convert('America/New_York').dt.tz_localize(None).dt.to_period('M')
    # Endpoints from derived NY close dates, not original label months. Partial final month excluded.
    endpoints=temp.groupby('month').tail(1).set_index('month')
    end_complete=temp.month.max()-1
    monthindex=pd.period_range(temp.month.min(),end_complete,freq='M')
    endpoints=endpoints.reindex(monthindex)
    cp=macro.loc[macro.series_id.eq('CPIAUCSL')].copy();cp['month']=pd.to_datetime(cp.obs_date).dt.to_period('M')
    cp=cp.set_index('month').reindex(monthindex)
    pairs=pd.DataFrame({'period':monthindex.astype(str),'gold_log_return_pct':100*np.log(endpoints.close/endpoints.close.shift()).to_numpy(),
       'x':(100*np.log(cp.value/cp.value.shift())).to_numpy(),'cpi_reference_value':cp.value.to_numpy(),
       'gold_endpoint_utc':endpoints.gold_close_utc.to_numpy(),'carried_forward':False})
    pairs['alignment']='CPI reference-month log change versus gold derived-close month-end log return; release date UNKNOWN'
    pairs['frequency']='monthly; not expanded daily';pairs['actual_release_utc']=pd.NaT
    w=wide[['trade_date','gold_close','cpi','cpi_obs_date','cpi_skipped_null_period']].merge(g[['source_label_date','gold_close_utc']],left_on='trade_date',right_on='source_label_date',validate='one_to_one')
    w['month']=w.gold_close_utc.dt.tz_convert('America/New_York').dt.tz_localize(None).dt.to_period('M')
    w=w.groupby('month').tail(1).set_index('month').reindex(monthindex)
    wp=pd.DataFrame({'period':monthindex.astype(str),'gold_log_return_pct':100*np.log(w.gold_close/w.gold_close.shift()).to_numpy(),
       'x':100*np.log(w.cpi/w.cpi.shift()).to_numpy(),'carried_forward':w.cpi_skipped_null_period.fillna(False).to_numpy(),
       'selected_cpi_obs_date':w.cpi_obs_date.to_numpy()})
    wp['repeated_cpi_reference_month']=w.cpi_obs_date.eq(w.cpi_obs_date.shift()).to_numpy()
    reference_month=pd.to_datetime(w.cpi_obs_date).dt.to_period('M')
    wp['selected_cpi_reference_month_older_than_gold_month']=(reference_month < w.index).to_numpy()
    # The original CPI carry flag means skipped-null-period only; add stale/repeated month evidence explicitly.
    wp['original_skipped_null_period_flag']=w.cpi_skipped_null_period.fillna(False).to_numpy()
    wp['carried_forward']=wp.carried_forward | wp.repeated_cpi_reference_month | wp.selected_cpi_reference_month_older_than_gold_month
    return pairs,wp

def weekly_cot(g,cot):
    c=cot.sort_values('report_date').copy();c['reference_endpoint_proxy_utc']=clock(c.report_date,17)
    # Require an exact derived gold close at the report reference endpoint. No backward fill.
    c=c.merge(g[['gold_close_utc','close']],left_on='reference_endpoint_proxy_utc',right_on='gold_close_utc',how='left',validate='one_to_one')
    c['gold_log_return_pct']=100*np.log(c.close/c.close.shift())
    c['report_interval_days']=pd.to_datetime(c.report_date).diff().dt.days
    valid=c.report_interval_days.between(6,8)
    out=[]
    for feature,column in [('cot_net_change','net_speculative_position'),('cot_oi_change','open_interest')]:
        d=c[['report_date','reference_endpoint_proxy_utc','gold_close_utc','gold_log_return_pct','report_interval_days']].copy()
        d['feature']=feature;d['x']=c[column].diff();d.loc[~valid,['x','gold_log_return_pct']]=np.nan
        d['carried_forward']=False;d['actual_release_utc']=pd.NaT
        d['alignment']='native report-to-report change versus gold at report-reference 17:00 NY endpoints; publication UNKNOWN'
        out.append(d)
    return pd.concat(out,ignore_index=True)

def lags_and_rolling(native,cpi,cot):
    rows=[];rolling=[]
    for name in DAILY:
        for lag in range(6):
            d=pd.DataFrame({'x':native[name].shift(lag),'gold_log_return_pct':native.gold_log_return_pct})
            row=pair_stats(d,name,'gold-session grid','native clock-proxy');row.update(lag=lag,lag_unit='native gold observations',meaning='contemporaneous descriptive' if lag==0 else 'earlier feature versus later observed gold return; timing-unverified, not a forecast test')
            rows.append(row)
        roll=native[name].rolling(252,min_periods=126).corr(native.gold_log_return_pct).replace([np.inf,-np.inf],np.nan)
        cnt=(native[name].notna()&native.gold_log_return_pct.notna()).rolling(252,min_periods=1).sum()
        rolling.append(pd.DataFrame({'feature':name,'endpoint_utc':native.gold_close_utc,'pearson':roll,'valid_pairs':cnt,'window':252,'frequency':'gold observations','minimum_pairs':126}))
    for name,pairs,unit,window,minimum in [('cpi_mom',cpi,'reference months',36,24)]+[(n,cot.loc[cot.feature.eq(n)].reset_index(drop=True),'native weekly reports',52,40) for n in ['cot_net_change','cot_oi_change']]:
        for lag in range(6):
            d=pd.DataFrame({'x':pairs.x.shift(lag),'gold_log_return_pct':pairs.gold_log_return_pct})
            row=pair_stats(d,name,unit,'reference-period timing-unverified');row.update(lag=lag,lag_unit=unit,meaning='contemporaneous reference-period descriptive' if lag==0 else 'earlier reference period; release dates unavailable; not a forecast test');rows.append(row)
        endpoint=pairs.period if name=='cpi_mom' else pairs.report_date
        rolling.append(pd.DataFrame({'feature':name,'endpoint_utc':endpoint,'pearson':pairs.x.rolling(window,min_periods=minimum).corr(pairs.gold_log_return_pct).replace([np.inf,-np.inf],np.nan),'valid_pairs':(pairs.x.notna()&pairs.gold_log_return_pct.notna()).rolling(window,min_periods=1).sum(),'window':window,'frequency':unit,'minimum_pairs':minimum}))
    return pd.DataFrame(rows),pd.concat(rolling,ignore_index=True)

def plot(name,title):
    f=plt.gcf();f.suptitle(title,fontsize=12);f.text(.01,.005,FLAG+' | Descriptive / timing-unverified; no causal or predictive claim',fontsize=7)
    f.tight_layout(rect=(0,.04,1,.94));f.savefig(HERE/'figures'/name,dpi=140,bbox_inches='tight');plt.close(f);FIGURES.append(name)

def charts(native,cpi,cot,corr,sensitivity,lags,rolling,clocks):
    sns.set_theme(style='whitegrid')
    fig,ax=plt.subplots(figsize=(12,4));heat=corr.set_index('feature')[['pearson','spearman']].T
    sns.heatmap(heat,vmin=-1,vmax=1,cmap='vlag',annot=True,fmt='.3f',ax=ax)
    ax.set_xticklabels([f'{r.feature}\nn={r.n}\n{r.frequency}' for r in corr.itertuples()],rotation=35,ha='right');plot('01_gold_association_heatmap.png','Gold returns versus external changes; native daily/monthly/weekly samples remain distinct')
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for ax,name in zip(axes.flat,DAILY):
        z=native[[name,'gold_log_return_pct']].dropna();ax.scatter(z[name],z.gold_log_return_pct,s=5,alpha=.25);ax.set_title(f'{name}: n={len(z)}');ax.set_xlabel(DAILY[name][2]);ax.set_ylabel('Gold native log return (%)')
    plot('02_daily_scatter.png','Daily clock-proxy descriptive associations; returns/changes only')
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,name,d in [(axes[0],'cpi_mom',cpi)]+[(ax,n,cot.loc[cot.feature.eq(n)]) for ax,n in zip(axes[1:],['cot_net_change','cot_oi_change'])]:
        z=d[['x','gold_log_return_pct']].dropna();ax.scatter(z.x,z.gold_log_return_pct,s=12,alpha=.5);ax.set_title(f'{name}: n={len(z)}');ax.set_xlabel('CPI monthly log change (%)' if name=='cpi_mom' else 'Weekly position change (contracts)');ax.set_ylabel('Gold monthly log return (%)' if name=='cpi_mom' else 'Gold report-to-report log return (%)')
    plot('03_native_frequency_scatter.png','CPI and COT reference-period associations; historical release dates unavailable')
    fig,axes=plt.subplots(2,1,figsize=(13,8))
    s=sensitivity.loc[sensitivity.frequency.eq('native gold intervals')]
    for ax,stat in zip(axes,['pearson','spearman']):
        pivot=s.pivot(index='feature',columns='alignment',values=stat);pivot.plot.bar(ax=ax);ax.axhline(0,color='black',lw=.6);ax.set_ylabel(stat);ax.tick_params(axis='x',rotation=0);ax.legend(fontsize=7,loc='best')
    plot('04_alignment_sensitivity.png','Alignment Sensitivity: native clocks versus existing wide source selection; full/shared samples')
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for ax,name in zip(axes.flat,DAILY):
        z=rolling.loc[rolling.feature.eq(name)];ax.plot(pd.to_datetime(z.endpoint_utc,utc=True),z.pearson,lw=.8);ax.axhline(0,color='black',lw=.5);ax.set_ylim(-1,1);ax.set_title(name);ax.set_ylabel('Rolling Pearson')
        ax.xaxis.set_major_locator(mdates.YearLocator(2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'));ax.tick_params(axis='x',rotation=25)
    plot('05_rolling_daily_correlations.png','Rolling associations: 252 gold slots, minimum 126 pairs; missing slots retained')
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,name in zip(axes,['cpi_mom','cot_net_change','cot_oi_change']):
        z=rolling.loc[rolling.feature.eq(name)];dates=pd.to_datetime(z.endpoint_utc.astype(str)+('-01' if name=='cpi_mom' else ''))
        ax.plot(dates,z.pearson,lw=.9);ax.set_ylim(-1,1);ax.axhline(0,color='black',lw=.5);ax.set_title(name);ax.set_ylabel('Rolling Pearson');ax.set_xlabel('36 months/min 24 pairs' if name=='cpi_mom' else '52 reports/min 40 pairs')
        ax.xaxis.set_major_locator(mdates.YearLocator(2));ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'));ax.tick_params(axis='x',rotation=25)
    plot('06_rolling_native_frequency.png','Low-frequency rolling associations; timing-unverified reference periods')
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,names,unit in [(axes[0],list(DAILY),'gold-observation lags'),(axes[1],['cpi_mom'],'reference-month lags'),(axes[2],['cot_net_change','cot_oi_change'],'report-observation lags')]:
        for n in names:
            z=lags.loc[lags.feature.eq(n)];ax.plot(z.lag,z.pearson,marker='.',label=n)
        ax.axhline(0,color='black',lw=.5);ax.set_ylim(-1,1);ax.set_xticks(range(6));ax.set_xlabel(unit);ax.set_ylabel('Pearson');ax.legend(fontsize=7)
    plot('07_prespecified_lags.png','Prespecified lags 0–5; lag 0 descriptive, positive lags not point-in-time verified')
    fig,ax=plt.subplots(figsize=(10,4));clocks.pivot(index='feature',columns='clock_scenario',values='pearson').plot.bar(ax=ax);ax.axhline(0,color='black',lw=.5);ax.set_ylabel('Pearson');ax.tick_params(axis='x',rotation=0);ax.legend(fontsize=7)
    plot('08_clock_proxy_sensitivity.png','Unknown-release clock scenarios; alternative assumptions, not availability bounds')

def run():
    HERE.mkdir(exist_ok=True);(HERE/'figures').mkdir(exist_ok=True);FIGURES.clear();before=fingerprint()
    g,market,macro,cot,wide=inputs();ledger=timing_ledger()
    eligibility=ledger[['feature','frequency','relative_to_gold_17NY','timing_limitation']].copy()
    eligibility['historical_availability_check']='NOT TESTABLE'
    eligibility['prediction_use_clearance']='BLOCKED'
    eligibility['reference_endpoint_future_information_risk']=eligibility.feature.isin(['cpi_mom','cot_net_change','cot_oi_change'])
    eligibility['permitted_use']='descriptive/reference-period or explicit clock-assumption sensitivity only'
    save(eligibility,'Leakage_Eligibility.csv')
    control=wide[['trade_date','gold_return_1d']].merge(g[['source_label_date','log_return']],left_on='trade_date',right_on='source_label_date').dropna(subset=['log_return'])
    assert np.allclose(np.log1p(control.gold_return_1d),control.log_return,atol=1e-12)
    native,widepanel,audit,events,meta,sens,clocks=daily_panels(g,market,macro,wide)
    cpi,cpiwide=monthly_cpi(g,macro,wide);weekly=weekly_cot(g,cot)
    rows=meta.to_dict('records')+[pair_stats(cpi,'cpi_mom','monthly','reference-month; release unavailable')]
    for n in ['cot_net_change','cot_oi_change']:rows.append(pair_stats(weekly.loc[weekly.feature.eq(n)],n,'weekly','report-reference endpoints; release unavailable'))
    corr=pd.DataFrame(rows);lags,rolling=lags_and_rolling(native,cpi,weekly)
    cpisens=pd.DataFrame([pair_stats(cpi,'cpi_mom','monthly','native reference months'),pair_stats(cpiwide,'cpi_mom','monthly','wide monthly endpoints; carried CPI references may repeat')])
    for df,name in [(ledger,'External_Timing_Ledger.csv'),(native,'Native_Daily_Changes_Panel.csv'),(widepanel,'Wide_Source_Changes_Panel.csv'),(audit,'Daily_Pair_Alignment_Audit.csv'),(events,'Native_Event_Clock_Audit.csv'),(corr,'Gold_External_Correlations.csv'),(sens,'Alignment_Sensitivity.csv'),(clocks,'Clock_Proxy_Sensitivity.csv'),(cpi,'CPI_Native_Monthly_Pairs.csv'),(cpiwide,'CPI_Wide_Monthly_Pairs.csv'),(cpisens,'CPI_Monthly_Alignment_Sensitivity.csv'),(weekly,'COT_Native_Weekly_Pairs.csv'),(lags,'Prespecified_Lag_Correlations.csv'),(rolling,'Rolling_Correlations.csv')]:save(df,name)
    save(pd.DataFrame([{'feature':'COT positioning','wide_comparison':'not applicable: COT is not a wide-table feature','reason':'No fabricated daily COT alignment or expanded sample'}]),'Unavailable_Wide_Comparisons.csv')
    dictionary=pd.read_csv(ROOT/'EDA/Data_Quality/Data_Dictionary.csv');derived=[]
    descriptions={'x':'Additive native external change, units from source feature; never a price level','gold_log_return_pct':'100*ln(current gold close / prior native gold close), or corresponding monthly/report endpoints',
      'event_clock_proxy_utc':'Declared clock assumption converted to UTC; NOT actual availability','actual_historical_availability_utc':'Missing by design: historical evidence absent','actual_release_utc':'Missing by design: historical release records absent',
      'previous_gold_close_utc':'Time Series prior derived gold close; lower bound exclusive','gold_close_utc':'Time Series derived next-date 17:00 NY close; upper bound inclusive',
      'native_event_count':'Number of fresh constituent native changes in gold interval','carried_forward':'False for native event panels; wide table retains its selected-source carry flags',
      'last_proxy_to_gold_close_hours':'Gold close minus most recent proxy clock in elapsed UTC hours, not verified dissemination lag','period':'CPI reference calendar month; not publication month','report_date':'COT reference position date; not release date',
      'pearson':'Linear association of changes/returns; descriptive','spearman':'Rank monotonic association; descriptive','lag':'Prespecified 0 through 5 in explicit lag_unit; missing slots retained','valid_pairs':'Nonmissing paired observations within rolling window'}
    for dataset,df in [('C_native_daily_panel',native),('C_pair_alignment_audit',audit),('C_event_clock_audit',events),('C_CPI_monthly_pairs',cpi),('C_COT_weekly_pairs',weekly),('C_correlations',corr),('C_lag_correlations',lags),('C_rolling_correlations',rolling)]:
        for col in df:derived.append(dict(dataset=dataset,column=col,pandas_dtype=str(df[col].dtype),null_count=int(df[col].isna().sum()),unit_or_definition=DAILY[col][2] if col in DAILY else 'derived metadata; see alignment methodology',description=descriptions.get(col,'Relationships derived field; see timing ledger and alignment methodology')))
    save(pd.concat([dictionary,pd.DataFrame(derived)],ignore_index=True),'Data_Dictionary.csv')
    quality=pd.read_csv(ROOT/'EDA/Data_Quality/Data_Quality_Report.csv');newissues=[]
    for row in corr.itertuples():
        newissues.append(dict(dataset='Relationships '+row.feature,column='actual historical availability',issue='timing_unverified_pairs',affected_records=row.n,denominator=row.n,affected_percent=100.,potential_cause='Historical release/vendor close or actual source metadata not stored; analytical clock does not verify availability',severity='high',recommended_treatment='Descriptive only; obtain historical availability/vintages before backtesting'))
    for row in meta.itertuples():
        newissues.append(dict(dataset='Relationships '+row.feature,column='external native change',issue='missing_or_no_fresh_event',affected_records=int(row.missing_or_no_fresh_event_pairs),denominator=int(g.gold_log_return_pct.notna().sum()),affected_percent=100*row.missing_or_no_fresh_event_pairs/g.gold_log_return_pct.notna().sum(),potential_cause='No new event under declared proxy, source null/undefined change or coverage edge; not automatically a missing trading session',severity='medium',recommended_treatment='Preserve missingness; verify calendar/clock and constituent audit'))
    save(pd.concat([quality,pd.DataFrame(newissues)],ignore_index=True),'Data_Quality_Report.csv')
    charts(native,cpi,weekly,corr,sens,lags,rolling,clocks)
    assert before==fingerprint(),'Earlier stage or input modified'
    result=dict(provenance_status=FLAG,stage='C complete; awaiting review',gold_native_bars=len(g),gold_native_returns=int(g.gold_log_return_pct.notna().sum()),historical_actual_availability_verified=False,correlations=corr.to_dict('records'),alignment_sensitivity=sens.to_dict('records'),cpi_alignment_sensitivity=cpisens.to_dict('records'),cpi_wide_repeated_reference_months=int(cpiwide.repeated_cpi_reference_month.sum()),clock_sensitivity=clocks.to_dict('records'),prespecified_lags=list(range(6)),inference='descriptive coefficients only; bootstrap/structural-break/calendar-effect tests not run',models_trained=False,forecast_target_finalized=False,protected_inputs_unchanged=True,figures=FIGURES.copy(),environment={'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__})
    result['stage']='C descriptive computations executed; independent audit leakage clearance unresolved'
    result['leakage_clearance']='NOT TESTABLE: actual historical availability absent; forecasting use BLOCKED'
    result=clean_json(result)
    (HERE/'Relationships_Results.json').write_text(json.dumps(result,indent=2,default=str,allow_nan=False),encoding='utf-8')
    (HERE/'Protected_Input_Hashes.json').write_text(json.dumps({'provenance_status':FLAG,'files':before},indent=2),encoding='utf-8')
    from docs.EDA.Relationships.relationships_reports import write_reports
    write_reports(HERE,ROOT,FLAG,result,ledger,corr,sens,cpisens,clocks,audit)
    print(json.dumps({k:v for k,v in result.items() if k not in ['correlations','alignment_sensitivity','cpi_alignment_sensitivity','clock_sensitivity']},indent=2))
    return result

if __name__=='__main__':run()
