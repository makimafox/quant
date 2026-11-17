"""Audit 54 proposed gold features against explicit date/time information.

Clocks for market bars and historical vendor delivery remain assumptions.
This produces conditional time-aligned research matrices, NOT a certified PIT matrix.
No original source files or feature implementation are changed.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib,json,subprocess
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay
from scipy.stats import spearmanr

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
PREV=OUT.parent/'2026-11-16_gold_deep_feature_study'
DATA=ROOT/'src/quant/data/cleaned'
market=pd.read_csv(DATA/'cleaned_market_prices.csv',parse_dates=['trade_date'])
macro=pd.read_csv(DATA/'cleaned_macro_indicators.csv',parse_dates=['obs_date'])
cot=pd.read_csv(DATA/'cleaned_cot_positioning.csv',parse_dates=['report_date']).sort_values('report_date').set_index('report_date')
old=pd.read_csv(PREV/'exploratory_feature_matrix.csv',index_col=0,parse_dates=True)
catalog=pd.read_csv(PREV/'feature_catalog.csv')
assets={s:g.sort_values('trade_date').set_index('trade_date') for s,g in market.groupby('symbol')}
g=assets['XAUUSD'];idx=g.index;lp=np.log(g.close);r=lp.diff();N=len(idx)
clocks=json.loads((OUT/'cpi_release_clock_evidence.json').read_text())
assert len(clocks)==118

def stamp(dates,clock):
    h,m=map(int,clock.split(':'));d=pd.DatetimeIndex(dates).normalize()+pd.Timedelta(hours=h,minutes=m)
    return d.tz_localize('America/New_York',ambiguous='raise',nonexistent='raise').tz_convert('UTC')

holidays=list(USFederalHolidayCalendar().holidays('2015-01-01','2027-12-31'))
holidays += [pd.Timestamp('2018-12-05'),pd.Timestamp('2025-01-09')]
business=CustomBusinessDay(holidays=holidays)
def next_business(d):return pd.Timestamp(d)+business

def zprior(s,w=252):return (s-s.shift().rolling(w).mean())/s.shift().rolling(w).std()
def rank(s,w=156):return s.rolling(w+1).apply(lambda a:np.mean(a[:-1]<=a[-1]),raw=True)
def corr(x,y):
    z=pd.concat([x.rename('x'),y.rename('y')],axis=1).dropna()
    if len(z)<30 or z.x.nunique()<2:return {'n':len(z),'pearson':np.nan,'spearman':np.nan}
    return {'n':len(z),'pearson':z.x.corr(z.y),'spearman':spearmanr(z.x,z.y).statistic}

# Calendar inventory. Date evidence and exact time/delivery evidence are different.
calendar=pd.DataFrame(clocks)
calendar['reference_date']=pd.to_datetime(calendar.reference_month)
calendar['release_utc']=stamp(calendar.release_date,'08:30')
calendar['release_th']=calendar.release_utc.dt.tz_convert('Asia/Bangkok')
calendar['date_and_embargo_clock_status']='ARCHIVE_HEADER_VERIFIED'
calendar['stored_value_vintage_status']='LATEST_VINTAGE_NOT_HISTORICAL_FIRST_RELEASE'
calendar.to_csv(OUT/'cpi_release_calendar.csv',index=False)
dates=calendar.set_index('reference_date').release_utc

special={}
def add_cot(ref,pub,status,url):
    special[pd.Timestamp(ref)]={'release_date':pd.Timestamp(pub),'evidence_status':status,'source_url':url}
u='https://www.cftc.gov/PressRoom/PressReleases/7864-19'
refs=cot.index[(cot.index>=pd.Timestamp('2018-12-24'))&(cot.index<=pd.Timestamp('2019-03-05'))]
pubs=pd.to_datetime(['2019-02-01','2019-02-05','2019-02-08','2019-02-12','2019-02-15','2019-02-19','2019-02-22','2019-02-26','2019-03-01','2019-03-05','2019-03-08'])
assert len(refs)==len(pubs),(len(refs),len(pubs))
for ref,pub in zip(refs,pubs):add_cot(ref,pub,'ANNOUNCED_CATCHUP_RULE_2019_NOT_ISSUANCE_LOG',u)
u='https://www.cftc.gov/MarketReports/CommitmentsofTraders/HistoricalSpecialAnnouncements/index.htm'
for ref,pub in [('2023-01-31','2023-02-24'),('2023-02-07','2023-03-03'),('2023-02-14','2023-03-08'),('2023-02-21','2023-03-10'),('2023-02-28','2023-03-14'),('2023-03-07','2023-03-16'),('2023-03-14','2023-03-21')]:
    add_cot(ref,pub,'ISSUANCE_DATE_EXPLICIT_IN_CFTC_ANNOUNCEMENT',u)
for ref,pub in [('2020-12-21','2020-12-28'),('2021-06-15','2021-06-21'),('2025-01-07','2025-01-13')]:
    add_cot(ref,pub,'EXPLICIT_SPECIAL_ANNOUNCEMENT_DATE',u)
u='https://www.cftc.gov/PressRoom/PressReleases/9147-25'
for ref,pub in [('2025-09-30','2025-11-19'),('2025-10-07','2025-11-21'),('2025-10-14','2025-11-25'),('2025-10-21','2025-12-02'),('2025-10-28','2025-12-05'),('2025-11-04','2025-12-09'),('2025-11-10','2025-12-10'),('2025-11-18','2025-12-12'),('2025-11-25','2025-12-15'),('2025-12-02','2025-12-17'),('2025-12-09','2025-12-19'),('2025-12-16','2025-12-23'),('2025-12-23','2025-12-29')]:
    add_cot(ref,pub,'LATEST_ANNOUNCED_2025_SCHEDULE_NOT_DELIVERY_LOG',u)
u='https://www.cftc.gov/MarketReports/CommitmentsofTraders/ReleaseSchedule/index.htm'
for ref,pub in [('2025-12-30','2026-01-05'),('2026-06-16','2026-06-22'),('2026-06-30','2026-07-06')]:
    add_cot(ref,pub,'EXPLICIT_2026_TENTATIVE_HOLIDAY_SCHEDULE',u)

cot_rows=[]
for ref in cot.index:
    usual=ref+pd.Timedelta(days=(4-ref.dayofweek)%7)
    rec=special.get(ref,dict(release_date=usual,evidence_status='NORMAL_FRIDAY_RULE_ASSUMED_HISTORICAL_HOLIDAYS_INCOMPLETE',source_url=u))
    when=stamp([rec['release_date']],'15:30')[0]
    correction_floor=pd.NaT
    if ref==pd.Timestamp('2019-03-26'):
        correction_floor=stamp(['2019-04-03'],'23:59')[0]
    cot_rows.append({'reference_date':ref,**rec,'release_proxy_utc':when,'known_correction_floor_utc':correction_floor,
                     'time_status':'15:30_NORMAL_CLOCK_NOT_ROW_SPECIFIC_FIRST_SEEN',
                     'value_vintage_status':'STORED_VERSION_HISTORY_UNVERIFIED'})
cot_calendar=pd.DataFrame(cot_rows).set_index('reference_date')
cot_calendar['value_earliest_proxy_utc']=cot_calendar[['release_proxy_utc','known_correction_floor_utc']].max(axis=1)
cot_calendar['release_proxy_th']=cot_calendar.release_proxy_utc.dt.tz_convert('Asia/Bangkok')
cot_calendar['delay_days']=(cot_calendar.release_date-cot_calendar.index.to_series()).dt.days
cot_calendar.to_csv(OUT/'cot_release_calendar_with_evidence.csv',index_label='reference_date')

# Inspect what existing timestamps actually contain, without upgrading labels to clocks.
inventory=[]
for symbol,frame in assets.items():
    original=pd.to_datetime(frame.source_timestamp_th,utc=True)
    ny=original.dt.tz_convert('America/New_York')
    inventory.append({'source':symbol,'rows':len(frame),'min_date':str(frame.index.min().date()),'max_date':str(frame.index.max().date()),
         'ny_clock_counts':ny.dt.strftime('%H:%M').value_counts().to_dict(),
         'ny_date_equals_trade_label':int((ny.dt.strftime('%Y-%m-%d').to_numpy()==frame.index.strftime('%Y-%m-%d')).sum()),
         'ingested_at_distinct':int(frame.ingested_at.nunique()),'verified_bar_end_field_present':False,
         'provider_timestamp_raw_nonnull':int(frame.get('provider_timestamp_raw',pd.Series(dtype=float)).notna().sum())})
(OUT/'timestamp_inventory.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2))

# Build native definitions, preserving the previous feature formulas so the clock comparison is interpretable.
sr=np.log(assets['XAGUSD'].close).diff().reindex(idx)
beta=r.shift().rolling(60).cov(sr.shift())/sr.shift().rolling(60).var()
paired=pd.DataFrame({'silver_minus_gold_momentum20':np.log(assets['XAGUSD'].close).diff(20).reindex(idx)-lp.diff(20),
 'gold_silver_ratio_z252':zprior(lp-np.log(assets['XAGUSD'].close).reindex(idx)),
 'gold_silver_correlation60':r.rolling(60,min_periods=45).corr(sr),
 'gold_silver_residual5':(r-beta*sr).rolling(5).sum()},index=idx)
ry=macro[macro.series_id.eq('DFII10')].set_index('obs_date').value.sort_index().dropna()
ryframe=pd.DataFrame({'real_yield_level':ry,'real_yield_change1':ry.diff(),'real_yield_change5':ry.diff(5),'real_yield_change20':ry.diff(20)})
full_dff=macro[macro.series_id.eq('DFF')].set_index('obs_date').value.sort_index()
dffchange=full_dff.diff();major=dffchange.where(dffchange.abs()>=.1)
major_ref=pd.Series(pd.NaT,index=full_dff.index,dtype='datetime64[ns]');major_ref.loc[major.notna()]=major.index[major.notna()];major_ref=major_ref.ffill()
df=pd.DataFrame({'dff_level':full_dff,'dff_change20calendar':full_dff.diff(20),'last_large_dff_step_bps':major.ffill()*100,'event_reference_date':major_ref})
# Weekend/holiday calendar copies do not create a new overnight transaction observation.
df=df.loc[[d.dayofweek<5 and d.normalize() not in holidays for d in df.index]]
cpi=macro[macro.series_id.eq('CPIAUCSL')].set_index('obs_date').value.sort_index().asfreq('MS')
cpif=pd.DataFrame({'cpi_yoy':100*(cpi/cpi.shift(12)-1),'cpi_mom':100*(cpi/cpi.shift()-1)})
cpif['cpi_acceleration3m']=cpif.cpi_yoy-cpif.cpi_yoy.shift(3)
cpif=cpif.loc[cpif.index.isin(dates.index)]
cs=cot.net_speculative_position/cot.open_interest
cf=pd.DataFrame({'cot_spec_net_share':cs,'cot_net_change1w':cs.diff(),'cot_net_change4w':cs.diff(4),'cot_crowding_percentile3y':rank(cs),
 'cot_long_add4w':cot.noncomm_long.diff(4)/cot.open_interest.shift(4),'cot_short_add4w':cot.noncomm_short.diff(4)/cot.open_interest.shift(4),
 'cot_oi_growth4w':np.log(cot.open_interest).diff(4),'cot_spec_gross_share':(cot.noncomm_long+cot.noncomm_short)/cot.open_interest,
 'cot_commercial_net_share':(cot.comm_long-cot.comm_short)/cot.open_interest,
 'cot_small_net_share':(cot.nonreportable_long-cot.nonreportable_short)/cot.open_interest})
cf['cot_delta4_z_prior52']=zprior(cf.cot_net_change4w,52)
own=list(catalog[catalog.family.isin(['trend','risk'])].name)+['risk_adjusted_momentum20']

def aligned(frame,available,cutoffs,source,scenario,max_age_days=None):
    frame=frame.rename_axis('reference_date').reset_index()
    frame['available_proxy_utc']=pd.DatetimeIndex(available)
    frame=frame.sort_values(['available_proxy_utc','reference_date'])
    left=pd.DataFrame({'gold_label':idx,'decision_proxy_utc':cutoffs})
    z=pd.merge_asof(left,frame,left_on='decision_proxy_utc',right_on='available_proxy_utc',direction='backward').set_index('gold_label')
    # Reference age is a diagnostic; do not fabricate fresh reports during publication halts.
    local_decision=z.decision_proxy_utc.dt.tz_convert('America/New_York').dt.tz_localize(None)
    z['reference_age_days']=(local_decision-z.reference_date).dt.total_seconds()/86400
    z['minutes_before_decision']=(z.decision_proxy_utc-z.available_proxy_utc).dt.total_seconds()/60
    if max_age_days is not None:
        value_cols=[x for x in frame.columns if x not in ['reference_date','available_proxy_utc']]
        z.loc[z.reference_age_days>max_age_days,value_cols]=np.nan
    audit=z[['decision_proxy_utc','reference_date','available_proxy_utc','reference_age_days','minutes_before_decision']].copy()
    audit['source']=source;audit['scenario']=scenario
    return z,audit.reset_index()

audits=[];matrices={};availability_matrices={};source_maps={}
for scenario in ['calendar_same_label_gold17','calendar_next_gold_label17','late_vendor_buffer60min']:
    shifted=scenario=='calendar_next_gold_label17'
    gold_dates=pd.DatetimeIndex(list(idx[1:])+[idx[-1]+pd.offsets.BDay()]) if shifted else idx
    cutoff=stamp(gold_dates,'17:05')
    latency=pd.Timedelta(minutes=60 if scenario=='late_vendor_buffer60min' else 5)
    f=pd.DataFrame(index=idx);avail=pd.DataFrame(index=idx)
    # Gold completion itself is unverified. A 60-minute feed-delay stress at17:05 must use the preceding bar.
    for key in own:f[key]=old[key].shift(1) if scenario=='late_vendor_buffer60min' else old[key]
    gold_available=stamp(gold_dates,'17:00')+latency
    gold_source,ga=aligned(pd.DataFrame({'close':g.close}),gold_available,cutoff,'XAUUSD',scenario,5);audits.append(ga)
    for key in own:avail[key]=gold_source.available_proxy_utc
    base={};amap={}
    def use(name,frame,times,max_age=None):
        z,a=aligned(frame,times,cutoff,name,scenario,max_age);audits.append(a);base[name]=z;amap[name]=z.available_proxy_utc;return z
    # Silver shares the unresolved gold bar convention; it is not a verified simultaneous clock.
    sdates=assets['XAGUSD'].index
    if shifted:sdates=pd.DatetimeIndex(list(sdates[1:])+[sdates[-1]+pd.offsets.BDay()])
    zz=use('XAGUSD',pd.DataFrame({'silver_momentum5':np.log(assets['XAGUSD'].close).diff(5)}),stamp(sdates,'17:00')+latency,5)
    f['silver_momentum5']=zz.silver_momentum5;avail['silver_momentum5']=zz.available_proxy_utc
    zz=use('GOLD_SILVER_PAIRED',paired,gold_available,5)
    for key in paired:f[key]=zz[key];avail[key]=zz.available_proxy_utc
    for sym,key,clock in [('DX-Y.NYB','dxy_momentum5','23:59'),('^GSPC','sp500_momentum5','16:00'),('^VIX','vix_z252','16:15')]:
        native=assets[sym].close
        frame=pd.DataFrame({key:zprior(native) if sym=='^VIX' else np.log(native).diff(5)})
        if sym=='^VIX':frame['vix_momentum5']=np.log(native).diff(5)
        zz=use(sym,frame,stamp(native.index,clock)+latency,5)
        f[key]=zz[key];avail[key]=zz.available_proxy_utc
    # H15 next-business-day is the primary schedule proxy, not a row-authenticated release clock.
    ry_dates=[next_business(d) for d in ry.index]
    zz=use('DFII10',ryframe,stamp(ry_dates,'16:15')+latency,12)
    for key in ryframe:f[key]=zz[key];avail[key]=zz.available_proxy_utc
    zz=use('DFF',df,stamp([next_business(d) for d in df.index],'09:00')+latency,12)
    for key in ['dff_level','dff_change20calendar','last_large_dff_step_bps']:f[key]=zz[key];avail[key]=zz.available_proxy_utc
    event_dates=zz.event_reference_date
    event_avail=[]
    for date in event_dates:
        event_avail.append(stamp([next_business(date)],'09:00')[0]+latency if pd.notna(date) else pd.NaT)
    first_origin=np.array([np.searchsorted(cutoff,p) if pd.notna(p) else N for p in event_avail])
    f['sessions_since_dff_step']=pd.Series(np.arange(N)-first_origin,index=idx).where(event_dates.notna())
    avail['sessions_since_dff_step']=zz.available_proxy_utc
    zz=use('CPIAUCSL',cpif,[dates.loc[d]+latency for d in cpif.index],100)
    for key in cpif:f[key]=zz[key];avail[key]=zz.available_proxy_utc
    f['expost_real_policy']=f.dff_level-f.cpi_yoy
    avail['expost_real_policy']=pd.concat([amap['DFF'],amap['CPIAUCSL']],axis=1).max(axis=1)
    zz=use('GOLD_COT',cf,cot_calendar.value_earliest_proxy_utc+latency,120)
    for key in cf.columns[:-1]:f[key]=zz[key];avail[key]=zz.available_proxy_utc
    f['cot_price_position_divergence']=zprior(lp.diff(20))-zz.cot_delta4_z_prior52
    f['cot_deleveraging_downside']=(-f.cot_oi_growth4w).clip(lower=0)*(-lp.diff(20)).clip(lower=0)
    if scenario=='late_vendor_buffer60min':
        f['cot_price_position_divergence']=zprior(lp.diff(20)).shift()-zz.cot_delta4_z_prior52
        f['cot_deleveraging_downside']=(-f.cot_oi_growth4w).clip(lower=0)*(-lp.diff(20).shift()).clip(lower=0)
    for key in ['cot_price_position_divergence','cot_deleveraging_downside']:
        avail[key]=pd.concat([amap['GOLD_COT'],gold_source.available_proxy_utc],axis=1).max(axis=1)
    f['yield_dollar_joint_pressure']=f.real_yield_change5.clip(lower=0)*f.dxy_momentum5.clip(lower=0)
    f['equity_fear_joint_flag']=((f.sp500_momentum5<0)&(base['^VIX'].vix_momentum5>0)).astype(float).where(f.sp500_momentum5.notna()&base['^VIX'].vix_momentum5.notna())
    f['crowding_x_real_yield_rise']=f.cot_crowding_percentile3y*f.real_yield_change5.clip(lower=0)
    f['crowding_x_drawdown']=f.cot_crowding_percentile3y*f.drawdown60.abs()
    f['inflation_accel_x_policy_change']=f.cpi_acceleration3m*f.dff_change20calendar
    for key,deps in [('yield_dollar_joint_pressure',['DFII10','DX-Y.NYB']),('equity_fear_joint_flag',['^GSPC','^VIX']),('crowding_x_real_yield_rise',['GOLD_COT','DFII10']),('crowding_x_drawdown',['GOLD_COT','XAUUSD']),('inflation_accel_x_policy_change',['CPIAUCSL','DFF'])]:
        parts=[gold_source.available_proxy_utc if d=='XAUUSD' else amap[d] for d in deps]
        avail[key]=pd.concat(parts,axis=1).max(axis=1)
    f=f.reindex(columns=catalog.name).replace([np.inf,-np.inf],np.nan)
    assert len(f.columns)==54 and not f.columns.duplicated().any()
    f.to_csv(OUT/f'features_{scenario}.csv',index_label='gold_label')
    avail=avail.reindex(columns=catalog.name)
    avail.to_csv(OUT/f'input_availability_PROXY_{scenario}.csv',index_label='gold_label')
    matrices[scenario]=f;availability_matrices[scenario]=avail;source_maps[scenario]=base

audit=pd.concat(audits,ignore_index=True)
assert (audit.available_proxy_utc.dropna()<=audit.loc[audit.available_proxy_utc.notna(),'decision_proxy_utc']).all()
audit.to_csv(OUT/'source_asof_join_audit.csv',index=False)

# Exactly the same previous lag rules, with only discovered late-release floors imposed.
def old_floor(frame,assumed,real_floor):
    a=pd.DataFrame({'ref':frame.index,'old':pd.DatetimeIndex(assumed),'floor':pd.DatetimeIndex(real_floor)})
    a['available']=a[['old','floor']].max(axis=1)
    z,_=aligned(frame,a.available,stamp(idx,'17:05'),'DELAY_FLOOR','old_lags_plus_discovered_floors')
    return z,a
cpold=stamp(cpif.index+pd.offsets.MonthBegin()+pd.Timedelta(days=19),'00:00')
cpf,cpfloor=old_floor(cpif,cpold,[dates.loc[d] for d in cpif.index])
cof,cofloor=old_floor(cf,stamp(cf.index+pd.Timedelta(days=7),'00:00'),cot_calendar.value_earliest_proxy_utc)
floor_matrix=old.copy()
for key in cpif:floor_matrix[key]=cpf[key]
floor_matrix['expost_real_policy']=old.dff_level-floor_matrix.cpi_yoy
for key in cf.columns[:-1]:floor_matrix[key]=cof[key]
floor_matrix['cot_price_position_divergence']=zprior(lp.diff(20))-cof.cot_delta4_z_prior52
floor_matrix['cot_deleveraging_downside']=(-floor_matrix.cot_oi_growth4w).clip(lower=0)*(-lp.diff(20)).clip(lower=0)
floor_matrix['crowding_x_real_yield_rise']=floor_matrix.cot_crowding_percentile3y*floor_matrix.real_yield_change5.clip(lower=0)
floor_matrix['crowding_x_drawdown']=floor_matrix.cot_crowding_percentile3y*floor_matrix.drawdown60.abs()
floor_matrix['inflation_accel_x_policy_change']=floor_matrix.cpi_acceleration3m*floor_matrix.dff_change20calendar
matrices['old_lags_plus_discovered_floors']=floor_matrix
floor_matrix.to_csv(OUT/'features_old_lags_plus_discovered_floors.csv',index_label='gold_label')
cpfloor.to_csv(OUT/'cpi_old_assumption_vs_archive.csv',index=False)
cofloor.to_csv(OUT/'cot_old_assumption_vs_schedule.csv',index=False)

comparisons=[]
for scenario,f in matrices.items():
    for key in old:
        for h in [1,5,20]:
            y=lp.shift(-h)-lp
            shared=old[key].notna()&f[key].notna()&y.notna()
            before=corr(old[key].where(shared),y);after=corr(f[key].where(shared),y)
            comparisons.append({'scenario':scenario,'feature':key,'horizon':h,'outcome':'future_gold_log_return',
                  'n_shared':before['n'],'old_r_shared':before['pearson'],'new_r_shared':after['pearson'],
                  'old_spearman_shared':before['spearman'],'new_spearman_shared':after['spearman'],
                  'changed_value_rows':int((~np.isclose(old[key],f[key],equal_nan=True)).sum())})
pd.DataFrame(comparisons).to_csv(OUT/'timing_sensitivity_same_sample.csv',index=False)

# Quantify old selections inconsistent with the discovered release schedule.
old_selection=[]
for source,frame,assumed,floors in [('CPIAUCSL',cpif,cpold,pd.Series([dates.loc[d] for d in cpif.index],index=cpif.index)),
                                   ('GOLD_COT',cf,stamp(cf.index+pd.Timedelta(days=7),'00:00'),cot_calendar.value_earliest_proxy_utc)]:
    dummy=pd.DataFrame({'dummy':1.},index=frame.index)
    z,_=aligned(dummy,assumed,stamp(idx,'17:05'),source,'old_selection')
    selected_floor=z.reference_date.map(floors)
    premature=selected_floor>z.decision_proxy_utc
    for d in idx:
        old_selection.append({'source':source,'gold_label':d,'selected_reference':z.loc[d,'reference_date'],
                              'decision_proxy_utc':z.loc[d,'decision_proxy_utc'],
                              'discovered_release_floor_utc':selected_floor.loc[d],
                              'before_discovered_release':bool(premature.loc[d])})
old_audit=pd.DataFrame(old_selection);old_audit.to_csv(OUT/'old_selections_before_discovered_release.csv',index=False)

# Dependency contract for all54. Row-order correctness is not historical clock verification.
deps={}
for key in own:deps[key]=['XAUUSD']
deps['silver_momentum5']=['XAGUSD']
for key in paired:deps[key]=['XAUUSD','XAGUSD']
deps.update({'dxy_momentum5':['DX-Y.NYB'],'sp500_momentum5':['^GSPC'],'vix_z252':['^VIX']})
for key in ryframe:deps[key]=['DFII10']
for key in ['dff_level','dff_change20calendar','last_large_dff_step_bps','sessions_since_dff_step']:deps[key]=['DFF']
for key in cpif:deps[key]=['CPIAUCSL']
deps['expost_real_policy']=['DFF','CPIAUCSL']
for key in cf.columns[:-1]:deps[key]=['GOLD_COT']
deps.update({'cot_price_position_divergence':['XAUUSD','GOLD_COT'],'cot_deleveraging_downside':['XAUUSD','GOLD_COT'],
 'yield_dollar_joint_pressure':['DFII10','DX-Y.NYB'],'equity_fear_joint_flag':['^GSPC','^VIX'],
 'crowding_x_real_yield_rise':['GOLD_COT','DFII10'],'crowding_x_drawdown':['GOLD_COT','XAUUSD'],
 'inflation_accel_x_policy_change':['CPIAUCSL','DFF']})
contracts=[]
for row in catalog.to_dict('records'):
    key=row['name'];ds=deps[key];gaps=[]
    if set(ds)&{'XAUUSD','XAGUSD'}:gaps.append('historical bar_end/completed/provider identity not stored')
    if set(ds)&{'^GSPC','^VIX','DX-Y.NYB'}:gaps.append('Yahoo historical close finalization/first_seen missing')
    if set(ds)&{'DFF','DFII10'}:gaps.append('row-specific FRED release/vintage/receipt not stored')
    if 'CPIAUCSL' in ds:gaps.append('118 BLS dates+embargo times known; stored historical vintages missing')
    if 'GOLD_COT' in ds:gaps.append('normal schedule + exceptions reconstructed; full release log and vintages missing')
    contracts.append({**row,'dependencies':';'.join(ds),'earliest_use_rule':'max(all required input available_at) + compute latency; backward asof only',
       'decision_rule':'after confirmed completed gold bar; same-date17:05NY in primary scenario only',
       'row_order_status':'TRAILING_ONLY_EXPLORATORY','historical_clock_status':'UNVERIFIED',
       'historical_value_vintage_status':'UNVERIFIED','gold_origin_clock_status':'UNVERIFIED_FOR_EVERY_FEATURE',
       'missing_evidence':'; '.join(gaps),'certified_for_historical_prediction':False})
assert len(contracts)==54 and set(deps)==set(old.columns)
pd.DataFrame(contracts).to_csv(OUT/'feature_timing_contracts_54.csv',index=False)

# Official announcement examples are separate from observation-date DFF steps.
examples=[]
for label,clock,url in [('2018-12-19','14:00','https://www.federalreserve.gov/newsevents/pressreleases/monetary20181219a.htm'),
 ('2020-03-03','10:00','https://www.federalreserve.gov/newsevents/pressreleases/monetary20200303a.htm'),
 ('2020-03-15','17:00','https://www.federalreserve.gov/newsevents/pressreleases/monetary20200315a.htm')]:
    after=major.loc[pd.Timestamp(label):pd.Timestamp(label)+pd.Timedelta(days=3)].dropna()
    examples.append({'announcement_date':label,'announcement_utc':stamp([label],clock)[0],
       'announcement_th':stamp([label],clock).tz_convert('Asia/Bangkok')[0],
       'first_large_dff_observation':str(after.index[0].date()) if len(after) else None,'source_url':url})
pd.DataFrame(examples).to_csv(OUT/'fomc_announcement_vs_dff_examples.csv',index=False)

summary={'classification':'TIMING_AUDIT_WITH_CONDITIONAL_CLOCK_SENSITIVITY_NOT_CERTIFIED_PIT',
 'gold_rows':N,'feature_count':54,'cpi_release_dates_and_embargo_times_verified':len(calendar),
 'cot_rows':len(cot),'cot_explicit_exception_rows':int(sum(ref in special for ref in cot.index)),
 'cot_explicit_2023_issuance_dates':7,'historical_origin_gold_clock_verified':False,
 'all54_historical_clock_certified':False,'cot_delay_more_than7_days_rows':int((cot_calendar.delay_days>7).sum()),
 'old_selected_before_discovered_release':old_audit.groupby('source').before_discovered_release.sum().astype(int).to_dict(),
 'primary_source_join_rows':int((audit.scenario=='calendar_same_label_gold17').sum()),
 'future_proxy_join_violations':int((audit.available_proxy_utc>audit.decision_proxy_utc).sum()),
 'gold_only_features':len(own),'features_with_external_inputs':54-len(own),
 'source_specific_historical_first_seen_fields_present':False,
 'caveats':['Release schedules/issued dates do not prove data-feed receipt or first vintage.',
            'All market-origin cutoffs remain explicit hypotheses. No vendor close clock was invented as fact.',
            '2019COT and2025COT catch-up entries are announced schedules; known2023 issuance dates have no exact per-row first-seen times.',
            'Simple federal business calendar includes two mourning-day exceptions but is not certified across all historical releases.',
            'H15 next-business-day observation mapping is a sensitivity convention motivated by current release, not verified historical mapping.',
            'Weekend DFF duplicates are not new releases; rate-change windows retain calendar-day definition.',
            'No models trained; no claim of trading execution at retrospective close prices.']}
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
inputs=[DATA/'cleaned_market_prices.csv',DATA/'cleaned_macro_indicators.csv',DATA/'cleaned_cot_positioning.csv',
        PREV/'exploratory_feature_matrix.csv',PREV/'feature_catalog.csv',OUT/'cpi_release_clock_evidence.json',OUT/'source_evidence.json']
manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
 'inputs':[{'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in inputs],
 'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'independent_audit':'not performed','models_trained':False,
 'parameters':{'timezone':'America/New_York, UTC, Asia/Bangkok; date-specific DST','decision_proxy':'17:05NY','source_latency_minutes':[5,60],
               'gold_clock_scenarios':['same_label17:00','next_stored_gold_label17:00'],
               'DXY_clock_proxy':'23:59 label day; not historical vendor close'}}
(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
print(json.dumps(summary,ensure_ascii=False,indent=2))
