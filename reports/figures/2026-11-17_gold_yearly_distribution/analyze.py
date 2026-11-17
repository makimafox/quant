"""Reproducible descriptive EDA; no causal attribution, training or feature selection.

Run from repo root: MPLCONFIGDIR=/private/tmp/quant_matplotlib .venv/bin/python -B <this file>
Daily transformations use consecutive matched labels (no forward filling). CPI and
COT are analysed at native frequency. Forward feature screens reuse explicitly
conditional clock scenarios from the preceding timing audit. Full-year summaries
mean 2017--2025; 2016/2026 are partial. All annual outcome windows end in that year.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, platform, subprocess
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[2]
DATA=ROOT/'src/quant/data/cleaned'
OLD=OUT.parent/'2026-11-16_gold_deep_feature_study'
TIME=OUT.parent/'2026-11-16_gold_timing_audit'
inputs=[DATA/f for f in ['cleaned_market_prices.csv','cleaned_macro_indicators.csv','cleaned_cot_positioning.csv']]
inputs += [OLD/'feature_catalog.csv', TIME/'features_calendar_same_label_gold17.csv', TIME/'features_late_vendor_buffer60min.csv', TIME/'features_calendar_next_gold_label17.csv',TIME/'cpi_release_calendar.csv',TIME/'cot_release_calendar_with_evidence.csv']
market=pd.read_csv(inputs[0],parse_dates=['trade_date'])
macro=pd.read_csv(inputs[1],parse_dates=['obs_date'])
cot=pd.read_csv(inputs[2],parse_dates=['report_date']).sort_values('report_date').set_index('report_date')
assets={s:z.sort_values('trade_date').set_index('trade_date') for s,z in market.groupby('symbol')}
g=assets['XAUUSD']; idx=g.index; lp=np.log(g.close); r=lp.diff(); years=sorted(idx.year.unique())
catalog=pd.read_csv(OLD/'feature_catalog.csv')
F=pd.read_csv(TIME/'features_calendar_same_label_gold17.csv',index_col=0,parse_dates=True).reindex(idx)
assert F.shape==(2581,54) and F.columns.tolist()==catalog.name.tolist()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#fafafa','axes.facecolor':'white','savefig.facecolor':'#fafafa'})
figures=[]
def save(fig,name):
    fig.savefig(OUT/name,dpi=145,bbox_inches='tight');plt.close(fig);figures.append(name)
def stats(x,y,min_n=8):
    z=pd.concat([x.rename('x'),y.rename('y')],axis=1).replace([np.inf,-np.inf],np.nan).dropna()
    a={'n':len(z),'pearson':np.nan,'spearman':np.nan,'slope':np.nan,'r_squared':np.nan}
    if len(z)>=min_n and z.x.nunique()>1 and z.y.nunique()>1:
        a.update(pearson=z.x.corr(z.y),spearman=spearmanr(z.x,z.y).statistic,slope=z.x.cov(z.y)/z.x.var())
        a['r_squared']=a['pearson']**2
    return a
def heat(ax,mat,title,limit=1,fmt='.2f',small=False):
    im=ax.imshow(mat.to_numpy(dtype=float),aspect='auto',vmin=-limit,vmax=limit,cmap='RdBu_r')
    ax.set_xticks(range(len(mat.columns)),mat.columns,rotation=45,ha='right')
    ax.set_yticks(range(len(mat.index)),mat.index,fontsize=8 if small else 10)
    ax.set_title(title,loc='left',fontweight='bold');
    for i in range(len(mat.index)):
        for j in range(len(mat.columns)):
            v=mat.iloc[i,j]
            ax.text(j,i,'--' if pd.isna(v) else format(v,fmt),ha='center',va='center',fontsize=6 if small else 9,color='white' if pd.notna(v) and abs(v)>.58*limit else '#242424')
    return im

# 1. Distribution of raw prices is kept separate from comparable daily returns.
annual=[]
for yr,z in g.groupby(g.index.year):
    # Include cross-year first daily return only where the preceding price exists;
    # annual total uses last close of previous year (first partial year uses first available).
    rr=(100*r.loc[z.index]).dropna(); prev=g.close.loc[g.index<z.index[0]]
    base=prev.iloc[-1] if len(prev) else z.close.iloc[0]
    annual.append(dict(year=int(yr),partial=bool(yr in [years[0],years[-1]]),n_prices=len(z),n_returns=len(rr),start=str(z.index.min().date()),end=str(z.index.max().date()),price_min_usd_oz=z.close.min(),price_median_usd_oz=z.close.median(),price_max_usd_oz=z.close.max(),total_simple_return_pct=100*(z.close.iloc[-1]/base-1),mean_daily_log_pct=rr.mean(),median_daily_log_pct=rr.median(),daily_std_pct=rr.std(),p05_daily_log_pct=rr.quantile(.05),p95_daily_log_pct=rr.quantile(.95),min_daily_log_pct=rr.min(),max_daily_log_pct=rr.max(),big_move_abs_gt2pct_count=int((rr.abs()>2).sum()),big_move_abs_gt2pct_share_pct=100*(rr.abs()>2).mean(),skew=rr.skew(),excess_kurtosis=rr.kurt(),within_year_max_drawdown_pct=100*(z.close/z.close.cummax()-1).min()))
annual=pd.DataFrame(annual);annual.to_csv(OUT/'gold_annual_distribution.csv',index=False)
fig,axs=plt.subplots(2,1,figsize=(13,9),gridspec_kw={'height_ratios':[1,1.15]})
axs[0].plot(g.index,g.close,color='#b37a09',lw=1.2);axs[0].set_ylabel('Gold close (USD / troy oz)');axs[0].set_title('01 | Gold price and distribution of daily changes',loc='left',fontweight='bold')
axs[1].boxplot([(r[idx.year==yr]*100).dropna() for yr in years],tick_labels=[str(y)+('*' if y in [2016,2026] else '') for y in years],showfliers=True,flierprops={'markersize':2,'alpha':.3},patch_artist=True,boxprops={'facecolor':'#ead8a5'})
axs[1].axhline(0,color='gray',lw=.7);axs[1].set_ylabel('Daily log return (%)');axs[1].set_title('Boxes: middle 50%; whiskers: 1.5 IQR; dots: beyond whiskers. * Partial year',fontsize=10)
fig.tight_layout();save(fig,'01_price_and_yearly_distribution.png')
fig,axs=plt.subplots(1,3,figsize=(15,4.5))
labels=[str(y)+('*' if y in [2016,2026] else '') for y in years]
axs[0].bar(labels,annual.daily_std_pct,color='#466789');axs[0].set_ylabel('Daily standard deviation (%)');axs[0].set_title('Typical dispersion')
axs[1].plot(labels,annual.p05_daily_log_pct,'o-',label='5th percentile');axs[1].plot(labels,annual.p95_daily_log_pct,'o-',label='95th percentile');axs[1].set_ylabel('Daily log return (%)');axs[1].legend(fontsize=8);axs[1].set_title('Lower and upper tails')
axs[2].bar(labels,annual.big_move_abs_gt2pct_share_pct,color='#b27055');axs[2].set_ylabel('Share of days with |log return| > 2% (%)');axs[2].set_title('Large daily moves')
for a in axs:a.tick_params(axis='x',rotation=55)
fig.suptitle('02 | Dispersion, tails and large moves by year (* partial)',fontweight='bold');fig.tight_layout();save(fig,'02_yearly_risk_and_tails.png')

# 2. Consecutive matched daily labels: each X change and Gold return spans exactly
# the same two dates. No carry-forward across a missing market observation.
names={'XAGUSD':'Silver','DX-Y.NYB':'DXY','^GSPC':'SP500','^VIX':'VIX'}
daily={};units={'Silver':'1% log price change','DXY':'1% log index change','SP500':'1% log index change','VIX':'1 index-point change','RealYield':'1 bp change','DFF':'1 bp change'}
for symbol,name in names.items():
    z=pd.concat([g.close.rename('gold'),assets[symbol].close.rename('factor')],axis=1).dropna()
    z['gold_log_pct']=100*np.log(z.gold).diff()
    z['x']=z.factor.diff() if name=='VIX' else 100*np.log(z.factor).diff()
    z['previous_label']=z.index.to_series().shift(); z['gap_days']=z.index.to_series().diff().dt.days
    # At most four days: ordinary weekends/holidays, exclude longer data gaps.
    daily[name]=z.loc[z.gap_days<=4,['x','gold_log_pct','previous_label','gap_days']].dropna()
for sid,name in [('DFII10','RealYield'),('DFF','DFF')]:
    s=macro[macro.series_id==sid].set_index('obs_date').value.dropna()
    z=pd.concat([g.close.rename('gold'),s.rename('factor')],axis=1).dropna()
    z['gold_log_pct']=100*np.log(z.gold).diff();z['x']=100*z.factor.diff()
    z['previous_label']=z.index.to_series().shift();z['gap_days']=z.index.to_series().diff().dt.days
    daily[name]=z.loc[z.gap_days<=4,['x','gold_log_pct','previous_label','gap_days']].dropna()
dailyrows=[]
for name,z in daily.items():
    z.to_csv(OUT/f'daily_pairs_{name}.csv',index_label='end_label')
    dailyrows.append(dict(factor=name,period='ALL',x_unit=units[name],y_unit='Gold log return (%)',**stats(z.x,z.gold_log_pct)))
    for yr in years:
        zz=z[(z.index.year==yr)&(z.previous_label.dt.year==yr)]
        dailyrows.append(dict(factor=name,period=str(yr),x_unit=units[name],y_unit='Gold log return (%)',**stats(zz.x,zz.gold_log_pct,30)))
dailystats=pd.DataFrame(dailyrows);dailystats.to_csv(OUT/'daily_relationships_by_year.csv',index=False)
fig,axs=plt.subplots(2,1,figsize=(13,7.5))
for ax,col,title in zip(axs,['pearson','spearman'],['Pearson: linear co-movement','Spearman: ranked co-movement']):
    mat=dailystats[dailystats.period!='ALL'].pivot(index='factor',columns='period',values=col).reindex(list(daily))
    im=heat(ax,mat,title);fig.colorbar(im,ax=ax,shrink=.7,label='Correlation (unitless)')
fig.suptitle('03 | Gold vs factors, same reference interval. NOT a forecast.',fontweight='bold');fig.tight_layout();save(fig,'03_daily_relationships_by_year.png')
fig,axs=plt.subplots(2,3,figsize=(15,9));cmap=plt.get_cmap('viridis',len(years))
for ax,(name,z) in zip(axs.flat,daily.items()):
    ax.scatter(z.x,z.gold_log_pct,c=z.index.year,cmap=cmap,s=8,alpha=.35,vmin=min(years),vmax=max(years))
    st=stats(z.x,z.gold_log_pct);xx=np.array([z.x.min(),z.x.max()]);ax.plot(xx,st['slope']*(xx-z.x.mean())+z.gold_log_pct.mean(),color='#b34a35',lw=1.5)
    ax.set_xlabel(name+' change ('+('bp' if name in ['DFF','RealYield'] else 'index points' if name=='VIX' else 'log %')+')');ax.set_ylabel('Gold log return (%)')
    ax.set_title(f'{name}: r={st["pearson"]:+.2f}, slope={st["slope"]:+.3f}, n={st["n"]}')
fig.suptitle('04 | Daily paired changes; slope is descriptive, not a causal effect',fontweight='bold');fig.tight_layout();save(fig,'04_daily_factor_scatter.png')

# 3. Descriptive joint model of absolute changes. Same-label explanatory analysis;
# all rows use identical complete sample for full and reduced OLS. No forecasting.
X=pd.concat({k:z.x for k,z in daily.items() if k!='DFF'},axis=1)
# Standardise interval: only adjacent gold rows; different matched interval excluded.
for k in X:
    prev=idx.to_series().shift().reindex(daily[k].index)
    X.loc[daily[k].index[daily[k].previous_label.ne(prev)],k]=np.nan
M=X.abs();M['PriorGoldVol20']=100*r.shift().rolling(20).std();M['gold_abs_log_pct']=100*r.abs()
joint=[]
for yr in ['ALL']+years:
    z=M if yr=='ALL' else M[M.index.year==yr]
    z=z.dropna();xx=z.drop(columns='gold_abs_log_pct');yy=z.gold_abs_log_pct.to_numpy()
    if len(z)<50:continue
    def fit_r2(a):
        design=np.column_stack([np.ones(len(a)),a]); fit=np.linalg.lstsq(design,yy,rcond=None)[0]
        return 1-np.sum((yy-design@fit)**2)/np.sum((yy-yy.mean())**2)
    total=fit_r2(xx)
    for k in xx:
        joint.append(dict(year=str(yr),factor=k,n=len(z),full_r_squared=total,drop_one_delta_r_squared=total-fit_r2(xx.drop(columns=k)),classification='CONTEMPORANEOUS_ABSOLUTE_CHANGE_ASSOCIATION_NOT_FEATURE_IMPORTANCE'))
joint=pd.DataFrame(joint);joint.to_csv(OUT/'absolute_change_joint_descriptive.csv',index=False)
fig,ax=plt.subplots(figsize=(13,4.5));mat=100*joint[joint.year!='ALL'].pivot(index='factor',columns='year',values='drop_one_delta_r_squared')
im=ax.imshow(mat,aspect='auto',cmap='YlGnBu',vmin=0,vmax=max(1,mat.max().max()));ax.set_xticks(range(len(mat.columns)),mat.columns,rotation=45);ax.set_yticks(range(len(mat.index)),mat.index)
for i in range(len(mat)):
    for j in range(len(mat.columns)):ax.text(j,i,f'{mat.iloc[i,j]:.1f}',ha='center',va='center',fontsize=9,color='white' if mat.iloc[i,j]>mat.max().max()*.6 else '#222')
fig.colorbar(im,ax=ax,label='Drop-one change in R-squared (percentage points)');ax.set_title('05 | Unique linear association with SIZE of same-day Gold move\nControls: absolute factor changes + prior Gold volatility; no causal attribution',loc='left',fontweight='bold');fig.tight_layout();save(fig,'05_absolute_move_joint_associations.png')

# 4. Native COT: previous report-date to current report-date prices, descriptive.
cg=pd.merge_asof(pd.DataFrame({'report_date':cot.index}),g[['close']].reset_index().rename(columns={'trade_date':'gold_label'}),left_on='report_date',right_on='gold_label',direction='backward',tolerance=pd.Timedelta(days=4)).set_index('report_date')
C=pd.DataFrame(index=cot.index);C['gold_label']=cg.gold_label
C['gold_log_pct']=100*np.log(cg.close).diff();C['spec_share_pct']=100*cot.net_speculative_position/cot.open_interest
C['spec_share_change_pp']=C.spec_share_pct.diff();C['oi_log_pct']=100*np.log(cot.open_interest).diff()
C['long_change_scaled_pp']=100*cot.noncomm_long.diff()/cot.open_interest.shift();C['short_change_scaled_pp']=100*cot.noncomm_short.diff()/cot.open_interest.shift()
C['previous_reference']=C.index.to_series().shift();C.to_csv(OUT/'native_cot_weekly.csv',index_label='reference_date')
native=[]
def native_stats(frame,xs,frequency):
    for x in xs:
        native.append(dict(frequency=frequency,factor=x,period='ALL',**stats(frame[x],frame.gold_log_pct)))
        for yr in years:
            zz=frame[(frame.index.year==yr)&(frame.previous_reference.dt.year==yr)]
            native.append(dict(frequency=frequency,factor=x,period=str(yr),**stats(zz[x],zz.gold_log_pct,8)))
native_stats(C,['spec_share_change_pp','oi_log_pct','long_change_scaled_pp','short_change_scaled_pp'],'weekly_reference_NOT_RELEASE')
fig,axs=plt.subplots(2,2,figsize=(13,8));cxs=['spec_share_change_pp','oi_log_pct','long_change_scaled_pp','short_change_scaled_pp']
for ax,x in zip(axs.flat,cxs):
    zz=C[[x,'gold_log_pct']].dropna();st=stats(zz[x],zz.gold_log_pct)
    ax.scatter(zz[x],zz.gold_log_pct,s=13,alpha=.4,color='#446d92');ax.set_xlabel(x+' ('+('log %' if x=='oi_log_pct' else 'pp')+')');ax.set_ylabel('Gold change over report interval (log %)');ax.set_title(f'r={st["pearson"]:+.2f}; n={st["n"]} reports')
fig.suptitle('06 | COT changes and Gold during the SAME report interval\nDescriptive only: report becomes public later; stocks of positions are not cash flows',fontweight='bold');fig.tight_layout();save(fig,'06_cot_native_weekly.png')

# 5. Complete monthly Gold closes only; first and last partial months excluded.
mc=g.close.resample('ME').last();mc=mc[(mc.index.to_period('M')>idx[0].to_period('M'))&(mc.index.to_period('M')<idx[-1].to_period('M'))]
# Need first partial month's end as baseline for October2016, but not as a return observation.
allmc=g.close.resample('ME').last();mr=(100*np.log(allmc).diff()).reindex(mc.index);mr.index=mr.index.to_period('M').to_timestamp()
cpi=macro[macro.series_id=='CPIAUCSL'].set_index('obs_date').value.sort_index().asfreq('MS')
P=pd.DataFrame({'cpi_index':cpi,'cpi_mom_pct':100*(cpi/cpi.shift()-1),'cpi_yoy_pct':100*(cpi/cpi.shift(12)-1),'cpi_accel3_pp':100*(cpi/cpi.shift(12)-1)-100*(cpi.shift(3)/cpi.shift(15)-1)})
P['gold_log_pct']=mr;P['previous_reference']=P.index.to_series()-pd.offsets.MonthBegin(1);P.to_csv(OUT/'native_cpi_monthly.csv',index_label='reference_month')
native_stats(P,['cpi_mom_pct','cpi_yoy_pct','cpi_accel3_pp'],'monthly_reference_NOT_RELEASE')
native=pd.DataFrame(native);native.to_csv(OUT/'native_frequency_relationships.csv',index=False)
fig,axs=plt.subplots(1,3,figsize=(15,4.6))
for ax,x in zip(axs,['cpi_mom_pct','cpi_yoy_pct','cpi_accel3_pp']):
    zz=P[[x,'gold_log_pct']].dropna();st=stats(zz[x],zz.gold_log_pct)
    ax.scatter(zz[x],zz.gold_log_pct,c=zz.index.year,cmap='viridis',s=25,alpha=.65);ax.set_xlabel(x+' ('+('pp' if x.endswith('_pp') else '%')+')');ax.set_ylabel('Gold same-month log return (%)');ax.set_title(f'r={st["pearson"]:+.2f}; n={st["n"]} months')
fig.suptitle('07 | Monthly CPI vs SAME reference-month Gold return\nCPI is published later; latest-vintage values, no surprise measure',fontweight='bold');fig.tight_layout();save(fig,'07_cpi_native_monthly.png')

# 6. All54 forward screens, correct annual endpoint, 1/5/20/60 gold rows.
outcomes={};endpoints={}
for h in [1,5,20,60]:
    outcomes[f'return_{h}']=100*(lp.shift(-h)-lp)
    outcomes[f'risk_{h}']=100*pd.concat([r.shift(-k)**2 for k in range(1,h+1)],axis=1).mean(axis=1,skipna=False).pow(.5)
    endpoints[h]=pd.Series(idx,index=idx).shift(-h)
screen=[]
for key in F:
    for name,y in outcomes.items():
        h=int(name.split('_')[1]);common=dict(feature=key,outcome=name,horizon_gold_rows=h)
        screen.append({**common,'period':'ALL',**stats(F[key],y,30)})
        for yr in years:
            mask=(idx.year==yr)&(endpoints[h].dt.year==yr)
            screen.append({**common,'period':str(yr),**stats(F[key].where(mask),y,30)})
screen=pd.DataFrame(screen);screen.to_csv(OUT/'feature_forward_relationships_all54.csv',index=False)
for outcome,name,title in [('return_20','08_feature_return20_by_year.png','08 | All54 features vs NEXT20 Gold-row log return'),('risk_5','09_feature_risk5_by_year.png','09 | All54 features vs NEXT5 Gold-row daily risk')]:
    ss=screen[(screen.outcome==outcome)&(screen.period!='ALL')]
    mat=ss.pivot(index='feature',columns='period',values='pearson').reindex(catalog.name)
    mat.index=catalog.id+' '+catalog.name
    fig,ax=plt.subplots(figsize=(15,20));im=heat(ax,mat,title+'\nUnitless Pearson r; annual targets end in same year; -- insufficient/constant',small=True);fig.colorbar(im,ax=ax,shrink=.35,label='Correlation (not accuracy)');fig.tight_layout();save(fig,name)

# Sensitivity: keep identical valid rows for all three timing scenarios.
alternatives=[F]+[pd.read_csv(TIME/f'features_{s}.csv',index_col=0,parse_dates=True).reindex(idx) for s in ['calendar_next_gold_label17','late_vendor_buffer60min']]
sen=[]
for key in F:
    for oname in ['return_20','risk_5']:
        y=outcomes[oname];valid=y.notna()
        for fm in alternatives:valid &= fm[key].notna()
        for scenario,fm in zip(['same_label17_proxy','next_gold_label17_proxy','late_vendor60min_proxy'],alternatives):
            sen.append(dict(feature=key,outcome=oname,scenario=scenario,**stats(fm[key].where(valid),y.where(valid),30)))
pd.DataFrame(sen).to_csv(OUT/'three_clock_scenarios_same_sample.csv',index=False)

# 7. Pooled vs within-year risk association; fixed prior thresholds, no optimisation.
xx=F.atr14_fraction;yy=outcomes['risk_5'];z=pd.concat([xx.rename('x'),yy.rename('y')],axis=1).dropna()
demean=z-z.groupby(z.index.year).transform('mean');pooled=stats(z.x,z.y);within=stats(demean.x,demean.y)
states=[]
for yr in ['ALL']+years:
    ym=pd.Series(True,index=idx) if yr=='ALL' else pd.Series((idx.year==yr)&(endpoints[5].dt.year==yr),index=idx)
    for label,mask in [('quiet_ratio_lt075',F.vol_ratio5_60<.75),('high_ratio_gt150',F.vol_ratio5_60>1.5)]:
        valid=ym&mask&yy.notna();ep=(valid&~valid.shift(fill_value=False)).sum()
        states.append(dict(year=str(yr),state=label,n_days=int(valid.sum()),contiguous_runs=int(ep),future5_daily_rms_mean_pct=yy[valid].mean()))
pd.DataFrame(states).to_csv(OUT/'risk_states_by_year.csv',index=False)
fig,axs=plt.subplots(1,3,figsize=(15,4.8))
axs[0].scatter(z.x*100,z.y,s=6,alpha=.2);axs[0].set_xlabel('Past14 true-range / price (%)');axs[0].set_ylabel('NEXT5 daily RMS log return (%)');axs[0].set_title(f'All years pooled: r={pooled["pearson"]:+.2f}')
ar=screen[(screen.feature=='atr14_fraction')&(screen.outcome=='risk_5')&(screen.period!='ALL')]
axs[1].bar(ar.period,ar.pearson,color=['#b05f52' if x<0 else '#507a92' for x in ar.pearson]);axs[1].tick_params(axis='x',rotation=60);axs[1].set_ylabel('Within-year correlation (unitless)');axs[1].set_title('Some years are weak or reverse')
axs[2].bar(['Pooled','Year means\nremoved'],[pooled['pearson'],within['pearson']],color=['#b89145','#507a92']);axs[2].set_ylabel('Correlation (unitless)');axs[2].set_title('Between-year differences boost pooled r')
fig.suptitle('10 | Risk persistence: evidence is stronger than for direction, but not universal',fontweight='bold');fig.tight_layout();save(fig,'10_risk_persistence_and_year_effect.png')

# 8. Calendar-month returns: a calendar pattern needs repeated independent years.
month=pd.DataFrame({'gold_month_log_pct':mr});month['year']=month.index.year;month['month']=month.index.month
month.to_csv(OUT/'gold_complete_month_returns.csv',index_label='month')
season=month.groupby('month').gold_month_log_pct.agg(['count','mean','median','std']);season['positive_years']=month.groupby('month').gold_month_log_pct.apply(lambda s:int((s>0).sum()));season.to_csv(OUT/'calendar_month_descriptive.csv')
fig,axs=plt.subplots(2,1,figsize=(13,8),gridspec_kw={'height_ratios':[2,1]})
mat=month.pivot(index='year',columns='month',values='gold_month_log_pct').reindex(columns=range(1,13));im=heat(axs[0],mat,'11 | Calendar-month Gold return (log %), complete months only',limit=15,fmt='.1f');fig.colorbar(im,ax=axs[0],label='Monthly log return (%)',shrink=.8)
axs[1].bar(season.index,season['mean'],color='#ad8b42');axs[1].set_xticks(range(1,13));axs[1].set_xlabel('Calendar month');axs[1].set_ylabel('Mean monthly log return (%)')
for m,zs in season.iterrows():axs[1].text(m,zs['mean'],f'{int(zs.positive_years)}/{int(zs["count"])}',ha='center',va='bottom' if zs['mean']>=0 else 'top',fontsize=9)
axs[1].set_title('Labels: positive years / observed years. Few repetitions; no proven seasonal edge.');fig.tight_layout();save(fig,'11_calendar_month_patterns.png')

# 9. Four named windows chosen for communication, not optimised event statistics.
cases=[('2020-02-01','2020-04-30'),('2022-04-01','2022-10-31'),('2025-01-01','2025-12-31'),('2026-01-01','2026-09-24')]
ry=macro[macro.series_id=='DFII10'].set_index('obs_date').value.dropna()
fig,axs=plt.subplots(3,4,figsize=(19,10))
for j,(a,b) in enumerate(cases):
    for symbol,label,color in [('XAUUSD','Gold','#ac780c'),('XAGUSD','Silver','#758491'),('DX-Y.NYB','DXY','#49786f')]:
        s=assets[symbol].close.loc[a:b];axs[0,j].plot(s.index,100*(s/s.iloc[0]-1),label=label,color=color,lw=1.2)
    s=ry.loc[a:b];axs[1,j].plot(s.index,100*(s-s.iloc[0]),color='#6b6eaa');axs[1,j].axhline(0,color='gray',lw=.5)
    s=C.spec_share_pct.loc[a:b];axs[2,j].plot(s.index,s,color='#6e526f');axs[0,j].set_title(a[:4]+' ('+a[5:7]+'--'+b[5:7]+')');axs[0,j].legend(fontsize=8)
    for ax in axs[:,j]:ax.tick_params(axis='x',rotation=40,labelsize=7)
axs[0,0].set_ylabel('From window first close (%)');axs[1,0].set_ylabel('Real yield change (bp)');axs[2,0].set_ylabel('COT net non-commercial\nshare of OI (%)')
fig.suptitle('12 | Concrete episodes: simultaneous paths do not prove which factor caused Gold\nReference-date charts; COT released later; each market uses its own first observed close',fontweight='bold');fig.tight_layout();save(fig,'12_four_episodes.png')

# 10. Consistency screen across horizons for a fixed representative set.
selected=['momentum_20','path_efficiency20','atr14_fraction','realized_vol_20','vol_ratio5_60','drawdown60','gold_silver_correlation60','dxy_momentum5','real_yield_change5','cpi_acceleration3m','cot_net_change4w','cot_crowding_percentile3y','yield_dollar_joint_pressure','equity_fear_joint_flag','crowding_x_drawdown','risk_adjusted_momentum20']
fig,axs=plt.subplots(1,2,figsize=(14,9))
for ax,kind in zip(axs,['return','risk']):
    ss=screen[(screen.feature.isin(selected))&(screen.period=='ALL')&screen.outcome.str.startswith(kind+'_')]
    mat=ss.pivot(index='feature',columns='horizon_gold_rows',values='pearson').reindex(selected)
    im=heat(ax,mat,kind+' outcome: NEXT gold rows');fig.colorbar(im,ax=ax,shrink=.4,label='Correlation (unitless)')
fig.suptitle('13 | Horizon matters: direction and risk are different outcomes\nPrimary clock proxy; complete forward windows only; exploratory, overlapping targets',fontweight='bold');fig.tight_layout();save(fig,'13_horizons_and_outcomes.png')

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
summary={'client_analysis_date':'2026-11-17','executed_utc':datetime.now(timezone.utc).isoformat(),'classification':'DESCRIPTIVE_EXPLORATION_NOT_CAUSAL_NOT_PREDICTIVE_VALIDATION','gold_prices':len(g),'daily_returns':int(r.notna().sum()),'gold_start':str(idx.min().date()),'gold_end':str(idx.max().date()),'full_years':list(range(2017,2026)),'partial_years':[2016,2026],'features':54,'forward_screen_rows':len(screen),'figures':figures,'risk_pooled_r':pooled['pearson'],'risk_year_mean_removed_r':within['pearson'],'native_cpi_months_nonmissing':int(cpi.notna().sum()),'cot_reports':len(cot),'annual_forward_endpoint_rule':'Origin and final target date are in the same calendar year; pooled unrestricted','limitations':['Latest-vintage CPI; no historical first-release values or consensus.','Market bar closes and feed first-seen times unverified; timing matrices are scenarios, not certified PIT.','COT reference date differs from publication; exceptions and evidence status preserved in prior timing audit.','No FOMC-surprise or intraday event study.','Overlapping forward returns, serially dependent observations and multiple exploratory comparisons.','Annual n counts daily rows, not independent macro/COT releases.','Joint model uses simultaneous absolute factor moves; delta R2 is descriptive unique linear association, not causal attribution or out-of-sample importance.','Source data end Sep24,2026, not current market data.','No model training or untouched test evaluation.']}
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
manifest={'inputs':[{'path':str(p.relative_to(ROOT)),'sha256':digest(p)} for p in inputs],'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'branch':subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),'command':'MPLCONFIGDIR=/private/tmp/quant_matplotlib .venv/bin/python -B reports/figures/2026-11-17_gold_yearly_distribution/analyze.py','parameters':{'horizons_gold_rows':[1,5,20,60],'correlation_min_n_daily':30,'correlation_min_n_native':8,'same_label_pair_max_gap_calendar_days':4,'joint_response':'absolute daily gold log return %','joint_factors':['abs Silver log%','abs DXY log%','abs SP500 log%','abs VIX points','abs real yield bp','prior Gold20-row std %'],'no_threshold_or_window_optimisation':True}}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(summary,ensure_ascii=False,indent=2))
