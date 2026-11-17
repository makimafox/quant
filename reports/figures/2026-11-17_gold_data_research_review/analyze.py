"""Inspect actual local inputs and compute12 research prototypes, not production features.

No external data are used in numerical results. Rolling OLS is only a trailing
descriptive transformation, not a trained/tested forecasting model. Publication
ages inherit the timing audit's unverified clock scenarios. No novelty claim.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2];DATA=ROOT/'src/quant/data/cleaned'
TIME=OUT.parent/'2026-11-16_gold_timing_audit';YEAR=OUT.parent/'2026-11-17_gold_yearly_distribution'
files=[DATA/f for f in ['cleaned_market_prices.csv','cleaned_macro_indicators.csv','cleaned_cot_positioning.csv']]
market=pd.read_csv(files[0],parse_dates=['trade_date']);macro=pd.read_csv(files[1],parse_dates=['obs_date']);cot=pd.read_csv(files[2],parse_dates=['report_date'])
prev=json.loads((YEAR/'manifest.json').read_text());inventory=[];samples=[]
units={'XAUUSD':'USD/troy ounce','XAGUSD':'USD/troy ounce','DX-Y.NYB':'index points','^GSPC':'index points','^VIX':'index points','CPIAUCSL':'index,1982-1984=100,seasonally adjusted','DFF':'percent per annum','DFII10':'percent per annum','GOLD':'contracts; net position is long minus short'}
for file,frame,date,key,value in zip(files,[market,macro,cot],['trade_date','obs_date','report_date'],['symbol','series_id','commodity'],['close','value','net_speculative_position']):
    for k,z in frame.groupby(key):
        z=z.sort_values(date);ds=z[date].drop_duplicates().sort_values();days=ds.diff().dt.days
        inventory.append({'source_file':str(file.relative_to(ROOT)),'series':k,'rows':len(z),'nonmissing_values':int(z[value].notna().sum()),'missing_values':int(z[value].isna().sum()),'duplicate_keys':int(z[date].duplicated().sum()),'first_date':str(ds.min().date()),'last_date':str(ds.max().date()),'median_spacing_days':days.median(),'unit':units[k],'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'matches_previous_analysis':hashlib.sha256(file.read_bytes()).hexdigest()==next(x['sha256'] for x in prev['inputs'] if x['path']==str(file.relative_to(ROOT)))})
        for _,row in pd.concat([z.head(2),z.tail(2)]).iterrows():
            d={'series':k,'date':str(row[date].date()),'value':row[value],'unit':units[k]}
            if key=='commodity':d.update(open_interest=int(row.open_interest),noncomm_long=int(row.noncomm_long),noncomm_short=int(row.noncomm_short))
            samples.append(d)
pd.DataFrame(inventory).to_csv(OUT/'actual_data_inventory.csv',index=False)
pd.DataFrame(samples).to_csv(OUT/'actual_rows_first_last.csv',index=False)
g=market[market.symbol=='XAUUSD'].sort_values('trade_date').set_index('trade_date');idx=g.index;lp=np.log(g.close);r=lp.diff()
extremes=[]
for symbol in ['XAUUSD','XAGUSD']:
    z=market[market.symbol==symbol].sort_values('trade_date').set_index('trade_date');rr=100*np.log(z.close).diff()
    for d in rr.abs().nlargest(5).index:extremes.append({'symbol':symbol,'date':str(d.date()),'open':z.loc[d,'open'],'high':z.loc[d,'high'],'low':z.loc[d,'low'],'close':z.loc[d,'close'],'log_change_pct':rr.loc[d],'ohlc_valid':z.loc[d,'ohlc_valid'],'status':'OBSERVED_FILE_ROW_NOT_INDEPENDENTLY_PRICE_VERIFIED'})
pd.DataFrame(extremes).to_csv(OUT/'extreme_rows_for_source_review.csv',index=False)
F=pd.read_csv(TIME/'features_calendar_same_label_gold17.csv',index_col=0,parse_dates=True)
avail=pd.read_csv(TIME/'input_availability_PROXY_calendar_same_label_gold17.csv',index_col=0,parse_dates=True)
decision=(idx+pd.Timedelta(hours=17,minutes=5)).tz_localize('America/New_York').tz_convert('UTC')
def age(col):
    a=pd.to_datetime(avail[col],utc=True);return (pd.Series(decision,index=idx)-a).dt.total_seconds()/86400
P=pd.DataFrame(index=idx);meta=[]
def add(id,name,label,unit,reason,formula,s,deps,relation):
    P[name]=s
    meta.append(dict(id=id,name=name,label_th=label,unit=unit,reason_th=reason,formula=formula,dependencies=deps,relation_to_prior_work=relation,status='COMPUTED_EXPLORATORY_NOT_MODEL_VALIDATED_NOT_NOVELTY_CLAIM'))
# 120 preceding gold origins only; no future outcomes used in the transformation.
Z=pd.DataFrame({'gold5':100*F.momentum_5,'dxy5':100*F.dxy_momentum5,'ry5_bp':100*F.real_yield_change5,'sp5':100*F.sp500_momentum5})
coef=pd.DataFrame(index=idx,columns=['intercept','dxy','ry','sp','residual'],dtype=float)
fitlog=[]
for i in range(120,len(Z)):
    tr=Z.iloc[i-120:i].dropna();now=Z.iloc[i]
    if len(tr)<100 or now.isna().any():continue
    xx=np.column_stack([np.ones(len(tr)),tr[['dxy5','ry5_bp','sp5']].to_numpy()]);yy=tr.gold5.to_numpy()
    b,_,rank,_=np.linalg.lstsq(xx,yy,rcond=None)
    if rank!=4:continue
    residual=now.gold5-np.dot(np.r_[1,now[['dxy5','ry5_bp','sp5']].to_numpy()],b)
    coef.iloc[i]=[*b,residual]
    fitlog.append({'origin':str(idx[i].date()),'training_first':str(tr.index.min().date()),'training_last':str(tr.index.max().date()),'n_training':len(tr),'max_training_index_before_origin':bool(tr.index.max()<idx[i]),'note':'past5 return explanatory regression on factors already available under proxy; not contemporaneous causal exposure'})
pd.DataFrame(fitlog).to_csv(OUT/'rolling_transformation_fit_audit.csv',index=False)
add('P01','known_context_dollar_slope120','ความไวต่อดอลลาร์ในบริบทข้อมูลที่ทราบ','Gold log % per DXY log %','ให้ความสัมพันธ์เปลี่ยนตามช่วงแทนใช้ค่าคงที่ทุกปี','OLS gold5~known dxy5+known ry5+known sp5;120 preceding rows,min100',coef.dxy,'G03/G22/G27/G23','extension of existing rolling relationship concepts; not a causal beta')
add('P02','known_context_yield_slope120','ความไวต่อผลตอบแทนจริงในบริบทที่ทราบ','Gold log % per1bp','แยกช่วงทองตอบสนองต่ออัตราแรงกับช่วงที่อ่อนลง','same trailing OLS; coefficient of known ry5 in bp',coef.ry,'G03/G22/G27/G23','extension; proxy timing differs from synchronous structural exposure')
add('P03','gold_beyond_known_context5','แรงทองที่เกินเส้นอธิบายจากข้อมูลที่ทราบ','Gold log %','ดูว่าราคาแข็งหรืออ่อนเกินภาพที่ดอลลาร์ อัตรา และหุ้นบอกแค่ไหน','gold5-current fitted value from strictly prior120 gold origins',coef.residual,'G03/G22/G27/G23','extends G21/G47 residual/divergence idea; missing factors can enter residual')
valid=F[['momentum_5','dxy_momentum5','real_yield_change5']].notna().all(axis=1)
add('P04','gold_resilience_joint_pressure','ทองขึ้นขณะดอลลาร์และผลตอบแทนจริงเพิ่ม','0/1','ทดสอบว่าทองยืนได้ทั้งที่มีแรงกดดันร่วม','1[goldmom5>0,dxy5>0,ry5>0]',((F.momentum_5>0)&(F.dxy_momentum5>0)&(F.real_yield_change5>0)).astype(float).where(valid),'G02/G22/G27','conditional extension of G49, not new source information')
cv=F[['cot_long_add4w','cot_short_add4w','cot_net_change4w']].notna().all(axis=1)
add('P05','cot_net_up_with_long_add','ซื้อสุทธิเพิ่มพร้อมยอดฝั่งซื้อเพิ่ม','0/1','แยกองค์ประกอบของยอดสุทธิที่เพิ่ม','1[delta net share4>0,delta long4>0]',((F.cot_net_change4w>0)&(F.cot_long_add4w>0)).astype(float).where(cv),'G39/G41','conditioning of existing decomposed COT, can overlap P06')
add('P06','cot_net_up_with_short_reduction','ซื้อสุทธิเพิ่มพร้อมยอดฝั่งขายลด','0/1','ยอดสุทธิเพิ่มอาจมาจากปิดขาย ไม่ได้เพิ่มซื้ออย่างเดียว','1[delta net share4>0,delta short4<0]',((F.cot_net_change4w>0)&(F.cot_short_add4w<0)).astype(float).where(cv),'G39/G42','conditioning; P05 and P06 can both equal1; not proof of actual short-cover trades')
ca=age('cot_net_change4w').where(F.cot_net_change4w.notna());pa=age('cpi_yoy').where(F.cpi_yoy.notna())
add('P07','cot_publication_proxy_age_days','รายงาน COT ที่ใช้เผยแพร่มานานเท่าไร','calendar days','ค่าซื้อสุทธิเท่าเดิมแต่รายงานใหม่กับค้างนานให้ความมั่นใจต่างกัน','decision proxy minus selected report availability proxy',ca,'COT availability audit','availability metadata, distinct from position value; inherits calendar uncertainty')
add('P08','cot_delta4_age_weighted','แรงเปลี่ยน COT ถ่วงตามอายุรายงาน','percentage points of OI share','ทดลองให้รายงานเก่ามีน้ำหนักลดลง แทนเชื่อเท่ารายงานใหม่','100*delta net share4*exp(-publication proxy age/7days)',100*F.cot_net_change4w*np.exp(-ca/7),'G39/P07','chosen7day e-folding is unvalidated; compare14day in sensitivity, not optimised')
add('P09','cpi_publication_proxy_age_days','เงินเฟ้อที่ทราบประกาศมานานเท่าไร','calendar days','ช่วยแยกวันใกล้ข่าวกับช่วงที่ข้อมูลยังคงเดิม','decision proxy minus CPI availability proxy',pa,'CPI availability audit','metadata; actual archive date verified but feed receipt/vintage unverified')
prior_high=g.high.shift().rolling(20).max();valid=prior_high.notna()
add('P10','failed_high_breakout20','ราคาทะลุยอดเก่าแต่ปิดกลับต่ำกว่า','0/1','แยกการขึ้นต่อได้จริงจากขึ้นแล้วรักษาราคาไว้ไม่ได้','1[high>max(high prior20),close<max(high prior20)]',((g.high>prior_high)&(g.close<prior_high)).astype(float).where(valid),'Gold OHLC','related to earlier OHLC/breakout families; no novelty or forecasting-benefit claim')
span=(g.high-g.low).replace(0,np.nan)
add('P11','close_location_in_bar','ราคาปิดอยู่ส่วนบนหรือล่างของช่วงวัน','score -1 to+1','วันแกว่งกว้างแต่ปิดบนกับปิดล่างอาจมีความหมายต่างกัน','(2close-high-low)/(high-low)',(2*g.close-g.high-g.low)/span,'Gold OHLC','ALREADY IN REPOSITORY xauusd_snapshot_close_location_value; extends snapshot to exploratory historical calculation')
add('P12','upper_wick_fraction','ขึ้นไปสูงแล้วถูกกดกลับมากแค่ไหน','fraction0to1','ดูแรงที่ราคาไม่สามารถรักษาบริเวณสูงของวันไว้ได้','(high-max(open,close))/(high-low)',(g.high-g[['open','close']].max(axis=1))/span,'Gold OHLC','Qlib kbar style; related to old OHLC features; not proof of selling cause')
assert P.shape==(2581,12)
P.to_csv(OUT/'project_only_prototype_matrix.csv',index_label='gold_label');pd.DataFrame(meta).to_csv(OUT/'project_only_prototype_catalog.csv',index=False)
future={'return20':100*(lp.shift(-20)-lp),'risk5':100*pd.concat([r.shift(-k)**2 for k in range(1,6)],axis=1).mean(axis=1,skipna=False).pow(.5)}
screens=[]
for col in P:
    for outcome,y in future.items():
        horizon=20 if outcome=='return20' else 5;end=pd.Series(idx,index=idx).shift(-horizon)
        for yr in ['ALL']+list(range(2016,2027)):
            mask=pd.Series(True,index=idx) if yr=='ALL' else pd.Series((idx.year==yr)&(end.dt.year==yr),index=idx)
            z=pd.concat([P[col].where(mask).rename('x'),y.where(mask).rename('y')],axis=1).dropna()
            ok=len(z)>=30 and z.x.nunique()>1
            screens.append({'feature':col,'outcome':outcome,'period':str(yr),'n_days':len(z),'pearson':z.x.corr(z.y) if ok else np.nan,'active_rows':int((z.x!=0).sum()),'contiguous_nonzero_runs':int(((z.x!=0)&~(z.x!=0).shift(fill_value=False)).sum())})
screen=pd.DataFrame(screens);screen.to_csv(OUT/'prototype_descriptive_forward_screen.csv',index=False)
decay=pd.DataFrame({'age_days':ca,'net_change4_pp':100*F.cot_net_change4w,'decay7':P.cot_delta4_age_weighted,'decay14':100*F.cot_net_change4w*np.exp(-ca/14)})
decay.to_csv(OUT/'cot_age_decay_sensitivity.csv',index_label='gold_label')
cor=F.dropna().corr().abs();pairs=[]
for i,k in enumerate(F):
    for q in list(F)[i+1:]:
        if cor.loc[k,q]>=.95:pairs.append({'feature_a':k,'feature_b':q,'absolute_r':cor.loc[k,q]})
pd.DataFrame(pairs).to_csv(OUT/'old54_redundancy_ge095_complete_rows.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,1,figsize=(13,7));inv=pd.DataFrame(inventory)
axs[0].bar(inv.series,inv.nonmissing_values,color='#537b8b');axs[0].set_ylabel('Stored nonmissing observations');axs[0].set_title('01 | Actual local inputs: native frequencies differ',loc='left',fontweight='bold')
for i,z in inv.iterrows():axs[0].text(i,z.nonmissing_values,str(z.nonmissing_values),ha='center',va='bottom',fontsize=9)
axs[1].bar(['Gold rows','All54 complete rows','COT reports','Valid CPI months'],[len(g),int(F.notna().all(axis=1).sum()),len(cot),int(macro.loc[macro.series_id=='CPIAUCSL','value'].notna().sum())],color=['#b18b41','#537b8b','#92759c','#76926f']);axs[1].set_ylabel('Count (different kinds, not comparable i.i.d. trials)');axs[1].set_title('Repeating a monthly/weekly value on daily rows does not create new releases',fontsize=11)
fig.tight_layout();fig.savefig(OUT/'01_actual_data_counts.png',dpi=145,bbox_inches='tight');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(15,7))
for ax,outcome in zip(axs,['return20','risk5']):
    s=screen[(screen.period=='ALL')&(screen.outcome==outcome)].set_index('feature').reindex(P.columns)
    ax.barh([m['id']+' '+m['name'] for m in meta],s.pearson,color=['#587f92' if x<0 else '#b58c48' for x in s.pearson]);ax.set_xlim(-.6,.6);ax.axvline(0,color='#777',lw=.7);ax.set_xlabel('Pearson r (not accuracy)');ax.set_title('Next20 log return' if outcome=='return20' else 'Next5 daily RMS risk');ax.invert_yaxis()
fig.suptitle('02 |12 project-only prototypes: calculation is not validation\nFull-history exploration, clock proxy, no untouched test or forecast-model training',fontweight='bold');fig.tight_layout();fig.savefig(OUT/'02_prototypes_exploratory.png',dpi=145,bbox_inches='tight');plt.close(fig)
fig,axs=plt.subplots(3,1,figsize=(13,9),sharex=True)
for ax,col,label in zip(axs,['known_context_dollar_slope120','known_context_yield_slope120','gold_beyond_known_context5'],['Gold log% / DXY log%','Gold log% / real-yield bp','Gold log% beyond known context']):
    ax.plot(P.index,P[col],lw=.8,color='#4a768c');ax.axhline(0,color='#888',lw=.6);ax.set_ylabel(label)
axs[0].set_title('03 | Context changes:120 prior origins, min100 complete rows\nDelayed factors already known under the timing proxy; not causal/synchronous betas',loc='left',fontweight='bold');fig.tight_layout();fig.savefig(OUT/'03_changing_context.png',dpi=145,bbox_inches='tight');plt.close(fig)
facts={'client_date':'2026-11-17','executed_utc':datetime.now(timezone.utc).isoformat(),'docker_status':'READ_ONLY_DOCKER_PS_DAEMON_UNAVAILABLE','empirical_source':'existing local cleaned CSV files, no external empirical dataset imported','gold_rows':len(g),'valid_cpi_months':118,'cot_reports':len(cot),'all54_complete_days':int(F.notna().all(axis=1).sum()),'all54_complete_start':str(F.dropna().index.min().date()),'all54_complete_end':str(F.dropna().index.max().date()),'old54_abs_r_ge095_pairs':len(pairs),'prototype_columns':len(P.columns),'rolling_ols_fits':len(fitlog),'forecast_model_training':False,'novelty_claim':False,'independent_out_of_sample_validation':False,'gold_py_bytes':(ROOT/'src/quant/features/gold.py').stat().st_size}
(OUT/'facts.json').write_text(json.dumps(facts,ensure_ascii=False,indent=2))
manifest={'inputs':[{'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files+[TIME/'features_calendar_same_label_gold17.csv',TIME/'input_availability_PROXY_calendar_same_label_gold17.csv']],'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'branch':subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),'parameters':{'rolling_OLS_previous_origins':120,'min_complete_training_rows':100,'native_COT_decay_e_folding_days':[7,14],'fixed_forward_outcomes':['return20','risk5'],'annual_target_end_same_year':True},'classification':'RESEARCH_EXPLORATION_ONLY'}
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(facts,ensure_ascii=False,indent=2))
