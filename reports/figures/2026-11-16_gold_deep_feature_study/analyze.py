"""Exploratory gold feature study. No model fitting or held-out performance claims.

Run from repository root with .venv/bin/python. Inputs are read-only.
Every future outcome below is a retrospective analysis label, never an input feature.
"""
from pathlib import Path
import hashlib, json, platform, subprocess, sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import statsmodels.api as sm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
DATA = ROOT / 'src/quant/data/cleaned'
INPUTS = [DATA / x for x in ['cleaned_market_prices.csv', 'cleaned_macro_indicators.csv',
                            'cleaned_cot_positioning.csv', 'quality/clean_run_manifest.json']]
market = pd.read_csv(INPUTS[0], parse_dates=['trade_date'])
macro = pd.read_csv(INPUTS[1], parse_dates=['obs_date'])
cot = pd.read_csv(INPUTS[2], parse_dates=['report_date']).sort_values('report_date').set_index('report_date')
assets = {s: g.sort_values('trade_date').set_index('trade_date') for s, g in market.groupby('symbol')}
gold = assets['XAUUSD']; idx = gold.index; close = gold.close; lp = np.log(close); r = lp.diff()
silver = assets['XAGUSD'].close
N = len(idx)

def asof_frame(frame, delay, max_age):
    """Date-label sensitivity assumption, not verified historical publication time."""
    f = frame.copy().rename_axis('reference_date').reset_index()
    available = pd.DatetimeIndex(f['reference_date'])
    for offset in delay if isinstance(delay, tuple) else (delay,):
        available = available + offset
    f['available_date'] = available
    f = f.sort_values('available_date')
    z = pd.merge_asof(pd.DataFrame({'date': idx}), f, left_on='date', right_on='available_date',
                      direction='backward', tolerance=pd.Timedelta(days=max_age)).set_index('date')
    z['age_days'] = (z.index.to_series() - z.reference_date).dt.days
    return z

def market_carry(s):
    v = s.reindex(idx, method='ffill')
    obs = pd.Series(s.index, index=s.index).reindex(idx, method='ffill')
    return v.where((idx.to_series()-obs).dt.days <= 3)

def zprior(s, w=252):
    return (s-s.shift(1).rolling(w).mean()) / s.shift(1).rolling(w).std()

def prior_rank(s, w=156):
    return s.rolling(w+1).apply(lambda a: np.mean(a[:-1] <= a[-1]), raw=True)

F = pd.DataFrame(index=idx)
meta=[]
def add(key, family, label, formula, why, series, timing='gold close completed', priority='candidate'):
    F[key]=series
    meta.append(dict(id=f'G{len(meta)+1:02d}',name=key,family=family,label_th=label,
                     formula=formula,reason_th=why,timing=timing,initial_priority=priority))

# Price path: fixed windows, no search for the best window.
mom={w:lp.diff(w) for w in [5,20,60]}
rv={w:r.rolling(w).std() for w in [5,20,60]}
tr=pd.concat([gold.high-gold.low,(gold.high-close.shift()).abs(),(gold.low-close.shift()).abs()],axis=1).max(axis=1)
atr=tr.rolling(14).mean()
dd=close/close.rolling(60).max()-1
since=close.rolling(60).apply(lambda a: len(a)-1-np.where(a==np.max(a))[0][-1],raw=True)
add('return_1','trend','แรงเปลี่ยนราคาล่าสุด','ln(Pt/Pt-1)','ตรวจว่าการขยับล่าสุดต่อเนื่องหรือย้อนกลับ',r)
for w in [5,20,60]:
    add(f'momentum_{w}','trend',f'แรงขึ้นลงย้อนหลัง {w} รอบ',f'ln(Pt/Pt-{w})','แยกการเคลื่อนไหวสั้น กลาง และยาว',mom[w])
add('trend_acceleration','trend','แนวโน้มสั้นเร่งหรืออ่อนเมื่อเทียบระยะยาว','mom20/20 - mom60/60','จับการเปลี่ยนความเร็วของแนวโน้ม',mom[20]/20-mom[60]/60)
add('distance_ema20_atr','trend','ราคาไกลจากค่าเฉลี่ยแค่ไหนเมื่อเทียบกับช่วงแกว่ง','(P-EMA20)/ATR14','เทียบความตึงของราคาโดยปรับตามช่วงแกว่ง',(close-close.ewm(span=20,adjust=False,min_periods=20).mean())/atr)
add('directional_balance20','trend','วันขึ้นชนะวันลงมากแค่ไหน','mean(sign(r),20)','แยกแนวโน้มที่ขึ้นบ่อยจากขึ้นแรงเพียงบางวัน',np.sign(r).rolling(20).mean())
add('path_efficiency20','trend','ราคาไปทางเดียวหรือแกว่งกลับไปมา','abs(sum(r,20))/sum(abs(r),20)','แนวโน้มสุทธิเท่ากันอาจมีเส้นทางเสี่ยงต่างกัน',mom[20].abs()/r.abs().rolling(20).sum())
for w in [5,20]: add(f'realized_vol_{w}','risk',f'ความแกว่งย้อนหลัง {w} รอบ',f'std(r,{w})','ความเสี่ยงเปลี่ยนไปตามช่วงเวลา',rv[w])
add('vol_ratio5_60','risk','ความแกว่งสั้นเพิ่มเทียบกับช่วงปกติ','rv5/rv60','จับการเปลี่ยนจากสงบไปสู่แกว่งแรง',rv[5]/rv[60])
add('downside_variance_share20','risk','ความแกว่งเกิดจากขาลงมากแค่ไหน','sum(min(r,0)^2,20)/sum(r^2,20)','แยกแรงกดดันขาลงจากการแกว่งสองทิศ',(r.clip(upper=0)**2).rolling(20).sum()/(r**2).rolling(20).sum())
add('atr14_fraction','risk','ช่วงแกว่งภายในวันเทียบราคา','ATR14/P','จับความเสี่ยงที่ราคาปิดอย่างเดียวไม่แสดง',atr/close)
add('drawdown60','risk','ราคาลดจากจุดสูงใน 60 รอบเท่าไร','P/rolling_max(P,60)-1','วัดความเสียหายที่เกิดขึ้นแล้ว',dd)
add('sessions_since_peak60','risk','ห่างจากจุดสูงล่าสุดกี่รอบ','rounds since latest max in trailing60','แยกตกเร็วจากการซึมลงนาน',since)
add('downside_shock_z','risk','แรงลงล่าสุดผิดจากความแกว่งเดิมแค่ไหน','min(r,0)/std(r prior20)','ใช้สเกลก่อนเกิดแรงลง ไม่ให้เหตุการณ์หารด้วยความแกว่งที่ตัวเองสร้าง',r.clip(upper=0)/rv[20].shift())

# Cross markets: one gold row delay primary; two rows for sensitivity.
sr=np.log(silver).diff(); sm5=np.log(silver).diff(5); sm20=np.log(silver).diff(20)
same_s=sr.reindex(idx); same_d=np.log(assets['DX-Y.NYB'].close).diff().reindex(idx)
beta=r.shift().rolling(60).cov(same_s.shift())/same_s.shift().rolling(60).var()
cross={
 'silver_momentum5':market_carry(sm5),
 'silver_minus_gold_momentum20':market_carry(sm20)-mom[20],
 'gold_silver_ratio_z252':zprior(lp-np.log(silver).reindex(idx)),
 'gold_silver_correlation60':r.rolling(60,min_periods=45).corr(same_s),
 'gold_silver_residual5':(r-beta*same_s).rolling(5).sum(),
 'dxy_momentum5':market_carry(np.log(assets['DX-Y.NYB'].close).diff(5)),
 'sp500_momentum5':market_carry(np.log(assets['^GSPC'].close).diff(5)),
 'vix_z252':market_carry(zprior(assets['^VIX'].close))}
crosslabels=[('เงินขึ้นลงสั้น','ln(S/S-5)','ตรวจว่าเงินมีข้อมูลนำหรือเป็นเพียงการขึ้นลงพร้อมทอง'),
 ('เงินแข็งหรืออ่อนกว่าทอง','silver mom20 - gold mom20','ดูการแยกทางในกลุ่มโลหะมีค่า'),
 ('อัตราส่วนทองต่อเงินสูงผิดปกติหรือไม่','zscore(log(gold/silver), prior252)','แยกการแพงสัมพัทธ์ออกจากราคาทองดิบ'),
 ('ทองกับเงินยังเคลื่อนร่วมกันหรือไม่','corr(gold r,silver r,60)','ความสัมพันธ์อาจเปลี่ยนตามสภาพตลาด'),
 ('ทองขึ้นลงเกินกว่าส่วนที่สัมพันธ์กับเงิน','sum(gold r - trailing_beta*silver r,5)','แยกความเคลื่อนไหวเฉพาะทอง'),
 ('ดอลลาร์แข็งหรืออ่อนระยะสั้น','ln(DXY/DXY-5)','วัดแรงกดดันด้านค่าเงิน'),
 ('หุ้นขึ้นลงระยะสั้น','ln(SPX/SPX-5)','ดูการเคลื่อนย้ายระหว่างตลาดในช่วงเสี่ยง'),
 ('ความกลัวตลาดสูงจากประวัติแค่ไหน','zscore(VIX,prior252)','แยกการแกว่งปกติจากภาวะตื่นกลัว')]
for (key,s),(label,formula,why) in zip(cross.items(),crosslabels):
    add(key,'cross_market',label,formula,why,s.shift(1),'external series carried <=3 calendar days, then lag1 gold row')

ry=macro[macro.series_id=='DFII10'].set_index('obs_date').value.sort_index().dropna()
dff=macro[macro.series_id=='DFF'].set_index('obs_date').value.sort_index()
ryframe=pd.DataFrame({'real_yield':ry,'ry1':ry.diff(),'ry5':ry.diff(5),'ry20':ry.diff(20)})
ryknown=asof_frame(ryframe,pd.Timedelta(days=3),10)
rate_changes=dff.diff(); major=rate_changes.where(rate_changes.abs()>=0.10)
rate_ref=pd.Series(pd.NaT,index=dff.index,dtype='datetime64[ns]'); rate_ref.loc[major.notna()]=dff.index[major.notna()];rate_ref=rate_ref.ffill()
df=pd.DataFrame({'dff':dff,'dff20':dff.diff(20),'major_bps':major.ffill()*100,'event_reference_date':rate_ref})
dfknown=asof_frame(df,pd.Timedelta(days=3),10)
rate_cols=['real_yield_level','real_yield_change1','real_yield_change5','real_yield_change20','dff_level','dff_change20calendar','last_large_dff_step_bps','sessions_since_dff_step']
rate_series=[ryknown.real_yield,ryknown.ry1,ryknown.ry5,ryknown.ry20,dfknown.dff,dfknown.dff20,dfknown.major_bps,
             pd.Series(np.arange(N),index=idx)-pd.Series(idx.searchsorted(pd.DatetimeIndex(dfknown.event_reference_date),side='left'),index=idx)]
rate_series[-1]=rate_series[-1].where(dfknown.event_reference_date.notna())
rate_labels=['ระดับผลตอบแทนพันธบัตรจริง','พันธบัตรจริงเปลี่ยนล่าสุด','พันธบัตรจริงเปลี่ยน 5 ค่าที่สังเกตได้','พันธบัตรจริงเปลี่ยน 20 ค่าที่สังเกตได้','ระดับอัตรากู้ข้ามคืน','อัตรากู้ข้ามคืนเปลี่ยนใน 20 วันปฏิทิน','การขยับ DFF ขนาดใหญ่ล่าสุด','ผ่านจาก DFF ขยับใหญ่กี่รอบ']
for key,s,label in zip(rate_cols,rate_series,rate_labels):
    add(key,'rates',label,'see protocol: yield percentage-point changes; DFF >=10bp step','แยกระดับ ทิศทาง ความแรง และเวลาที่ผ่านไป โดยไม่เรียก DFF ว่า surprise',s,'reference_date +3 calendar days assumed; sensitivity +5')

cpi=macro[macro.series_id=='CPIAUCSL'].set_index('obs_date').value.sort_index().asfreq('MS')
cpif=pd.DataFrame({'cpi_yoy':100*(cpi/cpi.shift(12)-1),'cpi_mom':100*(cpi/cpi.shift()-1)})
cpif['cpi_accel3']=cpif.cpi_yoy-cpif.cpi_yoy.shift(3)
cpik=asof_frame(cpif,(pd.offsets.MonthBegin(1),pd.Timedelta(days=19)),90)
for key,label,s in [('cpi_yoy','เงินเฟ้อย้อนหลัง 12 เดือน',cpik.cpi_yoy),('cpi_mom','เงินเฟ้อเดือนล่าสุด',cpik.cpi_mom),('cpi_acceleration3m','เงินเฟ้อเร่งหรือชะลอใน 3 เดือน',cpik.cpi_accel3),('expost_real_policy','อัตรากู้ข้ามคืนหักเงินเฟ้อที่ทราบล่าสุด',dfknown.dff-cpik.cpi_yoy)]:
    add(key,'inflation',label,'CPI ratios on complete calendar months; ex_post=DFF-latest_yoy','แยกระดับเงินเฟ้อกับการเร่งตัว; DFF-CPI เป็นการหักเงินเฟ้อย้อนหลัง ไม่ใช่ real yield 10 ปี',s,'CPI assumed available next month day20; sensitivity following month day20')

cs=cot.net_speculative_position/cot.open_interest
cf=pd.DataFrame({'spec_share':cs,'spec_delta1':cs.diff(),'spec_delta4':cs.diff(4),'spec_percentile156':prior_rank(cs),
 'long_delta4':cot.noncomm_long.diff(4)/cot.open_interest.shift(4),
 'short_delta4':cot.noncomm_short.diff(4)/cot.open_interest.shift(4),
 'oi_growth4':np.log(cot.open_interest).diff(4),
 'spec_gross_share':(cot.noncomm_long+cot.noncomm_short)/cot.open_interest,
 'commercial_share':(cot.comm_long-cot.comm_short)/cot.open_interest,
 'small_share':(cot.nonreportable_long-cot.nonreportable_short)/cot.open_interest})
ck=asof_frame(cf,pd.Timedelta(days=7),21)
cot_items=[('cot_spec_net_share','ผู้เก็งกำไรถือซื้อสุทธิกี่ส่วนของตลาด','spec_share'),
 ('cot_net_change1w','สถานะสุทธิเปลี่ยนใน 1 รายงาน','spec_delta1'),('cot_net_change4w','สะสมสถานะสุทธิใน 4 รายงาน','spec_delta4'),
 ('cot_crowding_percentile3y','ซื้อสุทธิหนาแน่นเทียบกับ 3 ปีที่ผ่านมา','spec_percentile156'),
 ('cot_long_add4w','เพิ่มสัญญาซื้อใน 4 รายงาน','long_delta4'),('cot_short_add4w','เพิ่มหรือปิดสัญญาขายใน 4 รายงาน','short_delta4'),
 ('cot_oi_growth4w','จำนวนสัญญาค้างรวมเพิ่มหรือลด','oi_growth4'),('cot_spec_gross_share','การวางสถานะสองด้านของผู้เก็งกำไร','spec_gross_share'),
 ('cot_commercial_net_share','สถานะสุทธิของผู้ใช้ตลาดเชิงพาณิชย์','commercial_share'),('cot_small_net_share','สถานะสุทธิกลุ่มที่ต่ำกว่าเกณฑ์รายงาน','small_share')]
for key,label,col in cot_items:
    add(key,'cot',label,col+' (native weekly; ratios relative OI)','แยกองค์ประกอบสถานะ ไม่ตีความ non-commercial ว่าเป็น managed money โดยตรง',ck[col],'report_date +7 calendar days assumed; sensitivity +10',priority='check redundancy' if col in ['commercial_share','small_share'] else 'candidate')
add('cot_price_position_divergence','cot','ทองขึ้นแต่สถานะผู้เก็งกำไรไม่ตามหรือไม่','zprior(gold mom20,252)-zprior(cot net delta4,52 reports)','ตรวจความไม่สอดคล้องระหว่างราคาและการเปลี่ยนสถานะ',zprior(mom[20])-asof_frame(pd.DataFrame({'z':zprior(cf.spec_delta4,52)}),pd.Timedelta(days=7),21).z,'uses latest assumed-published weekly report')
add('cot_deleveraging_downside','cot','สัญญารวมลดพร้อมทองลงมากแค่ไหน','max(-OI log change4,0)*max(-gold mom20,0)','ตั้งสมมติฐานเรื่องการลดสถานะในช่วงราคาอ่อน',(-ck.oi_growth4).clip(lower=0)*(-mom[20]).clip(lower=0),'uses latest assumed-published weekly report')

vix_mom5=market_carry(np.log(assets['^VIX'].close).diff(5)).shift()
add('yield_dollar_joint_pressure','interaction','พันธบัตรจริงเพิ่มพร้อมดอลลาร์แข็ง','max(ry5,0)*max(dxy mom5,0)','ตรวจแรงกดดันที่เกิดพร้อมกัน แทนดูปัจจัยเดียว',F.real_yield_change5.clip(lower=0)*F.dxy_momentum5.clip(lower=0),'combines assumed available inputs')
add('equity_fear_joint_flag','interaction','หุ้นลงพร้อมตลาดกลัวมากขึ้น','1[SPX mom5<0 and VIX mom5>0]','ทองอาจมีบทบาทต่างกันเมื่อหุ้นลงจริงและความกลัวเพิ่ม',((F.sp500_momentum5<0)&(vix_mom5>0)).astype(float).where(F.sp500_momentum5.notna()&vix_mom5.notna()),'combines assumed available inputs')
add('crowding_x_real_yield_rise','interaction','สถานะซื้อหนาแน่นเจอพันธบัตรจริงเพิ่ม','cot percentile156*max(ry5,0)','ทดสอบความเปราะบางเมื่อถือซื้ออยู่มากแล้ว',F.cot_crowding_percentile3y*F.real_yield_change5.clip(lower=0),'combines assumed available inputs')
add('crowding_x_drawdown','interaction','สถานะซื้อหนาแน่นแต่ราคาลดจากจุดสูง','cot percentile156*abs(drawdown60)','หาจุดเสี่ยงที่สถานะกับราคาเริ่มสวนกัน',F.cot_crowding_percentile3y*F.drawdown60.abs(),'combines assumed available inputs')
add('inflation_accel_x_policy_change','interaction','เงินเฟ้อเร่งกับดอกเบี้ยที่เปลี่ยน','cpi acceleration3m*DFF change20calendar','ผลจากเงินเฟ้ออาจต่างกันตามทิศทางนโยบาย',F.cpi_acceleration3m*F.dff_change20calendar,'combines assumed available inputs')
add('risk_adjusted_momentum20','interaction','แนวโน้มมีแรงมากเมื่อเทียบความแกว่งหรือไม่','mom20/(rv20*sqrt20)','แยกกำไรเท่ากันที่เกิดในตลาดสงบกับตลาดแกว่ง',mom[20]/(rv[20]*np.sqrt(20)))
assert len(meta)==54, len(meta)
F=F.replace([np.inf,-np.inf],np.nan)

# Sensitivity input matrix: later availability dates, not a PIT certification.
Falt=F.copy()
for key in cross: Falt[key]=F[key].shift()
ryalt=asof_frame(ryframe,pd.Timedelta(days=5),12)
for key,col in zip(rate_cols[:4],['real_yield','ry1','ry5','ry20']): Falt[key]=ryalt[col]
dfalt=asof_frame(df,pd.Timedelta(days=5),12)
for key,col in zip(rate_cols[4:7],['dff','dff20','major_bps']):Falt[key]=dfalt[col]
Falt['sessions_since_dff_step']=(pd.Series(np.arange(N),index=idx)-pd.Series(idx.searchsorted(pd.DatetimeIndex(dfalt.event_reference_date),side='left'),index=idx)).where(dfalt.event_reference_date.notna())
calt=asof_frame(cf,pd.Timedelta(days=10),21)
for key,_,col in cot_items:Falt[key]=calt[col]
cpialt=asof_frame(cpif,(pd.offsets.MonthBegin(2),pd.Timedelta(days=19)),120)
for key,col in [('cpi_yoy','cpi_yoy'),('cpi_mom','cpi_mom'),('cpi_acceleration3m','cpi_accel3')]:Falt[key]=cpialt[col]
Falt['expost_real_policy']=dfalt.dff-cpialt.cpi_yoy
Falt['cot_price_position_divergence']=zprior(mom[20])-asof_frame(pd.DataFrame({'z':zprior(cf.spec_delta4,52)}),pd.Timedelta(days=10),21).z
Falt['cot_deleveraging_downside']=(-calt.oi_growth4).clip(lower=0)*(-mom[20]).clip(lower=0)
Falt['yield_dollar_joint_pressure']=Falt.real_yield_change5.clip(lower=0)*Falt.dxy_momentum5.clip(lower=0)
altvix=market_carry(np.log(assets['^VIX'].close).diff(5)).shift(2)
Falt['equity_fear_joint_flag']=((Falt.sp500_momentum5<0)&(altvix>0)).astype(float).where(Falt.sp500_momentum5.notna()&altvix.notna())
Falt['crowding_x_real_yield_rise']=Falt.cot_crowding_percentile3y*Falt.real_yield_change5.clip(lower=0)
Falt['crowding_x_drawdown']=Falt.cot_crowding_percentile3y*Falt.drawdown60.abs()
Falt['inflation_accel_x_policy_change']=Falt.cpi_acceleration3m*Falt.dff_change20calendar

def corr(a,b):
    z=pd.concat([a.rename('x'),b.rename('y')],axis=1).dropna()
    if len(z)<30 or z.x.nunique()<2 or z.y.nunique()<2:return dict(n=len(z),pearson=None,spearman=None)
    return dict(n=len(z),pearson=float(z.x.corr(z.y)),spearman=float(spearmanr(z.x,z.y).statistic))

def era(date):
    if date.year<=2019:return '2016-2019'
    if date.year<=2022:return '2020-2022'
    return '2023-2026'
eras=pd.Series([era(x) for x in idx],index=idx)
outcomes={}
for h in [1,5,20]:
    outcomes[f'return_{h}']=lp.shift(-h)-lp
    outcomes[f'future_rms_{h}']=pd.concat([r.shift(-k)**2 for k in range(1,h+1)],axis=1).mean(axis=1,skipna=False).pow(.5)
screens=[]
for key in F:
    for oname,y in outcomes.items():
        h=int(oname.rsplit('_',1)[1]); stat=corr(F[key],y)
        zz=pd.concat([F[key].rename('x'),y.rename('y')],axis=1).dropna()
        row=dict(feature=key,outcome=oname,**stat)
        if len(zz)>100 and zz.x.nunique()>2:
            zx=(zz.x-zz.x.mean())/zz.x.std();zy=(zz.y-zz.y.mean())/zz.y.std()
            fit=sm.OLS(zy,sm.add_constant(zx)).fit(cov_type='HAC',cov_kwds={'maxlags':max(20,h)})
            row.update(standardized_beta=float(fit.params.iloc[1]),hac_t=float(fit.tvalues.iloc[1]))
        else:row.update(standardized_beta=None,hac_t=None)
        for e in ['2016-2019','2020-2022','2023-2026']:
            era_stat=corr(F[key].where(eras==e),y)
            row['r_'+e]=era_stat['pearson'];row['n_'+e]=era_stat['n']
        row['r_before2026']=corr(F[key].where(idx.year<2026),y)['pearson']
        row['r_later_availability']=corr(Falt[key],y)['pearson']
        # Phase0 fixed non-overlap screen, not selected over offsets.
        row['r_stride']=corr(F[key].iloc[::h],y.iloc[::h])['pearson']
        screens.append(row)
screen=pd.DataFrame(screens);screen.to_csv(OUT/'feature_outcome_screen.csv',index=False)
F.to_csv(OUT/'exploratory_feature_matrix.csv',index_label='gold_session')
pd.DataFrame(meta).to_csv(OUT/'feature_catalog.csv',index=False)

# Same-label, delayed and yearly results for individual channels.
joined=pd.DataFrame({'gold':r,'silver':same_s,'dxy':same_d,'sp500':np.log(assets['^GSPC'].close).diff().reindex(idx),
                     'vix':np.log(assets['^VIX'].close).diff().reindex(idx),'real_yield_change':ry.diff().reindex(idx)})
channel=[]
for name in joined.columns[1:]:
    for lag in [0,1,2,5]:
        for e in ['all','2016-2019','2020-2022','2023-2026']:
            mask=pd.Series(True,index=idx) if e=='all' else eras==e
            channel.append(dict(factor=name,lag_gold_rows=lag,period=e,**corr(joined[name].shift(lag).where(mask),r)))
pd.DataFrame(channel).to_csv(OUT/'channels_by_lag_and_era.csv',index=False)

# Event proxy: large changes in observed DFF, explicitly NOT verified FOMC events.
eventrows=[]; paths=[]
for date,change in major.dropna().items():
    pos=idx.searchsorted(date)
    if pos>=N or pos==0:continue
    row={'reference_date':str(date.date()),'gold_label':str(idx[pos].date()),'dff_step_bps':float(change*100),
         'group':'rise' if change>0 else 'cut','pre20_gold_pct':float((lp.iloc[pos-1]-lp.iloc[max(0,pos-21)])*100),
         'overlap_20round':False}
    for h in [1,5,20]:
        row[f'gold_after{h}_pct']=float((lp.iloc[pos+h]-lp.iloc[pos])*100) if pos+h<N else np.nan
    for k in range(-20,21):
        if 0<=pos+k<N:
            paths.append({'event':str(date.date()),'group':row['group'],'k':k,'gold_pct':float((lp.iloc[pos+k]-lp.iloc[pos])*100)})
    eventrows.append(row)
events=pd.DataFrame(eventrows)
epos=idx.searchsorted(pd.to_datetime(events.reference_date))
for i in range(len(events)):
    events.loc[i,'overlap_20round']=bool(np.any((np.abs(epos-epos[i])<20)&(np.arange(len(epos))!=i)))
events.to_csv(OUT/'large_dff_change_events_NOT_FOMC.csv',index=False)
pd.DataFrame(paths).to_csv(OUT/'large_dff_change_event_paths.csv',index=False)

# Fixed conditional states: retrospective averages, no causal or threshold-optimized claims.
states={
 'real_yield5_up_dollar5_up':(F.real_yield_change5>0)&(F.dxy_momentum5>0),
 'real_yield5_up_dollar5_down':(F.real_yield_change5>0)&(F.dxy_momentum5<0),
 'real_yield5_down_dollar5_up':(F.real_yield_change5<0)&(F.dxy_momentum5>0),
 'real_yield5_down_dollar5_down':(F.real_yield_change5<0)&(F.dxy_momentum5<0),
 'cot_crowded_ge90pct':F.cot_crowding_percentile3y>=.9,
 'cot_light_le10pct':F.cot_crowding_percentile3y<=.1,
 'cot_crowded_and_yield_rising':(F.cot_crowding_percentile3y>=.9)&(F.real_yield_change5>0),
 'cot_crowded_and_drawdown5pct':(F.cot_crowding_percentile3y>=.9)&(F.drawdown60<=-.05),
 'equity_down_fear_up':F.equity_fear_joint_flag==1,
 'high_vol_rv5_gt1_5rv60':F.vol_ratio5_60>1.5,
 'low_vol_rv5_lt0_75rv60':F.vol_ratio5_60<.75,
 'drawdown_below5pct':F.drawdown60<=-.05,
 'cot_new_longs_OI_expanding':(F.cot_long_add4w>0)&(F.cot_oi_growth4w>0),
 'cot_short_covering_OI_contracting':(F.cot_short_add4w<0)&(F.cot_oi_growth4w<0)}
conditional=[]
for name,mask in states.items():
    for h in [1,5,20]:
        for e in ['all','2016-2019','2020-2022','2023-2026']:
            mm=mask if e=='all' else mask&(eras==e);y=outcomes[f'return_{h}'].where(mm).dropna()
            rms=outcomes[f'future_rms_{h}'].where(mm).dropna()
            episodes=int((mm&~mm.shift(fill_value=False)).sum())
            conditional.append(dict(state=name,horizon=h,period=e,n=len(y),episodes=episodes,
               mean_gold_pct=float(y.mean()*100),median_gold_pct=float(y.median()*100),
               up_fraction=float((y>0).mean()),future_daily_rms_pct=float(rms.mean()*100)))
pd.DataFrame(conditional).to_csv(OUT/'conditional_states.csv',index=False)

# Worst drawdown episodes and what was observable at the start; not future features.
pain=[];in_episode=False;start=None
for date,value in F.drawdown60.items():
    hit=bool(pd.notna(value) and value<=-.05)
    if hit and not in_episode:start=date;in_episode=True
    if in_episode and (not hit or date==idx[-1]):
        end=date; segment=close.loc[start:end]; trough=segment.idxmin()
        pain.append({'start':str(start.date()),'end':str(end.date()),'trough_label':str(trough.date()),
                     'rounds_in_episode':len(segment),'closed':bool(not hit),
                     'drop_from_entry_to_trough_pct':float((segment.min()/close.loc[start]-1)*100),
                     'drawdown60_at_entry_pct':float(F.loc[start,'drawdown60']*100),
                     'rv20_at_entry_pct':float(F.loc[start,'realized_vol_20']*100),
                     'dxy_momentum5_at_entry_pct':float(F.loc[start,'dxy_momentum5']*100),
                     'real_yield_change5_at_entry_pp':float(F.loc[start,'real_yield_change5']),
                     'cot_percentile_at_entry':float(F.loc[start,'cot_crowding_percentile3y'])})
        in_episode=False
pd.DataFrame(pain).to_csv(OUT/'drawdown_episodes_descriptive.csv',index=False)

# Weekly and monthly native-frequency evidence (no replicated daily sample count).
cot_gold=lp.reindex(cot.index,method='ffill')
cot_native=[]
for col in cf:
    for lag in [0,1]:
        cot_native.append(dict(factor=col,lag_reports=lag,**corr(cf[col].shift(lag),cot_gold.diff())))
pd.DataFrame(cot_native).to_csv(OUT/'cot_native_weekly.csv',index=False)
rank_sensitivity=[]
for w in [52,104,156]:
    ranks=prior_rank(cs,w)
    for delay in [7,10]:
        available_rank=asof_frame(pd.DataFrame({'rank':ranks}),pd.Timedelta(days=delay),21)['rank']
        for h in [1,5,20]:
            rank_sensitivity.append(dict(reports_window=w,assumed_delay_days=delay,horizon=h,
                                         **corr(available_rank,outcomes[f'return_{h}'])))
pd.DataFrame(rank_sensitivity).to_csv(OUT/'cot_rank_window_sensitivity.csv',index=False)
month_lp=lp.resample('MS').last(); monthly=[]
for name,s in cpif.items():
    for lag in [0,1]:monthly.append(dict(factor=name,lag_months=lag,**corr(s.shift(lag),month_lp.diff())))
pd.DataFrame(monthly).to_csv(OUT/'cpi_native_monthly.csv',index=False)

# Data accounting identifies mechanical redundancy in COT shares.
acct=cf.spec_share+cf.commercial_share+cf.small_share
accounting={'spec_net_stored_vs_recomputed_max_contracts':float((cot.net_speculative_position-(cot.noncomm_long-cot.noncomm_short)).abs().max()),
            'three_group_net_sum_max_abs':float(acct.abs().max()),
            'spec_vs_commercial_share_correlation':float(cf.spec_share.corr(cf.commercial_share)),
            'note':'Legacy category shares are constrained by clearing/accounting; not independent investor votes.'}

# Annual history and worst trailing drawdowns without choosing causal narratives.
annual=[]
for year,g in gold.groupby(gold.index.year):
    rr=r.reindex(g.index).dropna();localdd=g.close/g.close.cummax()-1
    annual.append(dict(year=int(year),n=len(g),first=str(g.index.min().date()),last=str(g.index.max().date()),
                       within_year_first_to_last_pct=float((g.close.iloc[-1]/g.close.iloc[0]-1)*100),
                       daily_vol_pct=float(rr.std()*100),worst_within_year_drawdown_pct=float(localdd.min()*100),
                       gold_silver_r=corr(rr,same_s.reindex(g.index))['pearson'],
                       gold_real_yield_r=corr(rr,ry.diff().reindex(g.index))['pearson']))
pd.DataFrame(annual).to_csv(OUT/'annual_history.csv',index=False)
correlations=F.corr(min_periods=250)
dups=[]
for i,a in enumerate(F.columns):
    for b in F.columns[i+1:]:
        v=correlations.loc[a,b]
        if np.isfinite(v) and abs(v)>=.85:dups.append({'feature_a':a,'feature_b':b,'r':float(v)})
pd.DataFrame(dups,columns=['feature_a','feature_b','r']).to_csv(OUT/'redundancy_abs_r_ge085.csv',index=False)

# Moving block bootstrap for fixed, substantively motivated contrast; no best-block selection.
rng=np.random.default_rng(20261116)
bootstrap=[]
contrasts=[('high_vs_low_vol','high_vol_rv5_gt1_5rv60','low_vol_rv5_lt0_75rv60','future_rms_5'),
           ('joint_pressure_vs_joint_easing','real_yield5_up_dollar5_up','real_yield5_down_dollar5_down','return_5')]
for label,a,b,oname in contrasts:
    data=pd.concat([outcomes[oname].rename('y'),states[a].rename('a'),states[b].rename('b')],axis=1).dropna()
    y=data.y.to_numpy();aa=data.a.to_numpy(bool);bb=data.b.to_numpy(bool);n=len(data)
    point=np.mean(y[aa])-np.mean(y[bb])
    for block in [10,20,60]:
        vals=[]
        for _ in range(600):
            starts=rng.integers(0,n,size=int(np.ceil(n/block)));ii=((starts[:,None]+np.arange(block))%n).ravel()[:n]
            if aa[ii].sum()>=10 and bb[ii].sum()>=10: vals.append(y[ii][aa[ii]].mean()-y[ii][bb[ii]].mean())
        lo,hi=np.quantile(vals,[.025,.975])
        bootstrap.append(dict(contrast=label,outcome=oname,block=block,difference_pct=float(point*100),low_pct=float(lo*100),high_pct=float(hi*100),resamples=len(vals)))
pd.DataFrame(bootstrap).to_csv(OUT/'block_bootstrap_fixed_contrasts.csv',index=False)

plt.rcParams.update({'font.size':10,'figure.dpi':140})
fig,axs=plt.subplots(3,1,figsize=(12,9),sharex=True)
axs[0].plot(idx,close,color='#ae821e');axs[0].set_ylabel('Gold close');axs[0].set_title('Current cleaned snapshot: gold history and changing risk')
axs[1].plot(idx,rv[20]*100,color='#247983');axs[1].set_ylabel('20-session vol (%)')
axs[2].plot(idx,dd*100,color='#ab4d4d');axs[2].set_ylabel('60-session drawdown (%)')
for ax in axs:ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(OUT/'01_gold_history.png');plt.close(fig)
for outcome,num,title in [('return_1','02','Association with NEXT gold session return'),('future_rms_5','03','Association with NEXT 5-session daily RMS risk')]:
    d=screen[screen.outcome==outcome].dropna(subset=['spearman']).copy();d['abs_r']=d.spearman.abs();d=d.nlargest(14,'abs_r').sort_values('spearman')
    fig,ax=plt.subplots(figsize=(12,7));ax.barh(d.feature,d.spearman,color='#247983');ax.axvline(0,color='black',lw=.7);ax.set_xlim(-1,1);ax.set_xlabel('Spearman correlation (full-history exploration; not feature importance)');ax.set_title(title);fig.tight_layout();fig.savefig(OUT/f'{num}_screen.png');plt.close(fig)
fig,ax=plt.subplots(figsize=(10,5))
pathdf=pd.DataFrame(paths)
for group,color in [('rise','#b65e4f'),('cut','#267e85')]:
    groupdata=pathdf[pathdf.group==group];means=groupdata.groupby('k').gold_pct.mean()
    ax.plot(means.index,means,label=f'{group}: {events.group.eq(group).sum()} DFF steps',color=color)
ax.axvline(0,color='black',ls='--');ax.axhline(0,color='grey',lw=.6);ax.legend();ax.set_xlabel('Gold rows relative to first label on/after DFF observation date');ax.set_ylabel('Mean gold log return from event anchor (%)');ax.set_title('Observed DFF-step proxy (NOT FOMC announcement or causal impact)');fig.tight_layout();fig.savefig(OUT/'04_dff_step_proxy_paths.png');plt.close(fig)

def clean_json(o):
    if isinstance(o,dict):return {str(k):clean_json(v) for k,v in o.items()}
    if isinstance(o,list):return [clean_json(v) for v in o]
    if isinstance(o,(np.integer,)):return int(o)
    if isinstance(o,(np.floating,float)):return float(o) if np.isfinite(o) else None
    return o
summary={'gold_sessions':N,'date_start':str(idx.min().date()),'date_end':str(idx.max().date()),'feature_concepts':len(meta),
 'native_cpi_months':len(cpi),'valid_cpi_months':int(cpi.notna().sum()),'cot_reports':len(cot),
 'rate_steps':events.groupby('group')[['gold_after1_pct','gold_after5_pct','gold_after20_pct']].agg(['count','mean','median']).to_dict(),
 'rate_steps_overlapping':int(events.overlap_20round.sum()),'cot_accounting':accounting,
 'data_quality':{'macro_missing':macro[macro.value.isna()].groupby('series_id').size().to_dict(),
                 'source_ohlc_invalid':int((~gold.ohlc_valid).sum()),
                 'volume_semantics':'Observed provider volume, not independently verified global spot market volume'},
 'limitations':['Exploratory full history; no untouched test period, no model training, no feature importance.',
                'Source dates are not verified publication timestamps. Delay assumptions only permit sensitivity analysis.',
                'No FOMC calendar, no forecast consensus, no intraday windows: DFF steps do not identify policy surprises.',
                'Return windows overlap, state rows cluster. HAC t values descriptive; no multiple-testing adjusted discoveries.',
                'CPI latest-vintage seasonally adjusted values may differ from historically published values.',
                'Daily conditional results do not establish a causal chain.']}
(OUT/'summary.json').write_text(json.dumps(clean_json(summary),ensure_ascii=False,indent=2),encoding='utf-8')
manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'classification':'EXPLORATORY_DESCRIPTIVE_FEATURE_RESEARCH',
          'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'python':sys.version,'pandas':pd.__version__,'numpy':np.__version__,'statsmodels':sm.__version__,
          'input_files':[{ 'path':str(p.relative_to(ROOT)), 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in INPUTS],
          'analysis_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'parameters':{'price_windows':[5,20,60],'outcome_horizons':[1,5,20],'era_split_years':[2019,2022],
             'DFF_major_step_bps':10,'daily_macro_delay_days':[3,5],'cot_delay_days':[7,10],
             'cpi_assumed_publication':'next month20 / following month20','cross_market_lag_gold_rows':[1,2],
             'bootstrap_blocks':[10,20,60],'bootstrap_resamples':600,'seed':20261116},
          'models_trained':False,'independent_audit':'not performed'}
(OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(clean_json(summary),ensure_ascii=False,indent=2))
