"""Arithmetic/artifact checks of the executed EDA, not predictive validation."""
from pathlib import Path
from html.parser import HTMLParser
from zipfile import ZipFile, ZIP_DEFLATED
import base64, hashlib, json
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2]
checks=[]
def check(name,condition):
    assert bool(condition), name
    checks.append(name)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((OUT/'manifest.json').read_text())
for item in manifest['inputs']:
    check('input unchanged: '+item['path'],digest(ROOT/item['path'])==item['sha256'])
for item in manifest['outputs']:
    check('output hash: '+item['path'],digest(OUT/item['path'])==item['sha256'])
S=json.loads((OUT/'summary.json').read_text())
market=pd.read_csv(ROOT/'src/quant/data/cleaned/cleaned_market_prices.csv',parse_dates=['trade_date'])
g=market[market.symbol=='XAUUSD'].sort_values('trade_date').set_index('trade_date')
r=100*np.log(g.close).diff(); A=pd.read_csv(OUT/'gold_annual_distribution.csv')
check('2581 prices and 2580 returns',len(g)==2581 and r.notna().sum()==2580)
for yr in [2017,2020,2025,2026]:
    rr=r[r.index.year==yr].dropna();a=A[A.year==yr].iloc[0]
    check(f'annual std/quantiles/count independently recomputed {yr}',np.allclose([a.daily_std_pct,a.p05_daily_log_pct,a.p95_daily_log_pct],[rr.std(),rr.quantile(.05),rr.quantile(.95)]) and a.n_returns==len(rr))
    check(f'large-move count recomputed {yr}',a.big_move_abs_gt2pct_count==int((rr.abs()>2).sum()))
for name in ['DXY','RealYield','Silver']:
    z=pd.read_csv(OUT/f'daily_pairs_{name}.csv');d=pd.read_csv(OUT/'daily_relationships_by_year.csv');q=d[(d.factor==name)&(d.period=='ALL')].iloc[0]
    x=z.x.to_numpy();y=z.gold_log_pct.to_numpy();slope=np.linalg.lstsq(np.column_stack([np.ones(len(x)),x]),y,rcond=None)[0][1]
    check(name+' Pearson and slope via numpy',np.allclose([q.pearson,q.slope],[np.corrcoef(x,y)[0,1],slope]))
    check(name+' no pair gap longer than4 days',(z.gap_days<=4).all())
F=pd.read_csv(OUT/'feature_forward_relationships_all54.csv')
check('54 features x8 outcomes x12 periods =5184 unique screens',len(F)==5184 and F[['feature','outcome','period']].duplicated().sum()==0 and F.feature.nunique()==54)
for file in OUT.glob('*.csv'):
    df=pd.read_csv(file)
    check('no numeric infinity: '+file.name,not np.isinf(df.select_dtypes(include='number').to_numpy()).any())
M=pd.read_csv(OUT.parent/'2026-11-16_gold_timing_audit/features_calendar_same_label_gold17.csv',index_col=0,parse_dates=True)
idx=g.index;lp=np.log(g.close);future=100*(lp.shift(-20)-lp)
for yr in [2017,2025]:
    end=pd.Series(idx,index=idx).shift(-20)
    mask=(idx.year==yr)&(end.dt.year==yr)
    z=pd.concat([M.momentum_20[mask],future[mask]],axis=1).dropna()
    q=F[(F.feature=='momentum_20')&(F.outcome=='return_20')&(F.period==str(yr))].iloc[0]
    check(f'annual future target ends same year {yr}',q.n==len(z) and np.isclose(q.pearson,z.iloc[:,0].corr(z.iloc[:,1])))
C=pd.read_csv(OUT/'native_cot_weekly.csv');P=pd.read_csv(OUT/'native_cpi_monthly.csv')
check('COT has522 native reports, not expanded daily copies',len(C)==522)
check('CPI has118 observed months and1 missing month',P.cpi_index.notna().sum()==118 and P.cpi_index.isna().sum()==1)
check('missing CPI remains missing October2025',P.loc[P.reference_month=='2025-10-01','cpi_index'].isna().all())
E=pd.read_csv(OUT/'gold_features_54_explained_TH.csv')
check('all54 explanations, units, reasons and figures populated',len(E)==54 and E.id.nunique()==54 and E[['unit_plain_th','measurement_plain_th','reason_plain_th','limitation_plain_th','figures']].notna().all().all())
class Parser(HTMLParser):
    def __init__(self):super().__init__();self.ids=set();self.links=[];self.images=[];self.downloads=[];self.features=0
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:self.ids.add(a['id'])
        if tag=='a':
            self.links.append(a.get('href',''))
            if 'download' in a:self.downloads.append((a['download'],a.get('href','')))
        if tag=='img':self.images.append(a['src'])
        if tag=='article' and a.get('class')=='feature':self.features+=1
doc=(OUT/'Gold_Yearly_Distribution_Features_TH.html').read_text();p=Parser();p.feed(doc)
check('13 embedded PNG figures and54 feature cards',len(p.images)==13 and p.features==54)
check('all internal report anchors resolve',all(x[1:] in p.ids for x in p.links if x.startswith('#')))
for src,name in zip(p.images,S['figures']):check('embedded image matches PNG: '+name,base64.b64decode(src.split(',',1)[1])==(OUT/name).read_bytes())
for name,href in p.downloads:check('embedded download matches artifact: '+name,base64.b64decode(href.split(',',1)[1])==(OUT/name).read_bytes())
check('report does not fetch external JavaScript/images','<script src=' not in doc and all(src.startswith('data:image/png;base64,') for src in p.images))
check('runtime gold.py remains empty',(ROOT/'src/quant/features/gold.py').stat().st_size==0)
record={'classification':'LOCAL_ARITHMETIC_AND_ARTIFACT_CHECKS_NOT_INDEPENDENT_AUDIT','status':'PASS','checks_passed':len(checks),'checks':checks,'visual_checks':'PNG03/05/08/12/13 inspected individually; remaining figures reviewed in a contact sheet; browser inspection reported separately in conversation','model_training_performed':False,'causal_validation_performed':False,'historical_market_clock_certified':False}
(OUT/'verification.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
with ZipFile(OUT/'Gold_Yearly_Distribution_Features_TH.zip','w',ZIP_DEFLATED) as z:
    for path in sorted(OUT.iterdir()):
        if path.is_file() and path.suffix!='.zip':z.write(path,path.name)
with ZipFile(OUT/'Gold_Yearly_Distribution_Features_TH.zip') as z:
    assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
print(json.dumps({'status':'PASS','checks':len(checks),'zip_entries':len(z.namelist()),'zip_bytes':(OUT/'Gold_Yearly_Distribution_Features_TH.zip').stat().st_size}))
