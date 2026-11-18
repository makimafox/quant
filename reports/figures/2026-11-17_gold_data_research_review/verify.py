"""Verify source identity, trailing transformations and report packaging."""
from pathlib import Path
from html.parser import HTMLParser
from zipfile import ZipFile,ZIP_DEFLATED
import base64,hashlib,json
import numpy as np
import pandas as pd
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[2];TIME=OUT.parent/'2026-11-16_gold_timing_audit'
checks=[]
def check(name,ok):
    assert bool(ok),name
    checks.append(name)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
manifest=json.loads((OUT/'manifest.json').read_text())
for x in manifest['inputs']:check('unchanged input '+x['path'],digest(ROOT/x['path'])==x['sha256'])
for x in manifest['outputs']:check('output hash '+x['path'],digest(OUT/x['path'])==x['sha256'])
inv=pd.read_csv(OUT/'actual_data_inventory.csv');P=pd.read_csv(OUT/'project_only_prototype_matrix.csv',index_col=0,parse_dates=True);F=pd.read_csv(TIME/'features_calendar_same_label_gold17.csv',index_col=0,parse_dates=True)
check('all9 series inspected, previous hashes match',len(inv)==9 and inv.matches_previous_analysis.all())
check('gold2581,COT522,CPI118nonmissing',int(inv.loc[inv.series=='XAUUSD','rows'].iloc[0])==2581 and int(inv.loc[inv.series=='GOLD','rows'].iloc[0])==522 and int(inv.loc[inv.series=='CPIAUCSL','nonmissing_values'].iloc[0])==118)
check('prototype12 columns2581 rows',P.shape==(2581,12))
check('complete old54 count1765',int(F.notna().all(axis=1).sum())==1765)
check('no prototype infinities',not np.isinf(P.to_numpy()).any())
for name in ['gold_resilience_joint_pressure','cot_net_up_with_long_add','cot_net_up_with_short_reduction','failed_high_breakout20']:check('binary '+name,set(P[name].dropna().unique())<={0,1})
check('close location in[-1,1]',P.close_location_in_bar.dropna().between(-1-1e-12,1+1e-12).all())
check('upper wick fraction in[0,1]',P.upper_wick_fraction.dropna().between(-1e-12,1+1e-12).all())
for name in ['cot_publication_proxy_age_days','cpi_publication_proxy_age_days']:check('nonnegative proxy age '+name,(P[name].dropna()>=0).all())
check('age weighted COT agrees formula',np.allclose(P.cot_delta4_age_weighted,100*F.cot_net_change4w*np.exp(-P.cot_publication_proxy_age_days/7),equal_nan=True))
log=pd.read_csv(OUT/'rolling_transformation_fit_audit.csv',parse_dates=['origin','training_first','training_last'])
check('every rolling transformation uses only earlier origins',(log.training_last<log.origin).all() and log.n_training.between(100,120).all())
Z=pd.DataFrame({'y':100*F.momentum_5,'d':100*F.dxy_momentum5,'ry':100*F.real_yield_change5,'sp':100*F.sp500_momentum5})
for i in [300,1300,2200]:
    # Recompute from an explicit truncated prefix; future rows are inaccessible.
    prefix=Z.iloc[:i+1];tr=prefix.iloc[max(0,len(prefix)-121):-1].dropna();x=np.column_stack([np.ones(len(tr)),tr[['d','ry','sp']]]);y=tr.y.to_numpy();b=np.linalg.solve(x.T@x,x.T@y);now=prefix.iloc[-1]
    expected=[b[1],b[2],now.y-np.dot(np.r_[1,now[['d','ry','sp']].to_numpy()],b)]
    actual=P.iloc[i][['known_context_dollar_slope120','known_context_yield_slope120','gold_beyond_known_context5']].to_numpy()
    check('prefix-only transformation recomputation '+str(i),np.allclose(actual,expected,rtol=1e-7,atol=1e-9))
screen=pd.read_csv(OUT/'prototype_descriptive_forward_screen.csv',dtype={'period':str})
check('288 unique prototype screens',len(screen)==288 and not screen[['feature','outcome','period']].duplicated().any())
check('correlations bounded',screen.pearson.dropna().between(-1-1e-12,1+1e-12).all())
rows=pd.read_csv(OUT/'actual_rows_first_last.csv');market=pd.read_csv(ROOT/'src/quant/data/cleaned/cleaned_market_prices.csv');macro=pd.read_csv(ROOT/'src/quant/data/cleaned/cleaned_macro_indicators.csv');cot=pd.read_csv(ROOT/'src/quant/data/cleaned/cleaned_cot_positioning.csv')
for _,r in rows.iterrows():
    if r.series in set(market.symbol):s=market[(market.symbol==r.series)&(market.trade_date==r.date)].close
    elif r.series in set(macro.series_id):s=macro[(macro.series_id==r.series)&(macro.obs_date==r.date)].value
    else:s=cot[(cot.commodity==r.series)&(cot.report_date==r.date)].net_speculative_position
    check('actual row matches source '+r.series+' '+r.date,len(s)==1 and np.isclose(s.iloc[0],r.value))
sources=json.loads((OUT/'external_source_review.json').read_text());check('22 source reviews with depth/limits/URLs',len(sources)==22 and all(x['review_depth'] and x['limitation'] and x['url'].startswith('https://') for x in sources))
class Parser(HTMLParser):
    def __init__(self):super().__init__();self.ids=set();self.images=[];self.downloads=[]
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if 'id' in a:self.ids.add(a['id'])
        if tag=='img':self.images.append(a['src'])
        if tag=='a' and 'download' in a:self.downloads.append((a['download'],a['href']))
parser=Parser();doc=(OUT/'Gold_Data_Research_Review_TH.html').read_text();parser.feed(doc)
check('all12 prototype and22 source anchors present',all('P'+f'{i:02d}' in parser.ids for i in range(1,13)) and all('R'+f'{i:02d}' in parser.ids for i in range(1,23)))
check('3 embedded images, offline report',len(parser.images)==3 and all(s.startswith('data:image/png;base64,') for s in parser.images))
for src,path in zip(parser.images,sorted(OUT.glob('0*.png'))):check('image embeds exact '+path.name,base64.b64decode(src.split(',',1)[1])==path.read_bytes())
for name,href in parser.downloads:check('download matches '+name,base64.b64decode(href.split(',',1)[1])==(OUT/name).read_bytes())
check('gold.py still empty',(ROOT/'src/quant/features/gold.py').stat().st_size==0)
record={'status':'PASS','classification':'LOCAL_ARITHMETIC_ARTIFACT_CHECKS_NOT_INDEPENDENT_RESEARCH_AUDIT','checks_passed':len(checks),'checks':checks,'forecast_model_training':False,'rolling_explanatory_equations_fitted':True,'certified_historical_point_in_time':False,'external_empirical_observations_imported':0,'visual_checks':'Figures02/03 individually inspected; figure01 inspected separately; no browser-render check claimed for this report'}
(OUT/'verification.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
with ZipFile(OUT/'Gold_Data_Research_Review_TH.zip','w',ZIP_DEFLATED) as z:
    for p in sorted(OUT.iterdir()):
        if p.is_file() and p.suffix!='.zip':z.write(p,p.name)
with ZipFile(OUT/'Gold_Data_Research_Review_TH.zip') as z:assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
print(json.dumps({'status':'PASS','checks':len(checks),'zip_entries':len(z.namelist())}))
