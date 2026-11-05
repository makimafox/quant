"""Check renamed EDA links, source integrity and unchanged analytical tables."""
from pathlib import Path
import json,re,hashlib,io
from urllib.parse import unquote,urlsplit
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];HERE=ROOT/'EDA'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def ignored(p):return any(s.startswith('.') or s=='__pycache__' or 'archive' in s.lower() for s in p.relative_to(HERE).parts) or p.suffix=='.zip'
def main():
    baseline=json.loads((HERE/'Layout_Migration_Baseline.json').read_text(encoding='utf-8'))
    assert all(digest(ROOT/p)==h for p,h in baseline['external'].items()),'Outside-EDA file changed'
    assert all(digest(ROOT/p)==h for p,h in baseline['archive'].items()),'Archive changed'
    volatile={'Deliverable_Inventory.csv','Correction_File_Manifest.csv','Final_Package_Manifest.csv','Figure_Manifest.csv'}
    checked=[];failures=[]
    for name,old in baseline['csv'].items():
        p=ROOT/name
        if p.name in volatile:continue
        a=pd.read_csv(io.StringIO(old),float_precision='round_trip');b=pd.read_csv(p,float_precision='round_trip')
        if p.name=='Audit_Checks.csv':
            a=a.sort_values(['check','category']).reset_index(drop=True);b=b.sort_values(['check','category']).reset_index(drop=True)
        try:pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
        except AssertionError as exc:failures.append({'file':name,'difference':str(exc)[:1200]})
        checked.append(name)
    stale=[];broken=[];link_count=0
    obsolete=['Stage'+'_'+c for c in 'ABC']
    for p in HERE.rglob('*'):
        if not p.is_file() or ignored(p) or p.suffix not in {'.md','.html','.py','.json','.csv','.ipynb'}:continue
        text=p.read_text(encoding='utf-8')
        if p.name!='README.md' or p.parent!=HERE:
            if any(n in text for n in obsolete) or re.search(r'\bStage [ABC]\b',text):stale.append(p.relative_to(HERE).as_posix())
        if p.suffix not in {'.html','.md'}:continue
        links=re.findall(r'(?:href|src)=["\x27]([^"\x27]+)',text) if p.suffix=='.html' else re.findall(r'\]\(([^)]+)\)',text)
        for target in links:
            target=target.strip('<>');url=urlsplit(target)
            if url.scheme or target.startswith(('#','data:','mailto:')):continue
            value=unquote(url.path)
            if not value:continue
            destination=(p.parent/value).resolve();link_count+=1
            if not destination.exists():broken.append({'file':p.relative_to(HERE).as_posix(),'target':target})
    result={'outside_eda_unchanged':True,'archive_unchanged':True,'analytical_csvs_compared':len(checked),'table_differences':failures,'stale_names_outside_documented_mapping':stale,'local_links_checked':link_count,'broken_links':broken,'provenance':'UNVERIFIED','forecasting_clearance':'NOT CLEARED'}
    (HERE/'Layout_Verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2));assert not failures and not stale and not broken
if __name__=='__main__':main()
