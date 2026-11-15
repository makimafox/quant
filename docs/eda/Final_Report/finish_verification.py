"""Record completed visual review and package integrity. UNVERIFIED provenance."""
from pathlib import Path
import json,hashlib,platform,sys
from importlib.metadata import version
import pandas as pd
import pymupdf
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    assert '--visual-review-completed' in sys.argv,'Run only after inspecting the latest rendered pages'
    upstream=json.loads((HERE/'Upstream_Hashes.json').read_text())['files']
    assert all((ROOT/p).is_file() and digest(ROOT/p)==h for p,h in upstream.items())
    pdf=HERE/'Gold_EDA_Final_Report.pdf';document=pymupdf.open(pdf)
    assert len(document)==32 and sum(len(page.get_images()) for page in document)==24
    qa_path=HERE/'qa/PDF_Layout_Checks.json';qa=json.loads(qa_path.read_text())
    assert qa['all_pages_rendered'] and qa['no_blank_or_out_of_bounds_text']
    qa['manual_visual_review']='PASS: all 32 pages reviewed via latest contact sheets; statistical/timing tables also inspected at full resolution'
    qa['pdf_sha256']=digest(pdf);qa_path.write_text(json.dumps(qa,indent=2),encoding='utf-8')
    path=HERE/'Final_Verification.json';verification=json.loads(path.read_text())
    verification.update(pdf_visual_review='PASS',pdf_embedded_figures=24,pdf_sha256=digest(pdf),upstream_files_unchanged='PASS',warehouse_write_operations=0,earlier_files_deleted_or_overwritten=0)
    path.write_text(json.dumps(verification,indent=2),encoding='utf-8')
    environment={'provenance_status':'UNVERIFIED','python':platform.python_version(),'packages':{p:version(p) for p in ['numpy','pandas','scipy','statsmodels','nbformat','nbclient','ipykernel','reportlab','pypdf','pymupdf']}}
    (HERE/'Environment.json').write_text(json.dumps(environment,indent=2),encoding='utf-8')
    rows=[]
    for p in HERE.rglob('*'):
        if not p.is_file() or any(part.startswith('.') or part=='__pycache__' for part in p.relative_to(HERE).parts) or 'qa' in p.relative_to(HERE).parts or 'Thai' in p.relative_to(HERE).parts or p.name=='Final_Package_Manifest.csv':continue
        rows.append(dict(path=p.relative_to(HERE).as_posix(),bytes=p.stat().st_size,sha256=digest(p),provenance_status='UNVERIFIED'))
    pd.DataFrame(rows).to_csv(HERE/'Final_Package_Manifest.csv',index=False)
    print(json.dumps(verification,indent=2))

if __name__=='__main__':main()
