"""เรนเดอร์ตรวจ PDF ไทยและเก็บผลยืนยัน; UNVERIFIED provenance."""
from pathlib import Path
import json,hashlib,sys
import pymupdf
from PIL import Image,ImageOps,ImageDraw
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]

def main():
    qa=HERE/'qa';qa.mkdir(exist_ok=True);pdfpath=HERE/'Gold_EDA_Final_Report_TH.pdf';doc=pymupdf.open(pdfpath)
    if '--review-completed' in sys.argv:
        result=json.loads((HERE/'Thai_Translation_Verification.json').read_text());result['thai_pdf_visual_review']='PASS: reviewed all rendered contact sheets and selected full-resolution Thai pages';result['pdf_sha256']=hashlib.sha256(pdfpath.read_bytes()).hexdigest()
        upstream=json.loads((HERE/'English_and_Upstream_Hashes_TH.json').read_text(encoding='utf-8'))['files'];assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in upstream.items())
        (HERE/'Thai_Translation_Verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result,indent=2));return
    for pattern in ['page_*.png','contact_*.png']:
        for p in qa.glob(pattern):assert p.parent.resolve()==qa.resolve();p.unlink()
    rows=[]
    for i,page in enumerate(doc):
        page.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5),alpha=False).save(qa/f'page_{i+1:02d}.png')
        outside=[w[4] for w in page.get_text('words') if w[0]<0 or w[1]<0 or w[2]>page.rect.width+1 or w[3]>page.rect.height+1]
        assert not outside and len(page.get_text())>80,(i,outside)
        rows.append({'page':i+1,'image_count':len(page.get_images()),'words_outside_page':len(outside)})
    for start in range(0,len(doc),8):
        image=Image.new('RGB',(840,2475),'#dce4e8');draw=ImageDraw.Draw(image);draw.text((8,8),'Thai PDF QA | UNVERIFIED | NOT TESTABLE | FAIL | NOT CLEARED',fill='black')
        for slot,i in enumerate(range(start,min(start+8,len(doc)))):
            thumbnail=ImageOps.contain(Image.open(qa/f'page_{i+1:02d}.png').convert('RGB'),(400,575));x=10+(slot%2)*420;y=32+(slot//2)*610;image.paste(thumbnail,(x,y));draw.text((x,y+578),f'Page {i+1}',fill='black')
        image.save(qa/f'contact_{start//8+1:02d}.png')
    (qa/'Thai_PDF_Layout_Checks.json').write_text(json.dumps({'provenance_status':'UNVERIFIED','all_pages_rendered':True,'pages':rows,'pdf_sha256':hashlib.sha256(pdfpath.read_bytes()).hexdigest(),'renderer':'PyMuPDF','font':'Leelawadee UI; HarfBuzz shaping; PyThaiNLP newmm word breaks'},indent=2),encoding='utf-8')
    print('Rendered Thai PDF pages:',len(doc))

if __name__=='__main__':main()
