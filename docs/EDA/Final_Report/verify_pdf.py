"""Render final PDF for visual QA. UNVERIFIED provenance; Final_Report/ writes only."""
from pathlib import Path
import json,re
import pymupdf
from PIL import Image,ImageOps,ImageDraw
HERE=Path(__file__).resolve().parent

def main():
    qa=HERE/'qa';qa.mkdir(exist_ok=True)
    for pattern in ['page_*.png','contact_*.png']:
        for p in qa.glob(pattern):
            assert p.parent.resolve()==qa.resolve() and p.is_file()
            p.unlink() # only this final package's generated preview files
    doc=pymupdf.open(HERE/'Gold_EDA_Final_Report.pdf');records=[]
    for i,page in enumerate(doc):
        pix=page.get_pixmap(matrix=pymupdf.Matrix(1.5,1.5),alpha=False)
        path=qa/f'page_{i+1:02d}.png';pix.save(path)
        text=page.get_text();body=text.replace('TradingView XAUUSD | Audited academic EDA','').replace('UNVERIFIED provenance | Availability NOT TESTABLE | CPI/COT predictive gate FAIL','').strip()
        outside=[]
        for word in page.get_text('words'):
            x0,y0,x1,y1=word[:4]
            if x0<0 or y0<0 or x1>page.rect.width+.5 or y1>page.rect.height+.5:outside.append(word[4])
        records.append(dict(page=i+1,text_characters=len(body),image_count=len(page.get_images()),words_outside_page=len(outside),rendered_png=path.name))
        assert len(body)>80 and not outside,f'Blank or clipped page {i+1}'
    for start in range(0,len(doc),8):
        canvas=Image.new('RGB',(840,4*610+35),'#dce4e8');draw=ImageDraw.Draw(canvas)
        draw.text((10,8),'Final PDF visual QA | UNVERIFIED provenance | NOT CLEARED',fill='black')
        for slot,page in enumerate(range(start,min(start+8,len(doc)))):
            im=Image.open(qa/f'page_{page+1:02d}.png').convert('RGB');thumb=ImageOps.contain(im,(400,575))
            x=10+(slot%2)*420;y=32+(slot//2)*610;canvas.paste(thumb,(x,y));draw.text((x,y+578),f'Page {page+1}',fill='black')
        canvas.save(qa/f'contact_{start//8+1:02d}.png')
    (qa/'PDF_Layout_Checks.json').write_text(json.dumps({'provenance_status':'UNVERIFIED','renderer':'PyMuPDF; Poppler unavailable','pages':records,'all_pages_rendered':True,'no_blank_or_out_of_bounds_text':True,'manual_visual_review':'PENDING'},indent=2),encoding='utf-8')
    print('Rendered',len(doc),'pages; no blank pages or text outside page bounds.')
    print('Key table pages:',[(i+1,[marker for marker in ['Table 8.','Table 9.','Table 13.','Table 15.','Table 18.'] if marker in page.get_text()]) for i,page in enumerate(doc) if any(marker in page.get_text() for marker in ['Table 8.','Table 9.','Table 13.','Table 15.','Table 18.'])])

if __name__=='__main__':main()
