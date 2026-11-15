"""PDF ภาษาไทย: Leelawadee UI + HarfBuzz + การตัดคำไทย; UNVERIFIED."""
from pathlib import Path
import re,html,os
os.environ.setdefault('PYTHAINLP_DATA',str(Path(__file__).resolve().parent/'.pythainlp-data'))
os.environ.setdefault('PYTHAINLP_OFFLINE','1')
from pythainlp.tokenize import word_tokenize

def segmented(value):
    return re.sub(r'[\u0e00-\u0e7f]+',lambda m:'\u200b'.join(word_tokenize(m.group(),engine='newmm')),str(value))

def pdf_report(here,doc,stem):
    from reportlab.platypus import SimpleDocTemplate,Paragraph,KeepTogether,LongTable,TableStyle,Spacer,Image,PageBreak
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from PIL import Image as PILImage
    pdfmetrics.registerFont(TTFont('ThaiBody','C:/Windows/Fonts/LeelawUI.ttf',shapable=True))
    pdfmetrics.registerFont(TTFont('ThaiBold','C:/Windows/Fonts/LeelaUIb.ttf',shapable=True))
    W,H=A4;width=W-88
    def style(name,**kwargs):return ParagraphStyle(name,fontName=kwargs.pop('fontName','ThaiBody'),shaping=1,**kwargs)
    styles={'body':style('body',fontSize=10.5,leading=17,spaceAfter=10),'title':style('title',fontName='ThaiBold',fontSize=20,leading=28,spaceAfter=17,textColor=colors.HexColor('#174654')),'chapter':style('chapter',fontName='ThaiBold',fontSize=17,leading=24,spaceAfter=14,keepWithNext=True),'sub':style('sub',fontName='ThaiBold',fontSize=12,leading=19,spaceBefore=6,spaceAfter=8,keepWithNext=True),'caption':style('caption',fontName='ThaiBold',fontSize=9.5,leading=15,spaceBefore=8,spaceAfter=8,keepWithNext=True),'cell':style('cell',fontSize=8,leading=12,splitLongWords=True),'header':style('header',fontName='ThaiBold',fontSize=8,leading=12,textColor=colors.white),'note':style('note',fontSize=8,leading=12,spaceAfter=9,textColor=colors.HexColor('#536570')),'warning':style('warning',fontName='ThaiBold',fontSize=10,leading=16,borderWidth=1,borderColor=colors.HexColor('#ad3528'),backColor=colors.HexColor('#fff1ee'),borderPadding=9,spaceAfter=16)}
    def p(t,key='body'):
        if key=='title':
            lines=['TradingView XAUUSD ราคาปิดรายวัน','การวิเคราะห์เชิงสำรวจที่ผ่านการตรวจสอบ','และเอกสารส่งต่องานพยากรณ์']
            return Paragraph('<br/>'.join(html.escape(segmented(line)) for line in lines),styles[key])
        return Paragraph(html.escape(segmented(t)),styles[key])
    story=[]
    def add(flow):
        if story and isinstance(story[-1],Paragraph) and story[-1].style.name=='sub':
            heading=story.pop();flow=KeepTogether([heading]+(flow._content if isinstance(flow,KeepTogether) else [flow]))
        story.append(flow)
    for b in doc['blocks']:
        k=b['kind']
        if k=='heading':
            if b['level']==1:story.append(PageBreak())
            story.append(p(b['text'],'title' if b['level']==0 else 'chapter' if b['level']==1 else 'sub'))
        elif k in ['paragraph','warning']:add(KeepTogether([p(b['text'],'warning' if k=='warning' else 'body')]))
        elif k=='table':
            weights=[]
            for i,col in enumerate(b['columns']):
                counts=[len(row[i]) for row in b['rows']];weights.append(max(13,min(68,sum(counts)/max(1,len(counts))*.7+len(col)*.3)))
            widths=[width*w/sum(weights) for w in weights]
            rows=[[p(c,'header') for c in b['columns']]]+[[p(c,'cell') for c in row] for row in b['rows']]
            table=LongTable(rows,colWidths=widths,repeatRows=1,hAlign='LEFT');table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#194c5b')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f3f7f8')]),('GRID',(0,0),(-1,-1),.35,colors.HexColor('#ccd8dc')),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
            add(KeepTogether([p('ตารางที่ '+str(b['number'])+'. '+b['title'],'caption'),table,p('แสดงค่าปัดเศษตามฉบับอังกฤษ ข้อมูลเต็ม: '+b['file']+' | UNVERIFIED','note')]))
        elif k=='figure':
            with PILImage.open(here/b['file']) as im:iw,ih=im.size
            scale=min(width/iw,410/ih);image=Image(str(here/b['file']),width=iw*scale,height=ih*scale)
            add(KeepTogether([Spacer(1,10),p('รูปที่ '+str(b['number'])+'. '+b['caption'],'caption'),image,p(b['explanation']),p('ใช้รูปฉบับแก้ไขเดิม; ป้ายแกนคงภาษาอังกฤษ; เปิด PNG เพื่อดูเต็มขนาด | UNVERIFIED','note')]))
    compact=[]
    for item in story:
        if isinstance(item,PageBreak) and (not compact or isinstance(compact[-1],PageBreak)):continue
        compact.append(item)
    if compact and isinstance(compact[-1],PageBreak):compact.pop()
    def furniture(canvas,document):
        canvas.saveState();canvas.setFont('ThaiBody',8);canvas.setFillColor(colors.HexColor('#194c5b'));canvas.drawString(44,H-29,'TradingView XAUUSD | รายงานวิชาการฉบับภาษาไทย')
        canvas.setFont('ThaiBody',6.8);canvas.setFillColor(colors.HexColor('#a12c22'));canvas.drawString(44,25,'UNVERIFIED | availability NOT TESTABLE | CPI/COT predictive gate FAIL | NOT CLEARED')
        canvas.setFillColor(colors.gray);canvas.drawRightString(W-44,15,str(document.page));canvas.restoreState()
    pdf=SimpleDocTemplate(str(here/(stem+'.pdf')),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=51,bottomMargin=46,title=doc['title'],author='Academic EDA - Thai translation; UNVERIFIED provenance')
    pdf.build(compact,onFirstPage=furniture,onLaterPages=furniture)
