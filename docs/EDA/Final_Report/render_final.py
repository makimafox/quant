"""HTML/PDF from one numbered content model. UNVERIFIED provenance."""
from pathlib import Path
import html,re

def text(value):
    return str(value).replace('\u2013','-').replace('\u2014','-').replace('\u2011','-').replace('\u2019',"'")

def html_report(here,doc,stem):
    pieces=['<div class="banner">UNVERIFIED provenance | NOT CLEARED for forecasting | Availability NOT TESTABLE | CPI/COT predictive gate FAIL</div>']
    nav=[];heading_count=0
    for block in doc['blocks']:
        kind=block['kind']
        if kind=='heading':
            heading_count+=1;tag='h1' if block['level']==0 else 'h2' if block['level']==1 else 'h3'
            pieces.append(f'<{tag} id="s{heading_count}">{html.escape(block["text"])}</{tag}>')
            if block['level']==1:nav.append(f'<a href="#s{heading_count}">{html.escape(block["text"])}</a>')
        elif kind in ['paragraph','warning']:
            pieces.append('<p class="'+('warning' if kind=='warning' else 'body')+'">'+html.escape(block['text'])+'</p>')
        elif kind=='table':
            pieces.append(f'<section class="table"><h4>Table {block["number"]}. {html.escape(block["title"])}</h4><div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(c)+'</th>' for c in block['columns'])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(c)+'</td>' for c in row)+'</tr>' for row in block['rows'])+'</tbody></table></div><p class="note">Rounded display; full precision in <a href="'+block['file']+'">'+block['file']+'</a>. UNVERIFIED provenance.</p></section>')
        elif kind=='figure':
            pieces.append(f'<figure id="f{block["number"]}"><figcaption>Figure {block["number"]}. {html.escape(block["caption"])}</figcaption><a href="{block["file"]}"><img src="{block["file"]}" alt="Figure {block["number"]}: {html.escape(block["caption"])}"></a><p>{html.escape(block["explanation"])}</p><p class="note">Corrected source: {html.escape(block["source"])}. Full-resolution image available by opening the figure.</p></figure>')
    style='''body{max-width:1180px;margin:35px auto;padding:0 28px;color:#1e2933;font:17px/1.65 Georgia,serif}h1,h2,h3,h4,nav,.banner{font-family:Arial,sans-serif}h1{font-size:31px;color:#123c4b;line-height:1.25}h2{font-size:25px;border-bottom:2px solid #1d6173;padding-top:32px}h3{font-size:20px}h4,figcaption{font-size:17px;font-weight:bold}.banner,.warning{background:#fff1ee;border-left:5px solid #a52b21;padding:14px;font-family:Arial,sans-serif}.banner{font-size:13px}nav{display:grid;gap:5px;font-size:14px;padding:20px;background:#f0f5f7}table{border-collapse:collapse;width:100%;font:13px/1.5 Arial,sans-serif}th{background:#194c5b;color:white}td,th{border:1px solid #ccd8dc;padding:9px;vertical-align:top}tr:nth-child(even){background:#f5f8fa}.scroll{overflow:auto}figure{margin:35px 0;padding:15px;border:1px solid #ccd8dc}figure img{max-width:100%;height:auto}figcaption{font-family:Arial,sans-serif}.note{font:12px/1.5 Arial,sans-serif;color:#536570}a{color:#13586b}@media print{nav{display:none}.scroll{overflow:visible}figure{break-inside:avoid}}'''
    (here/(stem+'.html')).write_text('<!doctype html><html lang="en"><head><meta charset="utf-8"><title>'+html.escape(doc['title'])+'</title><style>'+style+'</style></head><body><nav>'+''.join(nav)+'</nav>'+''.join(pieces)+'</body></html>',encoding='utf-8')

def pdf_report(here,doc,stem):
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,LongTable,TableStyle,Image,KeepTogether
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from PIL import Image as PILImage
    regular=Path('C:/Windows/Fonts/arial.ttf');bold=Path('C:/Windows/Fonts/arialbd.ttf')
    if regular.exists() and bold.exists():
        pdfmetrics.registerFont(TTFont('ReportFont',str(regular)));pdfmetrics.registerFont(TTFont('ReportBold',str(bold)));font='ReportFont';bf='ReportBold'
    else:font='Helvetica';bf='Helvetica-Bold'
    W,H=A4;width=W-92
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='AcademicBody',fontName=font,fontSize=10,leading=14.5,spaceAfter=9))
    styles.add(ParagraphStyle(name='AcademicTitle',fontName=bf,fontSize=22,leading=28,spaceAfter=18,textColor=colors.HexColor('#163e4b')))
    styles.add(ParagraphStyle(name='AcademicChapter',fontName=bf,fontSize=17,leading=22,spaceAfter=14,textColor=colors.HexColor('#163e4b'),keepWithNext=True))
    styles.add(ParagraphStyle(name='AcademicSub',fontName=bf,fontSize=12,leading=16,spaceBefore=8,spaceAfter=9,keepWithNext=True))
    styles.add(ParagraphStyle(name='AcademicCaption',fontName=bf,fontSize=9,leading=12,spaceBefore=9,spaceAfter=8,keepWithNext=True))
    styles.add(ParagraphStyle(name='AcademicCell',fontName=font,fontSize=7.2,leading=10,splitLongWords=True))
    styles.add(ParagraphStyle(name='AcademicHeader',fontName=bf,fontSize=7.5,leading=10,textColor=colors.white))
    styles.add(ParagraphStyle(name='AcademicNote',fontName=font,fontSize=8,leading=11,spaceAfter=10,textColor=colors.HexColor('#536570')))
    styles.add(ParagraphStyle(name='AcademicWarning',fontName=bf,fontSize=10,leading=14,backColor=colors.HexColor('#fff1ee'),borderColor=colors.HexColor('#a52b21'),borderWidth=1,borderPadding=10,spaceBefore=10,spaceAfter=18))
    def para(value,style='AcademicBody'):return Paragraph(html.escape(text(value)),styles[style])
    story=[]
    def add(flow):
        if story and isinstance(story[-1],Paragraph) and story[-1].style.name=='AcademicSub':
            heading=story.pop()
            flow=KeepTogether([heading]+(flow._content if isinstance(flow,KeepTogether) else [flow]))
        story.append(flow)
    for block in doc['blocks']:
        kind=block['kind']
        if kind=='heading':
            if block['level']==1:story.append(PageBreak())
            story.append(para(block['text'],'AcademicTitle' if block['level']==0 else 'AcademicChapter' if block['level']==1 else 'AcademicSub'))
        elif kind in ['paragraph','warning']:add(KeepTogether([para(block['text'],'AcademicWarning' if kind=='warning' else 'AcademicBody')]))
        elif kind=='table':
            caption=para(f'Table {block["number"]}. {block["title"]}','AcademicCaption')
            n=len(block['columns']);weights=[]
            for i,col in enumerate(block['columns']):
                values=[len(row[i]) for row in block['rows']];weights.append(max(12,min(58,(sum(values)/max(1,len(values)))*.7+len(col)*.3)))
            widths=[width*x/sum(weights) for x in weights]
            cells=[[para(c,'AcademicHeader') for c in block['columns']]]+[[para(c,'AcademicCell') for c in row] for row in block['rows']]
            table=LongTable(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#194c5b')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f3f7f8')]),('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.4,colors.HexColor('#ccd8dc')),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
            add(KeepTogether([caption,table,Spacer(1,5),para('Display rounded to six significant digits where applicable. Full-precision companion: '+block['file']+'. UNVERIFIED provenance.','AcademicNote')]))
        elif kind=='figure':
            story.append(Spacer(1,10));imagepath=here/block['file']
            with PILImage.open(imagepath) as im:iw,ih=im.size
            scale=min(width/iw,480/ih);image=Image(str(imagepath),width=iw*scale,height=ih*scale);image.hAlign='CENTER'
            story.append(KeepTogether([para(f'Figure {block["number"]}. {block["caption"]}','AcademicCaption'),image,Spacer(1,10),para(block['explanation']),para('Corrected source: '+block['source']+'. Full-resolution PNG included in figures/.','AcademicNote')]))
    def furniture(canvas,document):
        canvas.saveState();canvas.setFont(font,8);canvas.setFillColor(colors.HexColor('#194c5b'));canvas.drawString(46,H-29,'TradingView XAUUSD | Audited academic EDA')
        canvas.setStrokeColor(colors.HexColor('#ccd8dc'));canvas.line(46,H-36,W-46,H-36)
        canvas.setFont(font,6.7);canvas.setFillColor(colors.HexColor('#9c2b22'));canvas.drawString(46,28,'UNVERIFIED provenance | Availability NOT TESTABLE | CPI/COT predictive gate FAIL')
        canvas.setFillColor(colors.HexColor('#536570'));canvas.drawRightString(W-46,16,str(document.page));canvas.restoreState()
    compact=[]
    for item in story:
        if isinstance(item,PageBreak) and (not compact or isinstance(compact[-1],PageBreak)):continue
        compact.append(item)
    if compact and isinstance(compact[-1],PageBreak):compact.pop()
    document=SimpleDocTemplate(str(here/(stem+'.pdf')),pagesize=A4,rightMargin=46,leftMargin=46,topMargin=51,bottomMargin=46,title=doc['title'],author='Academic EDA project - audited synthesis')
    document.build(compact,onFirstPage=furniture,onLaterPages=furniture)
