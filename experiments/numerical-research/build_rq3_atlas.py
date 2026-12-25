"""Compose a PDF from the saved RQ3 figures using ReportLab. No numerical stage.

This authoring utility needs reportlab and a Cyrillic TrueType font. PNG/SVG
plots themselves are produced through the ordinary ViKi Docker runtime.
"""
import argparse
import json
from pathlib import Path


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plots',type=Path,required=True)
    p.add_argument('--out',type=Path)
    p.add_argument('--font',type=Path,default=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'))
    p.add_argument('--bold-font',type=Path,default=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'))
    args=p.parse_args(argv)
    from reportlab.pdfgen import canvas
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.pagesizes import A4,landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph
    from reportlab.lib.utils import ImageReader
    from xml.sax.saxutils import escape
    pages=json.loads((args.plots/'pages.json').read_text())
    output=args.out or args.plots/'RQ3-D9-atlas.pdf'
    if output.exists():raise ValueError('select a fresh PDF output')
    pdfmetrics.registerFont(TTFont('Atlas',str(args.font)))
    pdfmetrics.registerFont(TTFont('AtlasBold',str(args.bold_font)))
    width,height=landscape(A4);margin=32
    doc=canvas.Canvas(str(output),pagesize=(width,height))
    doc.setTitle('RQ3 / D9 - атлас результатов')
    doc.setAuthor('ViKi')
    title_style=ParagraphStyle('Title',fontName='AtlasBold',fontSize=16,leading=20,textColor='#152536')
    body_style=ParagraphStyle('Body',fontName='Atlas',fontSize=10,leading=14,textColor='#273849')
    caption_style=ParagraphStyle('Caption',fontName='Atlas',fontSize=9,leading=12,textColor='#394b5b')
    def paragraph(text,x,top,w,style):
        block=Paragraph(text,style);_,h=block.wrap(w,1000);block.drawOn(doc,x,top-h);return h
    def footer(number):
        doc.setStrokeColorRGB(.82,.86,.89);doc.line(margin,27,width-margin,27)
        doc.setFont('Atlas',8);doc.setFillColorRGB(.35,.41,.47)
        doc.drawString(margin,14,'ViKi / HO-Cap / D9 / 24 декабря 2026')
        doc.drawRightString(width-margin,14,f'{number} / {len(pages)+1}')
    y=height-margin
    y-=paragraph('RQ3: перенос движения на манипулятор',margin,y,width-2*margin,title_style)+8
    y-=paragraph('Атлас завершённой отладочной матрицы D9',margin,y,width-2*margin,title_style)+14
    intro=('468 запросов: 449 численных результатов и 19 отказов. Девять эпизодов двух участников. '
           'Все B/C, обе руки. E19 и формальное сравнение P1/P2 ещё не выполнены.<br/><br/>'
           '<b>Стол показан отдельно.</b> Пересечение характеризует совместимость человеческого движения '
           'с объёмом робота. Рука человека может лежать на столе и иметь меньшую толщину. '
           'Исходные флаги допустимости и численные результаты сохранены; новая IK не запускалась.<br/><br/>'
           'Средние считаются внутри эпизода и участника. Точки на графиках - эпизоды, '
           'они не являются независимыми участниками. Для плавности используется RMS на активную ось.')
    y-=paragraph(intro,margin,y,width-2*margin,body_style)+18
    doc.setFont('AtlasBold',11);doc.drawString(margin,y,'Содержание');y-=19
    for number,page in enumerate(pages,2):
        line=f'{number:02d}. {page["title"]}'
        y-=paragraph(escape(line),margin+5,y,width-2*margin-10,caption_style)+4
    if y<35:raise ValueError('cover layout overflow')
    footer(1);doc.showPage()
    for number,page in enumerate(pages,2):
        y=height-margin
        head=f'{number-1:02d}. {escape(page["title"])}'
        title_h=paragraph(head,margin,y,width-2*margin,title_style)
        caption=Paragraph(escape(page['caption']),caption_style)
        _,caption_h=caption.wrap(width-2*margin,1000)
        caption_bottom=40
        caption.drawOn(doc,margin,caption_bottom)
        image_top=y-title_h-10
        image_bottom=caption_bottom+caption_h+12
        image=ImageReader(str(args.plots/(page['slug']+'.png')))
        iw,ih=image.getSize();scale=min((width-2*margin)/iw,(image_top-image_bottom)/ih)
        draw_w,draw_h=iw*scale,ih*scale
        if scale<=0:raise ValueError('figure page layout overflow')
        doc.drawImage(image,(width-draw_w)/2,image_bottom+(image_top-image_bottom-draw_h)/2,
                      width=draw_w,height=draw_h,preserveAspectRatio=True,mask='auto')
        footer(number);doc.showPage()
    doc.save()
    print(dict(pdf=str(output),pages=len(pages)+1))


if __name__=='__main__':main()
