"""Render the generated Markdown report with embedded CJK TrueType text."""
import argparse
import html
from pathlib import Path
import re
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, NextPageTemplate,
                               PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--markdown', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/simhei.ttf'),
                        help='A CJK TrueType font; required explicitly outside Windows.')
    args = parser.parse_args()
    if not args.font.is_file():
        parser.error('Supply --font with an installed Chinese TrueType .ttf font.')
    pdfmetrics.registerFont(TTFont('CJK', str(args.font)))
    styles = {
        'body': ParagraphStyle('body', fontName='CJK', fontSize=10.5, leading=16,
                               wordWrap='CJK', spaceAfter=7, textColor=colors.HexColor('#253047')),
        'cell': ParagraphStyle('cell', fontName='CJK', fontSize=9, leading=13, wordWrap='CJK'),
        'title': ParagraphStyle('title', fontName='CJK', fontSize=21, leading=29,
                               spaceAfter=18, textColor=colors.HexColor('#123456'), keepWithNext=True),
        'h2': ParagraphStyle('h2', fontName='CJK', fontSize=14, leading=21,
                            spaceBefore=12, spaceAfter=8, keepWithNext=True),
        'h3': ParagraphStyle('h3', fontName='CJK', fontSize=11.5, leading=18,
                            spaceBefore=8, spaceAfter=6, keepWithNext=True),
    }

    def markup(text):
        text = html.escape(text)
        text = re.sub(r'\[([^]]+)\]\((https?://[^)]+)\)', r'<link href="\2" color="#2563eb">\1</link>', text)
        text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
        return text.replace('`', '')

    def para(text, kind='body'):
        return Paragraph(markup(text), styles[kind])

    def footer(canvas, doc):
        canvas.saveState()
        width, height = canvas._pagesize
        canvas.setStrokeColor(colors.HexColor('#d8e0e8'))
        canvas.line(42, 35, width-42, 35)
        canvas.setFont('CJK', 8)
        canvas.setFillColor(colors.HexColor('#64748b'))
        canvas.drawString(42, 22, 'Office-Home | 可靠性选样与伪标签训练')
        canvas.drawRightString(width-42, 22, str(doc.page))
        canvas.restoreState()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(str(args.output), title='有限标注下的跨域识别：可靠性选样与伪标签训练',
                          author='Office-Home course project', leftMargin=42, rightMargin=42,
                          topMargin=40, bottomMargin=47)
    for name, size in [('portrait', A4), ('landscape', landscape(A4))]:
        frame = Frame(42, 47, size[0]-84, size[1]-87, leftPadding=0, rightPadding=0,
                      topPadding=0, bottomPadding=0, id=name)
        doc.addPageTemplates(PageTemplate(id=name, frames=[frame], pagesize=size, onPage=footer))
    lines = args.markdown.read_text(encoding='utf-8').splitlines()
    story = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith('!['):
            figures = []
            while i < len(lines) and lines[i].strip().startswith('!['):
                match = re.fullmatch(r'!\[([^]]*)\]\(([^)]+)\)', lines[i].strip())
                if not match:
                    raise ValueError('Unsupported image syntax: '+lines[i])
                figures.append((match[1], args.markdown.parent/match[2]))
                i += 1
            story.extend([NextPageTemplate('landscape'), PageBreak(), para('标注预算与识别表现', 'h2')])
            for title, path in figures:
                chart = Image(str(path))
                width = landscape(A4)[0]-84
                chart.drawHeight = width*chart.imageHeight/chart.imageWidth
                chart.drawWidth = width
                story.extend([chart, Spacer(1, 6)])
            story.extend([NextPageTemplate('portrait'), PageBreak()])
            continue
        if line.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                cells = [cell.strip() for cell in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?', cell) for cell in cells):
                    rows.append([para(cell, 'cell') for cell in cells])
                i += 1
            count = len(rows[0])
            if any(len(row) != count for row in rows):
                raise ValueError('Table has inconsistent column counts')
            table = Table(rows, colWidths=[(A4[0]-84)/count]*count, repeatRows=1, hAlign='LEFT')
            table.setStyle(TableStyle([
                ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e7eef6')),
                ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#f6f8fb')]),
                ('LINEBELOW', (0,0), (-1,0), .6, colors.HexColor('#b5c5d6')),
                ('VALIGN', (0,0), (-1,-1), 'TOP'),
                ('LEFTPADDING', (0,0), (-1,-1), 7), ('RIGHTPADDING', (0,0), (-1,-1), 7),
                ('TOPPADDING', (0,0), (-1,-1), 6), ('BOTTOMPADDING', (0,0), (-1,-1), 6),
            ]))
            story.extend([table, Spacer(1,8)])
            continue
        if line.startswith('### '):
            story.append(para(line[4:], 'h3'))
        elif line.startswith('## '):
            story.append(para(line[3:], 'h2'))
        elif line.startswith('# '):
            story.append(para(line[2:], 'title'))
        else:
            story.append(para(line))
        i += 1
    doc.build(story)
    print(args.output)


if __name__ == '__main__':
    main()
