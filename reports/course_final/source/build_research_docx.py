"""Build an editable Word version of the archived complete course report."""
import argparse
import json
import re
from pathlib import Path
from docx import Document
from docx.shared import Mm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT


def node(tag, **attrs):
    el=OxmlElement('w:'+tag)
    for k,v in attrs.items():el.set(qn('w:'+k),str(v))
    return el


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('repo',type=Path)
    p.add_argument('--out',type=Path,default=Path('output'))
    p.add_argument('--source',type=Path)
    a=p.parse_args();repo=a.repo.resolve();a.out.mkdir(parents=True,exist_ok=True)
    source=a.source.resolve() if a.source else repo/'reports/course_final/course_research_report.md'
    raw=source.read_text(encoding='utf-8')
    body=raw[raw.index('# 摘要'):]
    doc=Document();sec=doc.sections[0]
    doc.settings.odd_and_even_pages_header_footer=False
    sec.page_width=Mm(210);sec.page_height=Mm(297)
    sec.top_margin=Mm(18);sec.bottom_margin=Mm(19);sec.left_margin=Mm(19);sec.right_margin=Mm(19)
    navy='16324F';blue='2479A6';ink='283748'
    def font(style,size,color=ink,bold=False):
        style.font.name='Microsoft YaHei';style.font.size=Pt(size);style.font.color.rgb=RGBColor.from_string(color);style.font.bold=bold;style.font.italic=False
        rf=style.element.get_or_add_rPr().get_or_add_rFonts()
        for k in list(rf.attrib):
            if 'Theme' in k:del rf.attrib[k]
        for k in ('ascii','hAnsi','eastAsia','cs'):rf.set(qn('w:'+k),'Microsoft YaHei')
    for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Caption']:
        font(doc.styles[name],11)
    normal=doc.styles['Normal'];normal.paragraph_format.line_spacing=Pt(18.5);normal.paragraph_format.space_after=Pt(8)
    normal.paragraph_format.widow_control=True
    for name,size in [('Heading 1',17),('Heading 2',12.5)]:
        s=doc.styles[name];font(s,size,navy if name=='Heading 1' else blue,False)
        s.paragraph_format.keep_with_next=True;s.paragraph_format.space_before=Pt(0 if name=='Heading 1' else 10)
        s.paragraph_format.space_after=Pt(10 if name=='Heading 1' else 10);s.paragraph_format.line_spacing=Pt(24 if name=='Heading 1' else 18)
    doc.styles['Heading 1'].paragraph_format.page_break_before=False
    doc.styles['Heading 1'].paragraph_format.space_before=Pt(18)
    font(doc.styles['Title'],27,navy);font(doc.styles['Subtitle'],14,blue)
    for border in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr'):border.getparent().remove(border)
    font(doc.styles['Caption'],9,blue);doc.styles['Caption'].paragraph_format.space_after=Pt(0)
    for name,size in [('TOC 1',9.5),('Report Code',8.5),('Report Body',11),('Report Reference',10.5)]:
        if name not in doc.styles:doc.styles.add_style(name,1)
        s=doc.styles[name];font(s,size);s.paragraph_format.space_after=Pt(0)
        s.paragraph_format.line_spacing=Pt(20 if name=='TOC 1' else 13)
    doc.styles['TOC 1'].paragraph_format.keep_with_next=False
    body_style=doc.styles['Report Body']
    body_style.base_style=normal
    body_style.paragraph_format.line_spacing=Pt(18.5)
    body_style.paragraph_format.space_after=Pt(8)
    body_style.element.get_or_add_pPr().append(node('ind',firstLineChars=200,firstLine=440))
    reference_style=doc.styles['Report Reference']
    reference_style.base_style=normal
    reference_style.paragraph_format.line_spacing=Pt(17)
    reference_style.paragraph_format.space_after=Pt(7)
    # Native numbering on level-one headings; TOC uses real heading styles.
    numbering=doc.part.numbering_part.element
    abstract_id=max([int(x.get(qn('w:abstractNumId'))) for x in numbering.findall(qn('w:abstractNum'))]+[-1])+1
    num_id=max([int(x.get(qn('w:numId'))) for x in numbering.findall(qn('w:num'))]+[0])+1
    abstract=node('abstractNum',abstractNumId=abstract_id);abstract.append(node('multiLevelType',val='singleLevel'))
    level=node('lvl',ilvl=0)
    for child in [node('start',val=1),node('numFmt',val='decimalZero'),node('pStyle',val='Heading1'),node('lvlText',val='%1'),node('suff',val='space')]:level.append(child)
    abstract.append(level);numbering.append(abstract)
    num=node('num',numId=num_id);num.append(node('abstractNumId',val=abstract_id));numbering.append(num)
    np=node('numPr');np.append(node('ilvl',val=0));np.append(node('numId',val=num_id));doc.styles['Heading 1'].element.get_or_add_pPr().append(np)
    def field(par,instruction):
        run=par.add_run();run._r.append(node('fldChar',fldCharType='begin'))
        r=par.add_run();el=node('instrText');el.set(qn('xml:space'),'preserve');el.text=' '+instruction+' ';r._r.append(el)
        par.add_run()._r.append(node('fldChar',fldCharType='separate'))
        par.add_run()._r.append(node('fldChar',fldCharType='end'))
    def link(par,label,url=None,anchor=None):
        h=node('hyperlink')
        if url:h.set(qn('r:id'),par.part.relate_to(url,RT.HYPERLINK,is_external=True))
        if anchor:h.set(qn('w:anchor'),anchor)
        r=node('r');rp=node('rPr');rp.append(node('color',val=blue));r.append(rp)
        t=node('t');t.text=label;r.append(t);h.append(r);par._p.append(h)
    pattern=re.compile(r'\[([^\]]+)\]\((https?://[^\s)]+)\)|(https?://[^\s<>，。；]+)')
    def text(par,value):
        pos=0
        for m in pattern.finditer(value):
            if m.start()>pos:par.add_run(value[pos:m.start()])
            link(par,m[1] if m[1] else m[3],m[2] if m[2] else m[3]);pos=m.end()
        if pos<len(value):par.add_run(value[pos:])
    def para(value,style=None):
        x=doc.add_paragraph(style=style);text(x,value);return x
    def table(values):
        n=len(values[0]);t=doc.add_table(rows=0,cols=n);t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
        ratios={2:[.29,.71],3:[.25,.40,.35],4:[.34,.22,.22,.22],5:[.20]*5}[n]
        if n==3 and values[0][0]=='阶段':ratios=[.09,.43,.48] if '问题' in values[0][1] else [.12,.65,.23]
        if n==4 and values[0][0]=='检验项目与预算':ratios=[.22,.255,.255,.27]
        if n==3 and values[0][0]=='成员':ratios=[.10,.31,.59]
        keep_together=values[0][0] in {'预算／域','检验项目与预算','域','策略','成员','每域真标签预算'}
        for col,r in zip(t.columns,ratios):col.width=Mm(172*r)
        for index,values_row in enumerate(values):
            row=t.add_row();trpr=row._tr.get_or_add_trPr();trpr.append(node('cantSplit'))
            if index==0:trpr.append(node('tblHeader'))
            for cell,value,r in zip(row.cells,values_row,ratios):
                cell.width=Mm(172*r);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.TOP
                pr=cell._tc.get_or_add_tcPr();pr.append(node('shd',fill=navy if index==0 else ('EFF4F8' if index%2==0 else 'FFFFFF')))
                margins=node('tcMar')
                for side,w in [('top',75),('bottom',75),('left',85),('right',85)]:margins.append(node(side,w=w,type='dxa'))
                pr.append(margins)
                q=cell.paragraphs[0];q.paragraph_format.space_after=Pt(0);q.paragraph_format.line_spacing=Pt(15)
                q.paragraph_format.keep_with_next=(index==0 or (keep_together and index<len(values)-1))
                if index>0 and re.fullmatch(r'[+−\-\d.,%／/ ]+',value):q.alignment=WD_ALIGN_PARAGRAPH.RIGHT
                text(q,value)
                # Apply table font to regular runs and hyperlink runs equally.
                for rnode in q._p.findall('.//'+qn('w:r')):
                    rp=rnode.find(qn('w:rPr'))
                    if rp is None:rp=node('rPr');rnode.insert(0,rp)
                    rp.append(node('sz',val=19));rp.append(node('szCs',val=19))
                    if index==0:rp.append(node('color',val='FFFFFF'))
        doc.add_paragraph().paragraph_format.space_after=Pt(0)
        return t
    label=para('机器学习课程研究报告');label.paragraph_format.space_before=Pt(108)
    label.runs[0].font.color.rgb=RGBColor.from_string(blue)
    cover=para('有限标注下的跨域图像识别','Title');cover.paragraph_format.space_before=Pt(20)
    para('基于 Office-Home 的主动学习与低预算训练','Subtitle')
    x=para('第五组\n成员 A、B、C、D');x.paragraph_format.space_before=Pt(96)
    x.paragraph_format.line_spacing=Pt(24)
    doc.add_page_break();x=para('目录','Title');x.paragraph_format.space_before=Pt(0)
    field(doc.add_paragraph(),'TOC \\o "1-1" \\h \\z')
    lines=body.splitlines();i=0;chapters=[];table_count=1;image_count=0
    while i<len(lines):
        s=lines[i].strip()
        if not s:i+=1;continue
        if s.startswith('# '):
            chapters.append(s[2:]);q=para(s[2:],'Heading 1');idx=len(chapters)
            if s[2:].startswith(('摘要','绪论','附录 A','参考文献')):
                q.paragraph_format.page_break_before=True
                q.paragraph_format.space_before=Pt(0)
            start=node('bookmarkStart',id=idx,name=f'chapter{idx:02d}');end=node('bookmarkEnd',id=idx)
            q._p.insert(1,start);q._p.append(end);i+=1
        elif s.startswith('## '):para(s[3:],'Heading 2');i+=1
        elif s.startswith('|'):
            values=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                cells=[c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?',c) for c in cells):values.append(cells)
                i+=1
            table(values);table_count+=1
        elif s.startswith('!['):
            m=re.fullmatch(r'!\[(.*?)\]\((.*?)\)',s);path=(source.parent/m[2]).resolve()
            if not path.is_file():path=(repo/'reports/course_final'/m[2]).resolve()
            assert path.is_file(),path
            q=doc.add_paragraph();q.paragraph_format.keep_with_next=True;q.paragraph_format.line_spacing=1.0
            pic=q.add_run().add_picture(str(path),width=Mm(172));pic._inline.docPr.set('descr',m[1])
            para(m[1],'Caption');image_count+=1;i+=1
        elif s.startswith('```'):
            i+=1
            while i<len(lines) and not lines[i].strip().startswith('```'):
                q=para(lines[i],'Report Code');q.paragraph_format.keep_with_next=not lines[i+1].startswith('```')
                q._p.get_or_add_pPr().append(node('shd',fill='EFF4F8'));i+=1
            i+=1
        else:
            strings=[s];i+=1
            while i<len(lines) and lines[i].strip() and not lines[i].startswith(('#','|','!','```')):strings.append(lines[i].strip());i+=1
            value=' '.join(strings)
            is_caption=bool(re.match(r'表 [A-Z]?\d+　',value))
            is_reference=bool(re.match(r'\[R\d+\]',value))
            q=para(value,'Caption' if is_caption else 'Report Reference' if is_reference else 'Report Body')
            if is_caption:q.paragraph_format.keep_with_next=True
    doc.core_properties.title='有限标注下的跨域图像识别：研究报告'
    doc.core_properties.subject='全部 13 个阶段，与归档完整报告同源'
    doc.core_properties.author='第五组 A、B、C、D';doc.core_properties.last_modified_by='第五组'
    doc.styles['Caption'].paragraph_format.line_spacing=Pt(14)
    doc.settings.element.append(node('updateFields',val='true'))
    dest=a.out/'course_research_report.docx';doc.save(dest)
    print(json.dumps({'docx':str(dest),'chapters':len(chapters),'tables':table_count,'figures':image_count},ensure_ascii=False))


if __name__=='__main__':main()
