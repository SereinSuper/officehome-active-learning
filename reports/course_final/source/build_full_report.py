"""Build the complete course report from narrative and archived evidence (no training)."""
import argparse
import html
import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, PageBreak,
    Table, TableStyle, Image, KeepTogether,
)
from reportlab.platypus.tableofcontents import TableOfContents


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('repo', type=Path)
    ap.add_argument('--out', type=Path, default=Path('output'))
    ap.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/msyh.ttc'))
    ap.add_argument('--date', default='2026-12-05', help='Material revision date, not experiment date')
    args = ap.parse_args()
    repo = args.repo.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    def read(rel):
        return json.loads((repo / rel).read_text(encoding='utf-8'))

    rows = read('studies/13_so400m_active/results/metrics.json')
    assert len(rows) == 648
    ids = [(r['arm'], r['split'], r['domain'], r['seed'], r['budget']) for r in rows]
    assert len(ids) == len(set(ids)), 'Duplicate metric conditions'
    def get(arm, budget, domain=None, field='accuracy'):
        selected = [r for r in rows if r['arm'] == arm and r['budget'] == budget
                    and (domain is None or r['domain'] == domain)]
        assert len(selected) == (18 if domain is None else 6)
        return mean(r[field] for r in selected) * 100
    def wins(budget, domain=None):
        points = {}
        for r in rows:
            if r['budget'] == budget and (domain is None or r['domain'] == domain):
                points.setdefault((r['split'], r['domain'], r['seed']), {})[r['arm']] = r['accuracy']
        diffs = [x['propagation'] - x['fixed'] for x in points.values()]
        return '/'.join(str(sum(test(d) for d in diffs)) for test in
                        (lambda d: d > 1e-12, lambda d: abs(d) <= 1e-12, lambda d: d < -1e-12))
    tables = {}
    tables['propagation_table'] = [['预算／域', '固定标签', '加传播', '差值／点', '胜／平／负']]
    for b in (130, 260):
        for d, name in ((None, '三域'), ('Clipart', '剪贴画'), ('Art', '艺术图'), ('Real', '实拍图')):
            a, v = get('fixed', b, d), get('propagation', b, d)
            tables['propagation_table'].append([f'{b}／{name}', f'{a:.2f}%', f'{v:.2f}%', f'{v-a:+.2f}', wins(b, d)])
    tables['acquisition_table'] = [['预算／三域均值', '固定历史标签', '组合自主', '可靠性自主', '聚类＋可靠性']]
    for b in (130, 260):
        tables['acquisition_table'].append([str(b)] + [f'{get(a,b):.2f}%' for a in ('fixed', 'combined', 'reliable', 'cluster')])
    tables['endpoint_table'] = [['520 张方案', '三域准确率', '相对固定／点', '宏平均召回']]
    for a, n in [('fixed', '固定历史标签'), ('propagation', '近邻传播'), ('combined', '组合自主'), ('reliable', '可靠性自主'), ('cluster', '聚类首批＋可靠性')]:
        tables['endpoint_table'].append([n, f'{get(a,520):.2f}%', f'{get(a,520)-get("fixed",520):+.2f}', f'{get(a,520,field="macro_recall"):.2f}%'])
    counts = []
    for stage in sorted((repo / 'experiments').iterdir()):
        if (stage / 'provenance.json').exists():
            counts.append((stage.name[:2], read(str(stage.relative_to(repo) / 'provenance.json'))['expected_runs']))
    assert [c for _, c in counts] == [36,84,54,315,54,108]
    count09 = len(read('studies/09_backbone_active_learning/results/summary.json')['results']['trajectories'])
    count11 = len(read('studies/11_siglip_active_learning/results/summary.json')['results'])
    groups = Counter((r['arm'], r['split'], r['domain'], r['seed']) for r in rows if r['arm'] in ('combined','reliable','cluster'))
    assert len(groups) == 54 and set(groups.values()) == {8}
    counts += [('09', count09), ('11', count11), ('13', len(groups))]
    assert sum(c for _, c in counts) == 885
    names = ['ResNet 基线', 'ResNet 微调', '冻结 CLIP', '语义分歧与消融', 'CLIP LoRA', '可靠性与伪标签', 'CLIP 骨干闭环', 'SigLIP 2 闭环', 'So400m 自主查询']
    tables['workload_table'] = [['阶段', '正式闭环工作', '完整轨迹数']] + [[s,n,str(c)] for (s,c),n in zip(counts,names)] + [['合计','上述归档轨迹','885']]
    evidence = [
        ('E01','阶段 01','experiments/01_baseline/archive_notes/report.md'),
        ('E02','阶段 02','experiments/02_resnet_finetuning/archive_notes/report.md'),
        ('E03','阶段 03','experiments/03_frozen_clip/archive_notes/report.md'),
        ('E04','阶段 04','experiments/04_semantic_exploration/archive_notes/report.md'),
        ('E05','阶段 05','experiments/05_lora_active_learning/archive_notes/report.md'),
        ('E06','阶段 06','experiments/06_reliable_active_learning/RESULTS.md'),
        ('E07','阶段 07','studies/07_training_capacity/results/report/report.md'),
        ('E08','阶段 08','studies/08_clip_backbone/results/REPORT.md'),
        ('E09','阶段 09','studies/09_backbone_active_learning/results/REPORT.md'),
        ('E10','阶段 10','studies/10_siglip_domain_weights/results/REPORT.md'),
        ('E11','阶段 11','studies/11_siglip_active_learning/results/REPORT.md'),
        ('E12','阶段 12','studies/12_siglip_followups/results/REPORT.md'),
        ('E13','阶段 13','studies/13_so400m_active/results/REPORT.md'),
        ('E14','累计贡献','docs/cumulative_accuracy_summary.md'),
        ('E15','独立环境复现','docs/clean_environment_validation.md'),
    ]
    root_url = 'https://github.com/SereinSuper/officehome-active-learning/blob/main/'
    tables['evidence_table'] = [['编号／内容','仓库内证据路径（点击访问）']]
    for key, name, rel in evidence:
        assert (repo / rel).is_file(), rel
        tables['evidence_table'].append([f'{key}／{name}', f'[{rel}]({root_url}{rel})'])
    content = Path(__file__).with_name('full_report_content.md').read_text(encoding='utf-8')
    for k, values in tables.items():
        md = '\n'.join(['| ' + ' | '.join(row) + ' |' for row in values[:1]] +
                       ['| ' + ' | '.join(['---'] * len(values[0])) + ' |'] +
                       ['| ' + ' | '.join(row) + ' |' for row in values[1:]])
        content = content.replace('{{'+k+'}}', md)
    assert '{{' not in content
    for token in ('31.42', '885', '13 个阶段', '92.09', '93.18', '94.67'):
        assert token in content, token
    title = '有限标注下的跨域图像识别'
    subtitle = '从 ResNet-18 到 SigLIP 2 So400m 的完整迭代研究'
    md_content = re.sub(r'(!\[[^\]]*\]\()([^)]*)(\))', lambda m: m[1]+'../../'+m[2]+m[3], content)
    (out / 'course_report_full.md').write_text(f'# {title}\n\n{subtitle}\n\n第五组 · A、B、C、D · 材料更新 {args.date}\n\n'+md_content, encoding='utf-8')

    pdfmetrics.registerFont(TTFont('ReportCJK', str(args.font), subfontIndex=0))
    navy, blue, ink, light = map(colors.HexColor, ['#16324f','#2479a6','#283748','#eff4f8'])
    base = ParagraphStyle('Body', fontName='ReportCJK', fontSize=10.1, leading=16.3, spaceAfter=9,
                          wordWrap='CJK', textColor=ink, allowWidows=0, allowOrphans=0)
    h1 = ParagraphStyle('Chapter', parent=base, fontSize=18, leading=25, textColor=navy, spaceAfter=16, keepWithNext=True)
    h2 = ParagraphStyle('Section', parent=base, fontSize=12.2, leading=19, textColor=blue, spaceBefore=8, spaceAfter=7, keepWithNext=True)
    small = ParagraphStyle('Small', parent=base, fontSize=8.6, leading=13, spaceAfter=4)
    cell = ParagraphStyle('Cell', parent=small, fontSize=9.1, leading=14, spaceAfter=0)
    code = ParagraphStyle('Code', parent=small, fontSize=8.3, leading=13, spaceAfter=5, backColor=light, borderPadding=7)
    caption = ParagraphStyle('Caption', parent=small, textColor=blue, alignment=TA_CENTER, spaceAfter=12)
    def markup(s):
        # Source has no raw HTML; only safe Markdown links are accepted.
        escaped = html.escape(s)
        escaped = re.sub(r'\[([^\]]+)\]\((https?://[^\s)]+)\)', r'<link href="\2" color="#2479a6">\1</link>', escaped)
        # Link raw bibliography URLs; trim Chinese sentence punctuation beforehand.
        escaped = re.sub(r'(?<!["\w])(https?://[^\s<>"，。；]+)(?![^<]*</link>)', r'<link href="\1" color="#2479a6">\1</link>', escaped)
        return escaped
    def p(text, style=base):
        return Paragraph(markup(text), style)
    width = A4[0] - 92
    def make_table(values):
        n = len(values[0])
        if n == 2: widths = [width*.29, width*.71]
        elif n == 3: widths = [width*.20, width*.48, width*.32]
        elif n == 4: widths = [width*.34, width*.22, width*.22, width*.22]
        else: widths = [width/n]*n
        # Dataset has five narrow, approximately equal columns.
        header_cell = ParagraphStyle('HeaderCell',parent=cell,textColor=colors.white)
        result = Table([[p(v,header_cell if index == 0 else cell) for v in row] for index,row in enumerate(values)], colWidths=widths, repeatRows=1, hAlign='LEFT', spaceAfter=12)
        result.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),navy),('TEXTCOLOR',(0,0),(-1,0),colors.white),
            ('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),8),
            ('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),7),
            ('BOTTOMPADDING',(0,0),(-1,-1),7),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,light]),
            ('LINEBELOW',(0,0),(-1,0),.6,navy),('LINEBELOW',(0,-1),(-1,-1),.6,colors.HexColor('#c2d0dc')),
        ]))
        return result
    class ReportDoc(BaseDocTemplate):
        def beforeDocument(self): self.section_pages=[]
        def afterFlowable(self, f):
            if isinstance(f, Paragraph) and f.style.name == 'Chapter':
                text = f.getPlainText(); key = f'chapter-{len(self.section_pages)+1}'
                self.canv.bookmarkPage(key); self.canv.addOutlineEntry(text,key,0)
                self.notify('TOCEntry',(0,text,self.page,key)); self.section_pages.append({'title':text,'page':self.page})
    def chrome(c, doc):
        if doc.page == 1: return
        c.saveState()
        c.setStrokeColor(colors.HexColor('#d5e0e9')); c.setLineWidth(.5); c.line(46, A4[1]-34, A4[0]-46, A4[1]-34)
        c.setFont('ReportCJK',8); c.setFillColor(blue)
        c.drawString(46,A4[1]-25,'第五组  /  Office-Home 完整迭代报告')
        c.setFillColor(colors.HexColor('#64778a')); c.drawString(46,24,'实验归档与方法边界  ·  '+args.date)
        c.drawRightString(A4[0]-46,24,str(doc.page))
        c.restoreState()
    def cover(c, doc):
        if doc.page != 1: return
        c.setFillColor(navy); c.rect(0, A4[1]-260, A4[0],260,fill=1,stroke=0)
        c.setFillColor(blue); c.rect(46,A4[1]-291,65,5,fill=1,stroke=0)
    doc=ReportDoc(str(out/'course_report_full.pdf'),pagesize=A4,leftMargin=46,rightMargin=46,
                  topMargin=51,bottomMargin=45,title=title+'：完整迭代报告',author='第五组 A、B、C、D',allowSplitting=1)
    frame=Frame(doc.leftMargin,doc.bottomMargin,width,doc.height,id='normal',leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)
    doc.addPageTemplates(PageTemplate(id='all',frames=frame,onPage=chrome,onPageEnd=cover))
    # Cover paint must be behind the text, so use an onPage wrapper.
    doc.pageTemplates[0].onPage=lambda c,d: (cover(c,d),chrome(c,d))
    doc.pageTemplates[0].onPageEnd=lambda c,d:None
    cover_title=ParagraphStyle('CoverTitle',parent=base,fontSize=29,leading=42,textColor=colors.white,spaceAfter=20)
    cover_sub=ParagraphStyle('CoverSub',parent=base,fontSize=14,leading=23,textColor=colors.HexColor('#c8e4f4'))
    story=[Spacer(1,45),p(title,cover_title),p(subtitle,cover_sub),Spacer(1,127),p('第五组 · 成员 A、B、C、D',h2),
           p('完整研究报告 · 材料更新 '+args.date),Spacer(1,15),
           p('13 个阶段：基线 → 微调 → 语义探索 → 可靠性 → 强表示 → 低预算权重与传播',h2),
           p('研究问题：已有商品图标签时，怎样用少量目标域标签提高实拍图、剪贴画和艺术图识别？'),
           Spacer(1,10),make_table([['证据重点','主要结果与边界'],['历史累计提升','原划分两域、每域 520 张：63.43% → 94.85%，+31.42 点；属于跨版本系统变化'],['最新低预算消融','So400m 固定标签，130 张：92.09% → 93.18%；18/18 配对提高'],['完整过程','885 条正式轨迹；保留未稳定胜出的策略、筛选失败与复现问题']]),
           p('本报告由既有实验归档扩写；没有新增训练。AI 协助情况及建议分工见正文。',small),PageBreak()]
    story += [p('目录',ParagraphStyle('ContentsTitle',parent=h1)),p('页码对应 PDF 实际页；各章可在 PDF 书签中跳转。',small)]
    toc=TableOfContents(); toc.levelStyles=[ParagraphStyle('TOC',parent=base,fontSize=9.4,leading=19.5,spaceBefore=0,spaceAfter=0,leftIndent=0,firstLineIndent=0,rightIndent=23,wordWrap=None)]
    toc.tableStyle=TableStyle([('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0)])
    toc.dotsMinLevel=1
    story += [toc]
    lines=content.splitlines(); i=0; chapter=0
    while i<len(lines):
        line=lines[i].strip()
        if not line: i+=1;continue
        if line.startswith('# '):
            chapter+=1;story.extend([PageBreak(),p(f'{chapter:02d}  '+line[2:],h1)]);i+=1
        elif line.startswith('## '): story.append(p(line[3:],h2));i+=1
        elif line.startswith('|'):
            values=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                fields=[v.strip() for v in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?',v) for v in fields): values.append(fields)
                i+=1
            story.append(make_table(values))
        elif line.startswith('```'):
            i+=1; snippets=[]
            while i<len(lines) and not lines[i].strip().startswith('```'):
                snippets.append(lines[i]);i+=1
            i+=1
            story.append(Paragraph('<br/>'.join(html.escape(s) for s in snippets),code))
        elif line.startswith('!['):
            match=re.fullmatch(r'!\[(.*?)\]\((.*?)\)',line); assert match,line
            path=repo/match[2]; assert path.is_file(),path
            im=Image(str(path)); scale=min(width/im.imageWidth,290/im.imageHeight)
            im.drawWidth=im.imageWidth*scale;im.drawHeight=im.imageHeight*scale
            story.append(KeepTogether([im,p(match[1],caption)]));i+=1
        else:
            paragraph=[line];i+=1
            while i<len(lines) and lines[i].strip() and not lines[i].startswith(('#','|','!','```')):
                paragraph.append(lines[i].strip());i+=1
            story.append(p(' '.join(paragraph)))
    doc.multiBuild(story)
    manifest={'title':title,'material_date':args.date,'chapters':doc.section_pages,'pages':doc.page,'formal_trajectories':885,
              'stage13_metric_points':len(rows),'tables_from_archived_metrics':list(tables),
              'source_repo_commit':'b012bcfd22b9c179eb3b499321ac3deaf83cb048','new_training':False}
    (out/'full_report_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'pdf':str(out/'course_report_full.pdf'),'pages':doc.page,'chapters':chapter,'characters':len(content)},ensure_ascii=False))


if __name__ == '__main__':
    main()
