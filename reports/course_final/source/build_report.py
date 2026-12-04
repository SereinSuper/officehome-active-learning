"""Build the course PDF and deck inputs from the archived study metrics."""
import argparse, json, os
from pathlib import Path
from statistics import mean
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4

parser=argparse.ArgumentParser()
parser.add_argument('repo',type=Path)
parser.add_argument('--out',type=Path,default=Path('output'))
args=parser.parse_args(); repo=args.repo; out=args.out; out.mkdir(parents=True,exist_ok=True)
content=json.loads(Path(__file__).with_name('content.json').read_text(encoding='utf-8'))
rows=json.loads((repo/'studies/13_so400m_active/results/metrics.json').read_text())
def metric(arm,budget,domain='All'):
    return 100*mean(r['accuracy'] for r in rows if r['arm']==arm and r['budget']==budget and (domain=='All' or r['domain']==domain))
def f(x):return f'{x:.2f}%'
tables={
 'summary':[['重点预算','固定原标注','加入近邻传播','变化（百分点）']]+[[str(b),f(metric('fixed',b)),f(metric('propagation',b)),f'{metric("propagation",b)-metric("fixed",b):+.2f}'] for b in (130,260)],
 'split':[['域','训练池 / 源域训练','测试 / 源域保留'],['Product','3,849','428'],['Real','3,472','869'],['Clipart','3,401','851'],['Art','1,844','462']],
 'backbone':[['同标签预算','Base 三域','So400m 三域','变化（百分点）'],['260','91.76%','94.21%','+2.44'],['520','93.53%','95.66%','+2.12']],
 'acquisition':[['方案','首批','后续查询依据'],['固定原标注','历史随机首批','Base 历史可靠性轨迹'],['组合选样','相同随机首批','So400m 熵＋覆盖'],['可靠性选样','相同随机首批','So400m 与教师的分歧'],['聚类首批','65 簇中心代表','后续沿用可靠性']],
 'propagation':[['参数','取值'],['邻居数 / 图距离','15 / 余弦距离'],['传播 / 教师比例','0.85 / 0.15'],['迭代步数 / 置信度门槛','20 / 0.8'],['每类伪标签上限','16'],['目标总权重内人工 / 伪标签','80% / 20%']],
 'endpoint':[['520 张方案','三域平均准确率']]+[[n,f(metric(a,520))] for a,n in [('fixed','固定原标注'),('propagation','近邻传播'),('combined','组合选样'),('reliable','可靠性选样'),('cluster','聚类首批＋可靠性')]],
 'team':[['成员','建议负责与复核范围（实际贡献待确认）'],['A','数据、划分、标签隔离与缓存'],['B','基线、骨干对照、微调与域权重'],['C','主动选样、教师可靠性与近邻传播'],['D','指标复算、复现检查、报告与答辩整合']]
}
pdfmetrics.registerFont(TTFont('YaHei',r'C:\Windows\Fonts\msyh.ttc',subfontIndex=0))
body=ParagraphStyle('body',fontName='YaHei',fontSize=10.5,leading=17,spaceAfter=11,wordWrap='CJK',textColor=HexColor('#263447'))
heading=ParagraphStyle('heading',parent=body,fontSize=22,leading=29,spaceAfter=20,textColor=HexColor('#142e4e'))
small=ParagraphStyle('small',parent=body,fontSize=9,leading=14,spaceAfter=5)
def para(s,style=body):return Paragraph(s.replace('&','&amp;').replace('<','&lt;'),style)
def table(values):
    n=len(values[0]); widths=([100,415] if n==2 else [515/n]*n)
    t=Table([[para(str(c),small) for c in row] for row in values],colWidths=widths,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),HexColor('#e4edf4')),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),1,HexColor('#60758a')),('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),('ROWBACKGROUNDS',(0,1),(-1,-1),[white,HexColor('#f5f7fa')])]))
    return t
def footer(c,doc):
    c.setFont('YaHei',8);c.setFillColor(HexColor('#526378'));c.drawString(40,24,'第五组  /  Office-Home  /  2026 FALL');c.drawRightString(555,24,str(doc.page))
story=[]
for i,p in enumerate(content['pages']):
    if i:story.append(PageBreak())
    story.append(para(f'{i+1}  {p["title"]}',heading))
    for text in p['paragraphs']:story.append(para(text,small if i==7 else body))
    if 'table' in p:story.extend([Spacer(1,8),table(tables[p['table']])])
    if 'image' in p:story.append(Image(str(repo/p['image']),width=515,height=172))
doc=SimpleDocTemplate(str(out/'course_report.pdf'),pagesize=A4,rightMargin=40,leftMargin=40,topMargin=40,bottomMargin=40,title=content['title'],author='Group 5')
doc.build(story,onFirstPage=footer,onLaterPages=footer)
Path(out/'deck_data.json').write_text(json.dumps(dict(content=content,tables=tables,rows=rows),ensure_ascii=False,indent=2),encoding='utf-8')
md=['# '+content['title'],'','第五组 · 成员 A、B、C、D','']
for p in content['pages']:
    md+=['## '+p['title'],'',*sum(([s,''] for s in p['paragraphs']),[])]
    if 'table' in p:
        values=tables[p['table']];md+=['| '+' | '.join(values[0])+' |','|'+'---|'*len(values[0])]+['| '+' | '.join(map(str,r))+' |' for r in values[1:]]+['']
Path(out/'course_report.md').write_text('\n'.join(md),encoding='utf-8')
print(out/'course_report.pdf')
