"""Verify narrative coverage, editable structure, refreshed TOC and PDF bounds."""
import argparse, hashlib, json, re, zipfile
from pathlib import Path
from lxml import etree
import pdfplumber
from pypdf import PdfReader

def main():
    ap=argparse.ArgumentParser();ap.add_argument('folder',type=Path);ap.add_argument('--pdf',default='course_research_report.pdf');a=ap.parse_args()
    root=a.folder;docx=root/'course_research_report.docx';pdf=root/a.pdf
    md=(root/'course_research_report.md').read_text(encoding='utf-8');body=md[md.index('# 摘要'):]
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    with zipfile.ZipFile(docx) as z:
        xml=etree.fromstring(z.read('word/document.xml'));rels=etree.fromstring(z.read('word/_rels/document.xml.rels'))
        styles=etree.fromstring(z.read('word/styles.xml'))
        text=''.join(xml.xpath('//w:t/text()',namespaces=ns))
        instr=''.join(xml.xpath('//w:instrText/text()',namespaces=ns))
        table_count=len(xml.xpath('//w:tbl',namespaces=ns));figures=len(xml.xpath('//*[local-name()="drawing"]'))
        links=[x.attrib['Target'] for x in rels if x.attrib.get('TargetMode')=='External']
        assert not any(re.fullmatch(r'word/(header|footer)\d+\.xml', name) for name in z.namelist())
        assert not xml.xpath('//w:headerReference|//w:footerReference',namespaces=ns)
        indent=styles.xpath('//w:style[@w:styleId="ReportBody"]/w:pPr/w:ind/@w:firstLineChars',namespaces=ns)
        assert indent==['200'],indent
        body_paras=xml.xpath('//w:p[w:pPr/w:pStyle/@w:val="ReportBody"]',namespaces=ns)
        assert len(body_paras)>100
        assert not any(p.xpath('w:pPr/w:ind|ancestor::w:tbl',namespaces=ns) for p in body_paras)
    norm=lambda s:re.sub(r'\s+','',s)
    flat=norm(text);blocks=[]
    for line in body.splitlines():
        line=line.strip()
        if not line or line.startswith('```'):continue
        if line.startswith('!['):line=re.match(r'!\[(.*?)\]',line)[1]
        elif line.startswith('#'):line=line.lstrip('# ')
        if line.startswith('|'):
            cells=[x.strip() for x in line.strip('|').split('|')]
            if all(re.fullmatch(r':?-+:?',x) for x in cells):continue
        else:cells=[line]
        for s in cells:
            s=re.sub(r'\[([^\]]+)\]\((.*?)\)',r'\1',s);blocks.append(s)
    missing=[s for s in blocks if norm(s) not in flat]
    assert not missing,missing[:3]
    assert table_count==17 and figures==8
    for label in ('数据划分、初始基线与渐进权重','模型微调与骨干对照','主动选样与对照分析','近邻传播与稳定性验证'):
        assert label in flat, label
    assert '答辩按四部分组织' not in flat
    assert 'TOC' in instr and not re.search(r'\bPAGE\b',instr) and len(links)>=24
    reader=PdfReader(pdf);pages=[p.extract_text() for p in reader.pages];full=norm(''.join(pages))
    tokens=['31.42','885','15,176','92.09','93.18','94.67','18/18','3.41','4.18','6.29','0.85','BADGE','96.58','96.42','3,472','1,560','5,409','4,889','7,321','869、851、462','检验项目与预算']
    for t in tokens:assert norm(t) in full,t
    for n in range(1,17):assert f'E{n:02}' in full
    headings=[x[2:] for x in body.splitlines() if x.startswith('# ')]
    assert len(headings)==13
    heading_pages=[]
    for title in headings:
        hits=[i+1 for i,t in enumerate(pages) if i>1 and re.search(r'\d{2}'+re.escape(norm(title)),norm(t))]
        assert hits,title
        heading_pages.append(min(hits))
    toc=norm(pages[1])
    for title,page in zip(headings,heading_pages):
        assert re.search(re.escape(norm(title))+r'\.*'+str(page),toc),(title,page)
    assert '第五组' in norm(pages[0])
    assert all(len(norm(t))>120 for t in pages[1:])
    for caption, keys in (
        ('表1主要发现及其比较条件', ('检验项目与预算', '18/18', '63.43%至94.85%')),
        ('表2本项目去重后的数据规模', ('3,849', '3,472', '3,401', '1,844')),
        ('表3冻结ResNet-18的初始选样对照', ('随机','20%覆盖探索','76.45%')),
        ('表7高预算与全量候选图', ('4,889', '7,321', '96.58%')),
    ):
        hits=[norm(t) for t in pages if caption in norm(t)]
        assert len(hits)==1 and all(key in hits[0] for key in keys), caption
    propagation_pages=[i+1 for i,t in enumerate(pages) if '表4So400m固定同一批标签的近邻传播对照' in norm(t)]
    assert len(propagation_pages)==1
    propagation_text=norm(pages[propagation_pages[0]-1])
    assert '130／三域' in propagation_text and '260／实拍图' in propagation_text
    overflow=[]
    with pdfplumber.open(pdf) as p:
        for i,page in enumerate(p.pages):
            for ch in page.chars:
                if ch['text'].strip() and (ch['x0']<0 or ch['x1']>page.width+1 or ch['top']<0 or ch['bottom']>page.height+1):overflow.append((i+1,ch['text']))
    assert not overflow,overflow[:10]
    result={'pages':len(pages),'chapters':len(headings),'sections':sum(x.startswith('## ') for x in body.splitlines()),'native_tables':table_count,'figures':figures,'external_links':len(links),'source_blocks_preserved':len(blocks),'heading_pages':dict(zip(headings,heading_pages)),'toc_pages_verified':True,'key_values_verified':tokens,'propagation_table_page':propagation_pages[0],'out_of_page_characters':0,'body_paragraphs_with_two_character_indent':len(body_paras),'has_headers_or_footers':False,'sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [docx,pdf,root/'course_research_report.md']}}
    (root/'research_report_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
