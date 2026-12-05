"""Check generated report structure, text, links and page bounds; rendering is separate."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import pdfplumber
from pypdf import PdfReader

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('output',type=Path)
a=p.parse_args(); out=a.output
path=out/'course_report_full.pdf'
manifest=json.loads((out/'full_report_manifest.json').read_text(encoding='utf-8'))
reader=PdfReader(path)
assert len(reader.pages)==manifest['pages']
assert len(manifest['chapters'])==27
texts=[page.extract_text() for page in reader.pages]
joined='\n'.join(texts)
assert '\ufffd' not in joined and '{{' not in joined
for n in range(1,14):
    assert f'阶段 {n:02d}' in joined
for word in ['31.42','885','92.09%','93.18%','94.67%','18/0/0','15/1/2','3.41','543','4,887']:
    assert word in joined,word
outline=[x for x in reader.outline if not isinstance(x,list)]
assert len(outline)==27
for chapter,dest in zip(manifest['chapters'],outline):
    assert reader.get_destination_page_number(dest)+1==chapter['page']
    page_text=texts[chapter['page']-1]
    normalize=lambda x:re.sub(r'\s+','',x)
    assert normalize(chapter['title']) in normalize(page_text)
links=[]
for page in reader.pages:
    for ann in page.get('/Annots',[]):
        item=ann.get_object()
        action=item.get('/A',{})
        if action.get('/URI'):links.append(str(action['/URI']))
assert any('1906.03671' in u for u in links)
assert len([u for u in links if 'github.com/SereinSuper/' in u])>=15
with pdfplumber.open(path) as pdf:
    for index,page in enumerate(pdf.pages):
        assert len(page.chars)>100,('Sparse or blank page',index+1)
        invalid=[c for c in page.chars if c['x0'] < -1 or c['x1'] > page.width+1 or c['top'] < -1 or c['bottom'] > page.height+1]
        assert not invalid,('Text outside page',index+1)
result={'pdf_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'pages':len(reader.pages),
        'chapter_bookmarks':len(outline),'page_text_characters':[len(x) for x in texts],
        'external_link_annotations':len(links),'all_13_stages_present':True,'key_metrics_present':True,
        'bookmarks_match_manifest':True,'text_within_page_bounds':True,
        'visual_review':'Separate requirement: render every page and inspect layout before publishing. Not inferred by this script.'}
(out/'full_report_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k not in ('page_text_characters','visual_review')},ensure_ascii=False))
