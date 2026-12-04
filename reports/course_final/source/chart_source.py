"""Keep each chart's own embedded workbook, source note, and numeric cache aligned."""
from pathlib import Path,PurePosixPath
from io import BytesIO
from zipfile import ZipFile,ZIP_DEFLATED
from xml.etree import ElementTree as E
import posixpath
from openpyxl import load_workbook
from openpyxl.styles import Font
from openpyxl.utils.cell import range_boundaries,get_column_letter
p=Path('draft/candidate.pptx')
with ZipFile(p) as z: files={n:z.read(n) for n in z.namelist()}
ns={'c':'http://schemas.openxmlformats.org/drawingml/2006/chart','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships','s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
charts=sorted(n for n in files if '/charts/chart' in n and n.endswith('.xml'))
for chart_name in charts:
    root=E.fromstring(files[chart_name]); ext=root.find('c:externalData',ns)
    assert ext is not None
    parent=str(PurePosixPath(chart_name).parent)
    rel_name=parent+'/_rels/'+PurePosixPath(chart_name).name+'.rels'
    rels=E.fromstring(files[rel_name]);rid=ext.attrib['{'+ns['r']+'}id']
    rel=next(x for x in rels if x.attrib['Id']==rid)
    book_path=posixpath.normpath(posixpath.join(parent,rel.attrib['Target'])).lstrip('/')
    book=load_workbook(BytesIO(files[book_path]))
    # The historical chart has three categories, the budget chart four.
    count=len(root.findall('.//c:ser',ns)[0].findall('c:val/c:numRef/c:numCache/c:pt',ns))
    source='docs/cumulative_accuracy_summary.md; accuracy (%), original split, Real and Clipart, 520 labels per domain.' if count==3 else 'studies/13_so400m_active/results/metrics.json; accuracy (%), 18 conditions equally weighted at each budget.'
    for sheet in book:
        sheet.cell(sheet.max_row+3,1,'Source: '+source)
        for row in sheet:
            for cell in row:
                if cell.value is not None:cell.font=Font(name='Microsoft YaHei',size=11)
    buf=BytesIO();book.save(buf);files[book_path]=buf.getvalue()
    with ZipFile(BytesIO(files[book_path])) as z: sheet=E.fromstring(z.read('xl/worksheets/sheet1.xml'))
    cells={c.attrib['r']:c.find('s:v',ns).text for c in sheet.findall('.//s:c',ns) if c.find('s:v',ns) is not None}
    for ref in root.findall('.//c:numRef',ns):
        formula=ref.find('c:f',ns).text.split('!')[-1].replace('$','')
        c1,r1,c2,r2=range_boundaries(formula)
        refs=[f'{get_column_letter(c)}{r}' for r in range(r1,r2+1) for c in range(c1,c2+1)]
        for point in ref.findall('c:numCache/c:pt',ns):point.find('c:v',ns).text=cells[refs[int(point.attrib['idx'])]]
    files[chart_name]=E.tostring(root,encoding='utf-8',xml_declaration=True)
with ZipFile(p,'w',ZIP_DEFLATED) as z:
    for n,b in files.items():z.writestr(n,b)
