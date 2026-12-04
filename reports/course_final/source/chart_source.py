"""Set chart workbook typography and record the archived data source."""
from pathlib import Path
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
from openpyxl import load_workbook
from openpyxl.styles import Font
from xml.etree import ElementTree as ET
from openpyxl.utils.cell import range_boundaries, get_column_letter
p=Path('draft/candidate.pptx')
with ZipFile(p) as archive:
    files={name:archive.read(name) for name in archive.namelist()}
for name,raw in list(files.items()):
    if name.endswith('.xlsx'):
        book=load_workbook(BytesIO(raw))
        for sheet in book:
            sheet.cell(sheet.max_row+3,1,'Source: studies/13_so400m_active/results/metrics.json; equally weighted accuracy over 18 conditions.')
            for row in sheet:
                for cell in row:
                    if cell.value is not None:cell.font=Font(name='Microsoft YaHei',size=11)
        buff=BytesIO();book.save(buff);files[name]=buff.getvalue()
        with ZipFile(BytesIO(files[name])) as inner:
            xml=ET.fromstring(inner.read('xl/worksheets/sheet1.xml'))
            ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
            cells={c.attrib['r']:c.find('s:v',ns).text for c in xml.findall('.//s:c',ns) if c.find('s:v',ns) is not None}
        chart_ns={'c':'http://schemas.openxmlformats.org/drawingml/2006/chart'}
        for key in list(files):
            if key.endswith('.xml') and '/charts/chart' in key:
                chart=ET.fromstring(files[key])
                for ref in chart.findall('.//c:numRef',chart_ns):
                    formula=ref.find('c:f',chart_ns).text.split('!')[-1].replace('$','')
                    c1,r1,c2,r2=range_boundaries(formula)
                    refs=[f'{get_column_letter(c)}{r}' for r in range(r1,r2+1) for c in range(c1,c2+1)]
                    for pt in ref.findall('c:numCache/c:pt',chart_ns):
                        pt.find('c:v',chart_ns).text=cells[refs[int(pt.attrib['idx'])]]
                files[key]=ET.tostring(chart,encoding='utf-8',xml_declaration=True)
with ZipFile(p,'w',ZIP_DEFLATED) as archive:
    for name,raw in files.items():archive.writestr(name,raw)
