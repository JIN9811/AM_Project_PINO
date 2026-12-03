"""Build bilingual DOCX with editable OMML equations and SVG-backed figures."""
from pathlib import Path
import sys, os, zipfile, io
from copy import deepcopy
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'runs/publication/vendor'))
from latex2mathml.converter import convert
from lxml import etree
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from report_content import pages, TITLE

XSL=Path(os.environ.get('MML2OMML_XSL','C:/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL'))
TRANSFORM=etree.XSLT(etree.parse(str(XSL)))
OUT=ROOT/'deliverables/reports'


def set_font(style,name,size,bold=False):
    style.font.name=name;style.font.size=Pt(size);style.font.bold=bold;style.font.color.rgb=RGBColor(0,0,0)
    style.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),name)
    for attr in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
        style.element.get_or_add_rPr().rFonts.attrib.pop(qn('w:'+attr),None)


def shade(cell,color):
    tcpr=cell._tc.get_or_add_tcPr(); el=OxmlElement('w:shd');el.set(qn('w:fill'),color);tcpr.append(el)


def build(lang):
    doc=Document(); sec=doc.sections[0]
    sec.page_height=Cm(29.7);sec.page_width=Cm(21)
    sec.top_margin=Cm(1.75);sec.bottom_margin=Cm(1.7);sec.left_margin=Cm(1.9);sec.right_margin=Cm(1.9)
    sec.header_distance=Cm(.65);sec.footer_distance=Cm(.65)
    bodyfont='Batang' if lang=='KO' else 'Times New Roman'
    headfont='Malgun Gothic' if lang=='KO' else 'Arial'
    set_font(doc.styles['Normal'],bodyfont,10.5 if lang=='KO' else 11)
    for style in doc.styles:
        for border in list(style.element.iter(qn('w:pBdr'))):
            border.getparent().remove(border)
    norm=doc.styles['Normal'].paragraph_format
    norm.line_spacing=1.16;norm.space_after=Pt(5);norm.widow_control=True
    for name,size in [('Title',21),('Subtitle',10),('Heading 1',14),('Heading 2',11.5),('Caption',9)]:
        set_font(doc.styles[name],headfont,size,name in ['Title','Heading 1','Heading 2'])
        doc.styles[name].paragraph_format.space_after=Pt(7)
        doc.styles[name].paragraph_format.space_before=Pt(5 if name.startswith('Heading') else 0)
    # User requested no running headers or footers, including page numbers.
    svg_pairs=[]; source=[]; equation_count=0
    for page_i, blocks in enumerate(pages(lang)):
        if page_i: doc.add_page_break()
        for block in blocks:
            kind=block['type']
            if kind in ['p','ref','h','title','subtitle']:
                style={'p':'Normal','ref':'Normal','h':'Heading 1','title':'Title','subtitle':'Subtitle'}[kind]
                block['text']=block['text'].replace('표 7은 백분율','표 8은 백분율').replace('Table 7 reports dimensionless','Table 8 reports dimensionless')
                pp=doc.add_paragraph(block['text'],style=style)
                if kind=='ref':
                    pp.paragraph_format.space_after=Pt(7)
                    for run in pp.runs:run.font.size=Pt(9.5)
                if kind in ['h','title','subtitle']: pp.paragraph_format.keep_with_next=True
                else: pp.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
                prefix='# ' if kind=='title' else '## ' if kind=='h' else ''
                source += [prefix+block['text'],'']
            elif kind=='eq':
                equation_count+=1
                pp=doc.add_paragraph();pp.alignment=WD_ALIGN_PARAGRAPH.CENTER
                pp.paragraph_format.space_before=Pt(2);pp.paragraph_format.space_after=Pt(5)
                math=etree.fromstring(convert(block['latex']).encode())
                omml=TRANSFORM(math).getroot()
                if r'\begin{bmatrix}' in block['latex']:
                    matrix=omml.find('.//'+qn('m:m'))
                    if matrix is None: raise ValueError('Missing native OMML matrix')
                    fixed=OxmlElement('m:oMath'); rr=OxmlElement('m:r');tt=OxmlElement('m:t');tt.text='D = ';rr.append(tt);fixed.append(rr)
                    delimiter=OxmlElement('m:d');pr=OxmlElement('m:dPr')
                    for tag,val in [('begChr','['),('endChr',']'),('grow','1')]:
                        item=OxmlElement('m:'+tag);item.set(qn('m:val'),val);pr.append(item)
                    delimiter.append(pr);entry=OxmlElement('m:e');entry.append(deepcopy(matrix));delimiter.append(entry);fixed.append(delimiter);omml=fixed
                for rr in omml.findall('.//'+qn('m:r')):
                    pr=OxmlElement('w:rPr'); fonts=OxmlElement('w:rFonts')
                    fonts.set(qn('w:ascii'),'Cambria Math');fonts.set(qn('w:hAnsi'),'Cambria Math');pr.append(fonts)
                    sz=OxmlElement('w:sz');sz.set(qn('w:val'),'20');pr.append(sz);rr.insert(0,pr)
                pp._p.append(omml)
                source += ['$$',block['latex'],'$$','']
            elif kind=='fig':
                pp=doc.add_paragraph();pp.alignment=WD_ALIGN_PARAGRAPH.CENTER
                pp.paragraph_format.keep_with_next=True;pp.paragraph_format.space_after=Pt(2)
                shape=pp.add_run().add_picture(str(ROOT/'deliverables/figures'/f"{block['name']}.png"),width=Inches(block['width']))
                rid=shape._inline.graphic.graphicData.pic.blipFill.blip.get(qn('r:embed'))
                svg_pairs.append((rid,ROOT/'runs/publication/vector_previews'/f"{block['name']}.svg"))
                cap=doc.add_paragraph(block['caption'],style='Caption');cap.paragraph_format.keep_with_next=False
                source += [f"![{block['caption']}](../figures/{block['name']}.svg)",'']
            elif kind=='table':
                cap=doc.add_paragraph(block['caption'],style='Caption');cap.paragraph_format.keep_with_next=True
                tb=doc.add_table(rows=1,cols=len(block['headers']));tb.alignment=WD_TABLE_ALIGNMENT.CENTER;tb.autofit=False
                widths=block['widths'] or [6.3/len(block['headers'])]*len(block['headers'])
                for j,w in enumerate(widths): tb.columns[j].width=Inches(w)
                for i,values in enumerate([block['headers']]+block['rows']):
                    row=tb.rows[0] if i==0 else tb.add_row()
                    trpr=row._tr.get_or_add_trPr();nosplit=OxmlElement('w:cantSplit');trpr.append(nosplit)
                    if i==0:
                        repeat=OxmlElement('w:tblHeader');trpr.append(repeat)
                    for j,value in enumerate(values):
                        cell=row.cells[j];cell.width=Inches(widths[j]);cell.text=str(value)
                        cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                        tcpr=cell._tc.get_or_add_tcPr(); margins=OxmlElement('w:tcMar')
                        for side,val in [('top',55),('bottom',55),('left',75),('right',75)]:
                            el=OxmlElement('w:'+side);el.set(qn('w:w'),str(val));el.set(qn('w:type'),'dxa');margins.append(el)
                        tcpr.append(margins)
                        for pp in cell.paragraphs:
                            pp.paragraph_format.space_after=Pt(0);pp.paragraph_format.line_spacing=1.03
                            pp.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 else WD_ALIGN_PARAGRAPH.CENTER
                            for run in pp.runs:
                                run.font.name=headfont;run._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),headfont)
                                run.font.size=Pt(8.6 if len(values)>4 else 9);run.bold=i==0
                        if i==0:shade(cell,'F0F1F2')
                borders=OxmlElement('w:tblBorders')
                for side in ['top','left','bottom','right','insideH','insideV']:
                    el=OxmlElement('w:'+side);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'D8D8D8');borders.append(el)
                tb._tbl.tblPr.append(borders)
                doc.add_paragraph().paragraph_format.space_after=Pt(0)
                source += [block['caption'],'','| '+' | '.join(block['headers'])+' |','| '+' | '.join(['---']*len(block['headers']))+' |']
                source += ['| '+' | '.join(map(str,row))+' |' for row in block['rows']]+['']
    doc.core_properties.title=TITLE[lang]
    doc.core_properties.subject='MAS560 integrated project report'
    doc.core_properties.author='';doc.core_properties.last_modified_by=''
    path=OUT/f'MAS560_Report_{lang}.docx';doc.save(path)
    # Include SVG vectors alongside PNG fallbacks using standard Office SVG blips.
    with zipfile.ZipFile(path) as z:parts={name:z.read(name) for name in z.namelist()}
    nsrel='http://schemas.openxmlformats.org/package/2006/relationships'
    rels=etree.fromstring(parts['word/_rels/document.xml.rels'])
    xml=etree.fromstring(parts['word/document.xml'])
    for idx,(rid,svg) in enumerate(svg_pairs):
        newrid='rIdSvgPublication'+str(idx)
        el=etree.SubElement(rels,'{'+nsrel+'}Relationship');el.set('Id',newrid)
        el.set('Type','http://schemas.openxmlformats.org/officeDocument/2006/relationships/image')
        el.set('Target',f'media/publication{idx}.svg');parts[f'word/media/publication{idx}.svg']=svg.read_bytes()
        for blip in xml.findall('.//'+qn('a:blip')):
            if blip.get(qn('r:embed'))==rid:
                extlist=etree.SubElement(blip,qn('a:extLst'));ext=etree.SubElement(extlist,qn('a:ext'))
                ext.set('uri','{96DAC541-7B7A-43D3-8B79-37D633B846F1}')
                sb=etree.SubElement(ext,'{http://schemas.microsoft.com/office/drawing/2016/SVG/main}svgBlip')
                sb.set(qn('r:embed'),newrid)
    ct=etree.fromstring(parts['[Content_Types].xml'])
    el=etree.SubElement(ct,'{http://schemas.openxmlformats.org/package/2006/content-types}Default');el.set('Extension','svg');el.set('ContentType','image/svg+xml')
    parts['word/document.xml']=etree.tostring(xml,xml_declaration=True,encoding='UTF-8',standalone=True)
    parts['word/_rels/document.xml.rels']=etree.tostring(rels,xml_declaration=True,encoding='UTF-8',standalone=True)
    parts['[Content_Types].xml']=etree.tostring(ct,xml_declaration=True,encoding='UTF-8',standalone=True)
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in parts.items():z.writestr(name,data)
    (OUT/f'MAS560_Report_{lang}.md').write_text('\n'.join(source),encoding='utf-8')
    print(lang,'equations',equation_count,'figures',len(svg_pairs),'bytes',path.stat().st_size)


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    for language in ['KO','EN']:build(language)
