"""Insert LaTeX-derived native Office Math into Artifact Tool PPTX text boxes."""
import sys, json, zipfile
from pathlib import Path
from lxml import etree as X
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'runs/publication/vendor'))
from latex2mathml.converter import convert
import os
TRANSFORM=X.XSLT(X.parse(os.environ.get('MML2OMML_XSL','C:/Program Files/Microsoft Office/root/Office16/MML2OMML.XSL')))
NS={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main',
    'a14':'http://schemas.microsoft.com/office/drawing/2010/main','m':'http://schemas.openxmlformats.org/officeDocument/2006/math','w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
for k,v in NS.items():X.register_namespace(k,v)
def tag(k):prefix,name=k.split(':');return '{'+NS[prefix]+'}'+name

def main():
    source,registry,output=map(Path,sys.argv[1:4])
    with zipfile.ZipFile(source) as z:parts={k:z.read(k) for k in z.namelist()}
    entries=json.loads(registry.read_text(encoding='utf-8'))
    slides={}
    for e in entries:
        key=f"ppt/slides/slide{e['slide']}.xml"
        xml=slides.setdefault(key,X.fromstring(parts[key]))
        shape=next(s for s in xml.findall('.//p:sp',NS) if s.find('p:nvSpPr/p:cNvPr',NS).get('name')==e['name'])
        body=shape.find('p:txBody',NS)
        for pp in list(body.findall('a:p',NS)):body.remove(pp)
        paragraph=X.SubElement(body,tag('a:p'));pr=X.SubElement(paragraph,tag('a:pPr'));pr.set('algn','l')
        mathwrap=X.SubElement(paragraph,tag('a14:m'));para=X.SubElement(mathwrap,tag('m:oMathPara'))
        ppr=X.SubElement(para,tag('m:oMathParaPr'));jc=X.SubElement(ppr,tag('m:jc'));jc.set(tag('m:val'),'left')
        omml=TRANSFORM(X.fromstring(convert(e['latex']).encode())).getroot()
        for r in omml.findall('.//m:r',NS):
            for old in list(r.findall('w:rPr',NS)):r.remove(old)
            rp=X.Element(tag('a:rPr'));rp.set('sz',str(round(e['size']*100)))
            solid=X.SubElement(rp,tag('a:solidFill'));rgb=X.SubElement(solid,tag('a:srgbClr'));rgb.set('val',e['color'].lstrip('#'))
            for family in ['latin','ea','cs']:
                f=X.SubElement(rp,tag('a:'+family));f.set('typeface','Cambria Math')
            r.insert(0,rp)
        para.append(omml)
        end=X.SubElement(paragraph,tag('a:endParaRPr'));end.set('sz',str(round(e['size']*100)))
    for key,xml in slides.items():parts[key]=X.tostring(xml,xml_declaration=True,encoding='utf-8',standalone=True)
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for key,data in parts.items():z.writestr(key,data)
    print('Inserted',len(entries),'LaTeX equations')

if __name__=='__main__':main()
