"""Audit published numbers and native document objects using only the stdlib."""
from pathlib import Path
import csv, json, hashlib, re, statistics, zipfile, posixpath
import xml.etree.ElementTree as X
ROOT=Path(__file__).resolve().parents[2]
E=json.loads((ROOT/'deliverables/data/evidence.json').read_text(encoding='utf-8'))
D=json.loads((ROOT/'deliverables/data/detail_evidence.json').read_text(encoding='utf-8'))
NS={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
    'm':'http://schemas.openxmlformats.org/officeDocument/2006/math',
    'c':'http://schemas.openxmlformats.org/drawingml/2006/chart',
    'a':'http://schemas.openxmlformats.org/drawingml/2006/main',
    'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}


def need(condition,message):
    if not condition:raise ValueError(message)


def main():
    for evidence in [E,D]:
        for path,digest in evidence['source_sha256'].items():
            payload=(ROOT/path).read_bytes()
            if path in evidence.get('source_text_lf',[]):payload=payload.replace(b'\r\n',b'\n')
            need(hashlib.sha256(payload).hexdigest()==digest,'Source changed: '+path)
    raw=list(csv.DictReader((ROOT/'results/variational_ritz/per_case.csv').open(encoding='utf-8')))
    for row in D['case_summary']:
        source=[v for v in raw if v['case']==row['case'] and v['model']==row['model']]
        need(len(source)==row['seeds'],'Case replicate count')
        for key in E['keys']:
            need(abs(row[key]-100*statistics.mean(float(v[key]) for v in source))<1e-10,'Case summary mismatch')
    need(len(D['paired'])==24 and len(D['extensions'])==11 and len(D['sensitivity'])==8,'Detailed study scope')
    from report_content import pages
    for language in ['KO','EN']:
        with zipfile.ZipFile(ROOT/f'deliverables/reports/MAS560_Report_{language}.docx') as z:
            doc=X.fromstring(z.read('word/document.xml'));tables=doc.findall('.//w:tbl',NS)
            need(len(doc.findall('.//m:oMath',NS))==15,'Equation count')
            need(len(tables)==23,'Report table count')
            blocks=[b for page in pages(language) for b in page if b['type']=='table']
            need(len(blocks)==len(tables),'Table registry count')
            for tb,block in zip(tables,blocks):
                matrix=[[''.join(c.itertext()) for c in row.findall('w:tc',NS)] for row in tb.findall('w:tr',NS)]
                need(matrix==[[str(x) for x in row] for row in [block['headers']]+block['rows']],'Published table: '+block['caption'])
            need(not any(re.fullmatch(r'word/(header|footer)\d+.xml',n) for n in z.namelist()),'Running header/footer remains')
            for index,group in [(9,'fresh_ID'),(10,'fresh_OOD15')]:
                rows=tables[index].findall('w:tr',NS)[1:]
                for row,key in zip(rows,E['keys']):
                    values=[''.join(c.itertext()) for c in row.findall('w:tc',NS)]
                    for cell,model in zip(values[1:],E['models']):
                        v=E['groups'][group][model][key]
                        expected=f"{v['mean']:.3f}"+(f" ± {v['sd']:.3f}" if v['seeds']>1 else '')
                        need(cell==expected,f'{language} {group} {key} {model}: {cell}')
            for row,record in zip(tables[15].findall('w:tr',NS)[1:],E['point_example']['rows']):
                values=[''.join(c.itertext()) for c in row.findall('w:tc',NS)]
                need(values==[record['field']]+[f"{record[k]:.5f}" for k in ['FEM','B','D','difference']],'Point table')
            cases=list(csv.DictReader((ROOT/'results/variational_ritz/per_case.csv').open(encoding='utf-8')))
            case={m:next(r for r in cases if r['case']=='fresh_OOD15_000' and r['seed']=='7' and r['model']==m) for m in ['global_local','ritz']}
            for index,fields in [(13,['T','qx','qy','ux']),(14,['uy','sxx','syy','sxy'])]:
                rows=tables[index].findall('w:tr',NS)[1:]
                need(len(rows)==4,'Field case row count')
                for row,field in zip(rows,fields):
                    values=[''.join(c.itertext()) for c in row.findall('w:tc',NS)]
                    key='global_T' if field=='T' else 'global_'+field+'_sc'
                    need(values==[field]+[f"{100*float(case[m][key]):.3f}" for m in case],'Plotted-case values')
            need(doc.find('.//m:d/m:dPr/m:begChr',NS) is not None,'Native matrix delimiter missing')
        pdf=(ROOT/f'deliverables/reports/MAS560_Report_{language}.pdf').read_bytes()
        need(len(re.findall(rb'/Type\s*/Page(?!s)',pdf))==21,'PDF page count')
        tex=(ROOT/f'deliverables/reports/MAS560_Report_{language}.tex').read_text(encoding='utf-8')
        need(tex.count(r'\[')==15 and r'\pagestyle{empty}' in tex,'LaTeX manuscript')
        with zipfile.ZipFile(ROOT/f'deliverables/slides/MAS560_Conference_{language}.pptx') as z:
            names=z.namelist()
            need(len([n for n in names if re.fullmatch(r'ppt/slides/slide\d+.xml',n)])==21,'Slide count')
            need(len([n for n in names if re.fullmatch(r'ppt/(?:slides/)?charts/chart\d+.xml',n)])==9,'Chart count')
            need(len([n for n in names if '/embeddings/' in n and n.endswith('.xlsx')])==9,'Workbook count')
            need(len([n for n in names if re.fullmatch(r'ppt/notesSlides/notesSlide\d+.xml',n)])==21,'Notes count')
            for slide,expected_rows in [(17,[[f'{D["baseline"][phase][group][k]:.3f}' for group in ['ID','OOD15'] for phase in ['before','extended']] for k in E['keys']]),
                (19,[[f'{v[m][k]:.3f}' for k in ['global_q','global_s'] for m in ['B','D']] for v in D['extensions']]),
                (20,[[f'{v[k]:.3f}' for k in ['global_q','global_s','near_q','near_s']] for v in D['sensitivity']])]:
                xml=X.fromstring(z.read(f'ppt/slides/slide{slide}.xml'))
                rows=xml.findall('.//a:tbl/a:tr',NS)[1:]
                actual=[[''.join(t.text or '' for t in cell.findall('.//a:t',NS)) for cell in row.findall('a:tc',NS)[1:]] for row in rows]
                need(actual==expected_rows,'Detailed slide table mismatch: '+str(slide))
            maths=sum(len(X.fromstring(z.read(n)).findall('.//m:oMath',NS)) for n in names if re.fullmatch(r'ppt/slides/slide\d+.xml',n))
            need(maths==10,'Native slide equation count')
            def expected(slide):
                if slide==5:return [[E['abc'][g][m][k]['mean'] for k in ['global_q','global_u','global_s']] for g in ['new_ID','new_OOD15'] for m in ['high_local','global_local','conditioned']]
                if slide in [8,9]:return [[E['groups']['fresh_ID' if slide==8 else 'fresh_OOD15'][m][k]['mean'] for k in ['global_q','global_s','near_q','near_s']] for m in ['global_local','ritz']]
                if slide==12:return [[E['groups'][g][m][k]['mean'] for k in ['global_q','global_s','near_q']] for g in ['fresh_ID','fresh_OOD15'] for m in ['ritz','ritz_only']]
                if slide==13:return [[E['cost'][m][k] for k in ['setup_seconds','field_seconds']] for m in ['global_local','ritz','ritz_only']]
                history=json.loads((ROOT/'results/gpu_10x/training_history.json').read_text())
                import math
                return [[math.log10(statistics.median(history[k][i-100:i])) for i in range(100,len(history[k])+1,100)] for k in ['thermal_high','mech_high','thermal_basis','mech_basis']]
            for slide in [4,5,8,9,12,13]:
                xml=X.fromstring(z.read(f'ppt/slides/slide{slide}.xml'))
                rels=X.fromstring(z.read(f'ppt/slides/_rels/slide{slide}.xml.rels'))
                relmap={r.attrib['Id']:r.attrib['Target'] for r in rels}
                series=[]
                for chart in xml.findall('.//c:chart',NS):
                    target=relmap[chart.attrib['{'+NS['r']+'}id']]
                    name=target.lstrip('/') if target.startswith('/') else posixpath.normpath('ppt/slides/'+target)
                    cx=X.fromstring(z.read(name))
                    for ser in cx.findall('.//c:ser',NS):
                        val=ser.find('c:val',NS)
                        if val is None:val=ser.find('c:yVal',NS)
                        points=sorted(val.findall('.//c:pt',NS),key=lambda e:int(e.attrib['idx']))
                        series.append([float(p.find('c:v',NS).text) for p in points])
                exp=expected(slide);need(len(exp)==len(series),'Series count')
                for actual,want in zip(series,exp):
                    need(len(actual)==len(want),'Point count')
                    need(all(abs(a-b)<=5.1e-7 for a,b in zip(actual,want)),f'Chart mismatch slide {slide}')
            notes=json.loads((ROOT/'deliverables/data/speaker_scripts.json').read_text(encoding='utf-8'))
            for i,item in enumerate(notes,1):
                note=X.fromstring(z.read(f'ppt/notesSlides/notesSlide{i}.xml'))
                ns={'a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
                text=''.join(t.text or '' for t in note.findall('.//a:t',ns))
                for para in item[language].split('\n\n'):need(para in text,f'Speaker note missing {language} {i}')
        with zipfile.ZipFile(ROOT/f'deliverables/scripts/MAS560_Speaker_Script_{language}.docx') as z:
            text=''.join(X.fromstring(z.read('word/document.xml')).itertext())
            for item in notes:
                for para in item[language].split('\n\n'):need(para in text,'Manuscript passage missing')
            need(not any(re.fullmatch(r'word/(header|footer)\d+.xml',n) for n in z.namelist()),'Script header/footer remains')
        slide_pdf=(ROOT/f'deliverables/slides/MAS560_Conference_{language}.pdf').read_bytes()
        need(slide_pdf.startswith(b'%PDF-') and len(re.findall(rb'/Type\s*/Page(?!s)',slide_pdf))==21,'Slide PDF page count')
        script_pdf=(ROOT/f'deliverables/scripts/MAS560_Speaker_Script_{language}.pdf').read_bytes()
        need(len(re.findall(rb'/Type\s*/Page(?!s)',script_pdf))==21,'Script PDF page count')
        print(language,': 21 report pages; 23 tables; 21 manuscript pages; 21 slides with complete notes, 10 equations, 9 charts/workbooks; numerical audit passed')
    print('Source hashes preserved:',len(E['source_sha256']))


if __name__=='__main__':main()
