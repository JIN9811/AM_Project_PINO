"""Export editable XeLaTeX manuscripts from the same bilingual content."""
from pathlib import Path
from report_content import pages
ROOT=Path(__file__).resolve().parents[2]

def esc(s):
    d={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
    return ''.join(d.get(c,c) for c in str(s))

def main():
    for lang in ['KO','EN']:
        out=[r'% Compile with XeLaTeX from this directory.',r'\documentclass[11pt,a4paper]{article}',
          r'\usepackage[margin=19mm]{geometry}',r'\usepackage{fontspec,amsmath,amssymb,graphicx,tabularx,booktabs,xcolor,array}',
          r'\setmainfont{Batang}' if lang=='KO' else r'\setmainfont{Times New Roman}',
          r'\setsansfont{Malgun Gothic}' if lang=='KO' else r'\setsansfont{Arial}',
          r'\pagestyle{empty}',r'\setlength{\parindent}{0pt}',r'\setlength{\parskip}{6pt}',
          r'\setlength{\tabcolsep}{3pt}',r'\begin{document}']
        for i,blocks in enumerate(pages(lang)):
            if i:out.append(r'\newpage')
            for b in blocks:
                kind=b['type']
                if kind in ['p','ref','title','subtitle','h']:
                    text=esc(b['text'].replace('표 7은 백분율','표 8은 백분율').replace('Table 7 reports dimensionless','Table 8 reports dimensionless'))
                    if kind=='title':out.append(r'{\sffamily\Large\bfseries '+text.replace('\n',r'\\')+r'\par}')
                    elif kind=='h':out.append(r'\section*{'+text+'}')
                    elif kind=='subtitle':out.append(r'{\sffamily\small '+text+r'\par}')
                    elif kind=='ref':out.append(r'{\small '+text+r'\par}')
                    else:out.append(text+r'\par')
                elif kind=='eq':out.extend([r'\[',b['latex'],r'\]'])
                elif kind=='fig':out.extend([r'\begin{center}',r'\includegraphics[width='+str(b['width'])+r'in]{../figures/'+b['name']+r'.png}',r'\end{center}',r'{\sffamily\small '+esc(b['caption'])+r'\par}'])
                elif kind=='table':
                    out.extend([r'{\sffamily\small '+esc(b['caption'])+r'\par}',r'{\small',r'\begin{tabularx}{\linewidth}{@{}l'+('X'*(len(b['headers'])-1))+r'@{}}',r'\toprule'])
                    out.append(' & '.join(esc(v) for v in b['headers'])+r'\\\midrule')
                    out.extend(' & '.join(esc(v) for v in row)+r'\\' for row in b['rows'])
                    out.extend([r'\bottomrule',r'\end{tabularx}',r'}'])
        out.append(r'\end{document}')
        (ROOT/f'deliverables/reports/MAS560_Report_{lang}.tex').write_text('\n'.join(out),encoding='utf-8')
    print('Exported KO/EN XeLaTeX sources')

if __name__=='__main__':main()
