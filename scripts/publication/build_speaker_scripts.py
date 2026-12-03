"""Create bilingual detailed speaker manuscripts and a shared notes registry."""
from pathlib import Path
import json
from docx import Document
from docx.shared import Cm,Pt
from docx.oxml.ns import qn
from speaker_content import SCRIPTS
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'deliverables/scripts'
TITLES={
 'KO':['연구 목적','문제 정의와 여덟 개 출력','PINO 구조와 학습','학습 이력의 해석','전역 보정','변분 보정','비교 기준과 평가 지표','학습 범위 내 결과','물성비 외삽','전장 비교','직접 차이','신경망 없는 대조군','비용과 계면 전달','결론','여덟 개 성분','설정과 FEM 민감도','참고문헌과 재현'],
 'EN':['Study objectives','Problem and eight outputs','PINO architecture and training','Interpreting training histories','Global correction','Variational correction','Evaluation protocol and metric','In-range results','Material extrapolation','Field comparison','Signed differences','No-neural control','Cost and interface transfer','Conclusions','Eight components','Settings and FEM sensitivity','References and reproducibility']}

def main():
 TITLES['KO'][16:16]=['학습 연장 전후의 검증','새 입력 24개의 대응 비교','위치·반지름·물성의 확장','변분 공간의 민감도']
 TITLES['EN'][16:16]=['Evidence from extended training','Paired comparison on 24 fresh inputs','Position, radius, and material extensions','Sensitivity of the variational space']
 OUT.mkdir(parents=True,exist_ok=True)
 for lang in ['KO','EN']:
  ko=lang=='KO';doc=Document();sec=doc.sections[0]
  sec.page_width=Cm(21);sec.page_height=Cm(29.7)
  sec.top_margin=Cm(1.8);sec.bottom_margin=Cm(1.8);sec.left_margin=Cm(2);sec.right_margin=Cm(2)
  for name,size in [('Normal',11),('Title',20),('Heading 1',15),('Subtitle',10)]:
   st=doc.styles[name];st.font.name='Malgun Gothic' if ko else 'Arial';st.font.size=Pt(size)
   st.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Malgun Gothic' if ko else 'Arial')
  doc.styles['Normal'].paragraph_format.line_spacing=1.15
  doc.styles['Normal'].paragraph_format.space_after=Pt(9)
  for i,item in enumerate(SCRIPTS):
   if i:doc.add_page_break()
   doc.add_heading(f"{i+1:02d}  {TITLES[lang][i]}",0 if not i else 1)
   minutes=item['seconds']/60
   label=(f"발표 원고 · 권장 설명 시간 약 {minutes:.1f}분" if ko else f"Speaker manuscript · suggested time {minutes:.1f} min")
   if i>=14:label+= ' · 보충 설명' if ko else ' · supplementary'
   doc.add_paragraph(label,'Subtitle')
   if not i:
    doc.add_paragraph('기계공학 비전공자를 위한 원고. 대괄호는 화면 지시 또는 연결 안내이며 그대로 읽지 않아도 됩니다. 본 발표 1–14장은 질문과 그림 설명을 포함하여 약 25–27분을 기준으로 합니다.' if ko else 'Manuscript for an audience without a mechanical-engineering background. Brackets indicate pointing or transition cues. Main slides 1–14 allow approximately 25–27 minutes including pauses and explanation of figures.')
   for para in item[lang].split('\n\n'):doc.add_paragraph(para)
  doc.core_properties.title='MAS560 '+('발표 원고' if ko else 'Speaker manuscript')
  doc.core_properties.author='';doc.core_properties.last_modified_by=''
  doc.save(OUT/f'MAS560_Speaker_Script_{lang}.docx')
 (ROOT/'deliverables/data/speaker_scripts.json').write_text(json.dumps(SCRIPTS,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
 print('Created KO/EN speaker manuscripts and 21-slide notes registry')

if __name__=='__main__':main()
