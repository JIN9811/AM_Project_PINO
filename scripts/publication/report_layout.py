"""Results-led structure following the user's earlier Section 3 report."""
from pathlib import Path
import csv,re
ROOT=Path(__file__).resolve().parents[2]

def arrange(body,lang):
    from report_content import p,h,table,pick
    ko=lang=='KO'
    # Preserve the numerical definitions; adopt the earlier report's exposition.
    introduction=body[0]
    body[0]=[
        h('1 사용 소프트웨어와 계산 조건','1 Software and computational conditions',lang),
        p('본 보고서는 원형 개재물을 포함한 정상 열탄성 문제에서 기준 PINO와 두 단계 보정의 결과를 독립 FEM 해와 비교한다. 먼저 계산 조건과 비교 범위를 제시한 뒤, 전장 그림·정량 비교표·직접 차이값을 함께 해석한다. 모든 결과는 저장된 실제 학습 및 평가 기록을 사용하였다.',
          'This report compares the baseline PINO and two correction strategies with an independent FEM solution for steady thermoelasticity with a circular inclusion. Computational conditions and comparison scope precede field distributions, quantitative tables, and direct differences. All results use the recorded training and evaluation runs.',lang),
        h('1.1 소프트웨어와 FEM 계산 조건','1.1 Software and FEM configuration',lang),
        table(pick('표 S1. 사용 소프트웨어와 FEM 설정','Table S1. Software and FEM settings',lang),
              [pick('항목','Item',lang),pick('설정값','Value',lang)],
              [['Python','3.11.9'],['PyTorch / CUDA','2.11.0+cu128 / 12.8'],['NumPy','2.4.6'],
               [pick('학습 장치','Training device',lang),'NVIDIA GeForce RTX 3090'],
               [pick('FEM 해석기','FEM solver',lang),'SciPy / P1 triangles'],
               [pick('참조 격자 분할','Reference mesh divisions',lang),'384 / 48 / 96'],
               [pick('참조 삼각형 수','Reference triangles',lang),'111,356'],
               [pick('비교 격자 분할','Coarse mesh divisions',lang),'192 / 24 / 48'],
               [pick('평가 CPU 스레드','Evaluation CPU threads',lang),'2'],
               [pick('그림 표본 격자','Visualization samples',lang),'100 × 100']], [3.3,3.0]),
        p('FEM은 열전도 문제를 먼저 푼 뒤 온도에 따른 열하중을 역학 문제에 전달한다. 격자 분할은 각도·내부 반경·외부 반경의 순서이다. 참조 해상도는 계면 부근의 변화를 해상하기 위해 선택하였으며, 반해상도 계산과의 차이로 격자 민감도를 별도로 확인하였다. 이는 참해 오차의 상한을 의미하지 않는다. 그림의 100 × 100 표본은 시각화에만 사용한다.',
          'FEM solves conduction first and transfers the temperature-dependent thermal load to mechanics. Mesh divisions refer to angular, inner-radial, and outer-radial directions. The reference resolution was selected to resolve interface variations and was checked against a half-resolution calculation. This comparison measures mesh sensitivity, rather than bounding the true error. The 100 × 100 samples serve visualization only.',lang),
        p('직접적인 기준 구현은 사용자 제공 R3 코드이다. 본 프로젝트의 SciPy FEM은 이전 Harandi 재현 프로젝트의 FEniCS 해석과 구분한다. 원논문 [1]은 연구 배경이며, 이 보고서의 수치는 원논문 그림에서 추출한 값이 아니다. 첫 개선은 전역 보정 공간의 도입, 두 번째 개선은 수업 Chapter 4의 변분 원리에 따른 Rayleigh–Ritz 보정이다.',
          'The implementation baseline is the supplied R3 code. The SciPy FEM used here is distinct from the FEniCS analysis in the earlier Harandi reproduction. The paper [1] provides the motivation; reported values are not extracted from its figures. The first modification adds global correction directions, and the second applies Rayleigh–Ritz stationarity following Chapter 4 of the course.',lang)]
    body[1][0]=h('1.2 지배방정식과 무차원 조건','1.2 Governing equations and nondimensional conditions',lang)
    body[2][0]=h('1.3 PINO 구성과 학습 조건','1.3 PINO architecture and training conditions',lang)
    # Separate the metric from the results, as in Section 3.2 of the reference report.
    protocol=[h('2 비교 지표의 정의와 적용 범위','2 Comparison definitions and scope',lang)]+body[5][1:4]+[
        table(pick('표 S2. 평가 범위와 비교 조건','Table S2. Evaluation scope and comparison settings',lang),
              [pick('항목','Item',lang),pick('값','Value',lang)],
              [[pick('전체 입력 / 평가','Inputs / evaluations',lang),'51 / 351'],
               [pick('새 ID / OOD15 입력','Fresh ID / OOD15 inputs',lang),'12 / 12'],
               [pick('새 시험집합 seed','Fresh test seed',lang),'202612032'],
               [pick('B와 D 보정 seed','B and D correction seeds',lang),'7, 17, 27'],
               [pick('직접 대입 성분값','Pointwise component comparisons',lang),'14,040'],
               [pick('계면 영역','Near-interface region',lang),'|d| < 0.04']], [3.5,2.8]),
        p('ID는 학습 범위 내의 새로운 형상·물성 입력을 뜻한다. OOD15는 같은 형상에서 두 물성비를 모두 15로 바꾼 경우이다. 지표와 정규화는 모든 모델에 동일하게 적용한다. 성분별 표에서는 분자에 해당 성분만, 분모에는 소속 장 그룹의 FEM 노름을 사용한다. 직접 차이값은 예측값에서 FEM 값을 뺀 무차원 값이다.',
          'ID denotes fresh geometry and material inputs within the training range. OOD15 uses the same shapes with both material ratios set to 15. All models share the same metric and normalization. Component tables use the individual component in the numerator and the FEM norm of its field group in the denominator. Direct differences are dimensionless prediction-minus-FEM values.',lang),
        p('장은 공통 색 범위에서 비교하고, 경향의 일치와 수치 수준의 일치를 구분한다. 상대 L2 오차와 오차 감소율 100(1 − eD/eB)은 서로 다른 지표이다. 국부 계면 차이는 평균에 가려질 수 있으므로 전장 그림, 직접 대입 및 전달조건 잔차를 함께 검토한다.',
          'Fields are compared on common color limits, separating spatial-pattern agreement from agreement in magnitude. Relative L2 error differs from the reduction 100(1 − eD/eB). Because averaging can conceal local interface differences, field maps, actual point substitutions, and transfer residuals are assessed together.',lang)]
    old=body[5]
    body[5]=[h('5 PINO–FEM 결과 비교','5 Comparison of PINO and FEM results',lang),h('5.1 학습 범위 내 결과 비교','5.1 Results within the training range',lang),
        p('새 ID 입력 12개에서 기존 모델, B, C, D 및 신경망 없는 변분해를 같은 FEM 기준으로 평가하였다. 그림은 주요 장 그룹의 평균을 보여주며, 아래 표는 모든 그룹과 계면 지표를 제시한다.',
          'The previous model, B, C, D, and the no-neural variational solver are evaluated on 12 fresh ID inputs against the same FEM reference. The figure compares the main field groups; the following table reports all groups and near-interface metrics.',lang),old[6],old[4],old[5],old[7]]
    names={3:('3 전역 보정의 결과와 해석','3 Global correction: results and interpretation'),
           4:('4 변분 보정의 계산 방법','4 Computational formulation of variational correction'),
           6:('5.2 물성비 외삽과 성분별 비교','5.2 Material extrapolation and component comparisons'),
           7:('5.3 온도·열유속·수평 변위의 전장 비교','5.3 Full fields: temperature, heat flux, and horizontal displacement'),
           8:('5.4 수직 변위와 응력의 전장 비교','5.4 Full fields: vertical displacement and stress'),
           9:('5.5 직접 차이와 수치 대입','5.5 Direct differences and pointwise substitution'),
           10:('6 신경망 기여와 계산 비용 비교','6 Neural contribution and computational cost'),
           11:('7 FEM 민감도와 종합 해석','7 FEM sensitivity and overall assessment')}
    for i,(k,e) in names.items():body[i][0]=h(k,e,lang)
    rows=list(csv.DictReader((ROOT/'results/variational_ritz/per_case.csv').open(encoding='utf-8')))
    cases={m:next(r for r in rows if r['case']=='fresh_OOD15_000' and r['seed']=='7' and r['model']==m) for m in ['global_local','ritz']}
    for i,fields in [(7,['T','qx','qy','ux']),(8,['uy','sxx','syy','sxy'])]:
        values=[]
        for f in fields:
            key='global_T' if f=='T' else 'global_'+f+'_sc'
            values.append([f]+[f"{100*float(cases[m][key]):.3f}" for m in cases])
        body[i][2]['width']=6.1
        body[i].insert(3,table(pick(f'표 F{i}. 그림 사례의 성분별 그룹 정규화 오차',f'Table F{i}. Group-normalized component errors for the plotted case',lang),
                               [pick('성분','Component',lang),'B (%)','D (%)'],values,[2.3,2,2]))
        body[i].pop() # Redundant provenance is retained in the appendix and captions.
    body.insert(3,protocol)
    # Short paper framing; retain the earlier Section 3 exposition in the body.
    section_titles={0:('2 사용 소프트웨어와 계산 조건','2 Software and computational conditions'),
        1:('2.2 지배방정식과 무차원 조건','2.2 Governing equations and nondimensional conditions'),
        2:('2.3 PINO 구성과 학습 조건','2.3 PINO architecture and training conditions'),
        3:('3 비교 지표의 정의와 적용 범위','3 Comparison definitions and scope'),
        4:('4.1 전역 보정의 결과와 해석','4.1 Global correction: results and interpretation'),
        5:('4.2 변분 보정의 계산 방법','4.2 Computational formulation of variational correction')}
    for i,(k,e) in section_titles.items():body[i][0]=h(k,e,lang)
    body[0][2]=h('2.1 소프트웨어와 FEM 계산 조건','2.1 Software and FEM configuration',lang)
    body[4].insert(0,h('4 두 단계 개선 방법','4 Two correction strategies',lang))
    body[-2][0]=h('7 고찰: FEM 민감도와 방법의 한계','7 Discussion: FEM sensitivity and methodological limits',lang)
    body[-2].insert(4,h('8 결론','8 Conclusions',lang))
    body.insert(0,introduction)
    from report_detail import augment
    body=augment(body,lang)
    figure_number=0
    for page in body:
        for block in page:
            if block['type']=='fig':
                figure_number+=1
                block['caption']=re.sub(r'((?:그림|Figure) )[\w]+\.',lambda m:m[1]+str(figure_number)+'.',block['caption'])
    # Number tables in reading order and repair cross references consistently.
    mapping={};counter=0
    for page in body:
        for block in page:
            if block['type']=='table':
                old=re.search(r'(?:표|Table) ([\w]+)\.',block['caption']).group(1)
                if old=='A1':continue
                counter+=1;mapping[old]=str(counter)
    for page in body:
        for block in page:
            if block['type']=='table':
                block['caption']=re.sub(r'((?:표|Table) )([\w]+)(\.)',lambda m:m[1]+mapping.get(m[2],m[2])+m[3],block['caption'])
            elif 'text' in block:
                text=block['text'].replace('표 7은 백분율','표 8은 백분율').replace('Table 7 reports dimensionless','Table 8 reports dimensionless')
                text=re.sub(r'((?:표|Tables?) )(\d+)(?:–(\d+))?',lambda m:m[1]+mapping.get(m[2],m[2])+('–'+mapping.get(m[3],m[3]) if m[3] else ''),text)
                block['text']=text
    return body
