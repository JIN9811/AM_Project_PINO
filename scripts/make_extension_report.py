"""Write the explicit-input validation report from published test CSV files."""
import csv
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/extension_check'

def read(name):
    with (OUT/name).open(encoding='utf-8',newline='') as f: return list(csv.DictReader(f))

def main():
    meta=json.loads((OUT/'metadata.json').read_text()); rows=read('per_case.csv'); points=read('point_values.csv')
    proposed=[r for r in rows if r['model']=='proposed']
    text=['# 새 위치·물성의 실제 수치 검증','',
          '저장된 최종 가중치를 고정한 채 11개의 명시적 입력을 추가로 계산했습니다. 이전 시험 CSV의 재집계가 아니라, 각 입력마다 새 FEM을 풀고 Low·High·Proposed를 다시 평가한 결과입니다. 신경망을 재학습하지 않았으며 Proposed의 사례별 선형 보정계수만 QR로 다시 계산했습니다.','',
          '## 입력 범위와 새 사례','',
          '원본 학습 샘플러의 범위는 중심 좌표 각각 0.33–0.67, 반지름 0.10–0.20, 열전도도비·탄성계수비 각각 1–10입니다. ID는 학습 범위 안의 명시적 새 조합이고 OOD는 범위를 벗어나는 입력입니다. 무작위 학습에서 같은 숫자가 한번도 샘플되지 않았음을 전수 추적한 것은 아닙니다.','',
          '| Case | Scope | cx | cy | R | k ratio | E ratio |','|---|---|---:|---:|---:|---:|---:|']
    for c in meta['cases']: text.append('| '+c['id']+' | '+c['scope']+' | '+' | '.join(f'{v:g}' for v in c['a'])+' |')
    text += ['', '회색 점선은 anchor 형상입니다. Homogeneous와 position_ID를 제외한 사례는 anchor에서 한 입력 변수씩 바꾸었습니다.','',
             '![검증 형상](../results/extension_check/test_geometries.png)','',
             '## 균질 문제에 직접 수치 대입','',
             'k ratio = E ratio = 1, ν = 0.3이면 λ = 0.576923, μ = 0.384615, β = 1.923077입니다. 점 (x, y) = (0.5, 0.47)에서 T = 1 − x = 0.5, qx = 1, ux = βx(1−x)/[2(λ+2μ)] = 0.178571, σxx = σyy = −0.961538을 얻습니다. 나머지 세 성분은 0입니다.','',
             '같은 점의 8개 값을 직접 비교했습니다. 장은 무차원이며 차이 열은 퍼센트가 아닌 실제 값의 차이입니다.','',
             '| Field | Analytic | FEM | Proposed PINO | PINO − FEM |','|---|---:|---:|---:|---:|']
    for r in points:
        if r['case']=='homogeneous' and r['model']=='proposed' and r['point']=='1':
            text.append('| '+r['field']+' | '+' | '.join(f'{float(r[k]):.7f}' for k in ['analytic','FEM','PINO','difference'])+' |')
    text += ['', 'FEM과 해석해의 직접 대입 검사는 5개 점에서 8개 장 모두 수행했고 절대 차이 0.005 미만을 확인했습니다. 이는 무차원 FEM 점 검사용 허용치이며 PINO 정확도의 합격 기준은 아닙니다. 온도·변위는 P1 보간, 열유속은 요소 내 상수, 응력은 요소 상수 변형률과 보간된 온도의 열응력으로 계산했습니다.','',
             '## 새로운 입력에서의 전체 장 오차','',
             '아래 값은 Proposed의 FEM 대비 면적 가중 상대 L2 오차입니다. 범위 밖에서도 실행된다는 사실과 정확도가 유지된다는 주장을 구분합니다.','',
             '| Case | Global T (%) | Global q (%) | Global u (%) | Global stress (%) | Interface q (%) | Interface stress (%) |','|---|---:|---:|---:|---:|---:|---:|']
    for r in proposed:
        text.append('| '+r['case']+' | '+' | '.join(f'{100*float(r[k]):.3f}' for k in ['global_T','global_q','global_u','global_s','near_q','near_s'])+' |')
    text += ['', 'Low·High까지 포함한 33개 평가와 residual·경계조건·계면 지표는 [per_case.csv](../results/extension_check/per_case.csv), 1,320개 실제 성분값과 차이는 [point_values.csv](../results/extension_check/point_values.csv)에 있습니다. 각 사례는 5개 점에서 8개 장을 세 모델로 확인했습니다.','',
             '## 확장 가능성의 해석','']
    for scope in ['ID','position OOD','radius OOD','material OOD']:
        subset=[r for r in proposed if r['scope']==scope]
        q=[100*float(r['global_q']) for r in subset]; s=[100*float(r['global_s']) for r in subset]
        text.append(f'- **{scope}:** 이번 {len(subset)}사례에서 전역 열유속 오차 {min(q):.2f}–{max(q):.2f}%, 전역 응력 오차 {min(s):.2f}–{max(s):.2f}%.')
    worst=max(proposed,key=lambda r:float(r['global_q']))
    text += ['', f'열유속 기준 가장 큰 오차는 {worst["case"]}의 {100*float(worst["global_q"]):.2f}%입니다. 범위 밖 물성·형상을 임의로 바꿔도 동일한 정확도가 보장된다고 결론 내릴 수 없습니다.', '',
             '이 구현은 **새 입력에 대해 재학습 없이 계산하는 구조적 확장성**을 확인했지만, **범위 밖 입력에서의 정확도 일반화**는 제한적이며 입력군별 검증이 필요합니다. 동일한 물리·단일 원형 개재물·양의 물성·개재물이 영역 내부에 있는 조건으로 제한됩니다. 다중 개재물, 임의 경계조건, 비선형 재료로의 확장을 검증한 결과는 아닙니다.','',
             '새 사례마다 반해상도 FEM도 다시 풀었습니다. [reference_convergence.csv](../results/extension_check/reference_convergence.csv)에 기록된 차이는 reference 해상도 민감도이며 엄밀한 참해 오차 상한은 아닙니다.','',
             '## 직접 바꿔서 실행하기','',
             'configs/extension_cases.json에서 [cx, cy, radius, k_ratio, E_ratio]를 수정하고 새 출력 폴더를 지정합니다.','',
             '    python scripts/check_extension.py --cases configs/extension_cases.json --output runs/my_extension_check','    python scripts/validate_extension.py','',
             '두 번째 명령은 게시된 results/extension_check의 기록과 해석해 대입을 검증합니다. 실행 전후 6개 체크포인트 SHA-256이 같음을 확인했으며, 원본 학습 코드도 수정하지 않았습니다.','']
    (ROOT/'docs/EXTENSION_CHECK_KO.md').write_text('\n'.join(text),encoding='utf-8')
    print('Wrote docs/EXTENSION_CHECK_KO.md')

if __name__=='__main__': main()
