"""Create the portable notebook companion; execute it after evidence is published."""
from pathlib import Path
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1]
n=nbf.v4.new_notebook()
n.metadata.update(kernelspec={'display_name':'Python 3','language':'python','name':'python3'},language_info={'name':'python','version':'3.11'})
md=nbf.v4.new_markdown_cell; code=nbf.v4.new_code_cell
n.cells=[
md('# 계면 보정을 전체 영역으로 확장한 PINO 실험\n\n**첫 개선안은 재료 경계 주변에만 적용하던 보정을 영역 전체로 넓히는 것입니다.** 공통 기본모델 위에서 A는 계면 보정, B는 전체 영역 보정 추가, C는 형상·물성에 맞춘 보정입니다. 경계에서 떨어진 곳의 온도·변위 오차까지 줄일 수 있는지 확인합니다.\n\n이 노트북은 실제 결과 비교, 새 위치·물성에서 FEM 대입, 선택적 재학습을 수행합니다. FEM은 평가에만 사용합니다. 세 학습 초기값(seed)은 같은 High 기본 가중치를 공유하며 보정기만 따로 학습합니다.\n\n`python -m pip install -r requirements.txt -r requirements-notebook.txt`로 환경을 준비한 뒤 실행하십시오.'),
code(r'''from pathlib import Path
import sys, json, csv, subprocess, warnings
import numpy as np
import torch
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

# Hide only the upstream legacy JIT deprecation, not numerical warnings.
warnings.filterwarnings('ignore', message=r'`torch\.jit\.script` is deprecated.*', category=DeprecationWarning)

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'configs/global_interface.json').exists())
sys.path[:0] = [str(ROOT/'experiments/global_interface'), str(ROOT/'scripts')]
from plot_style import MODEL_COLORS, MODEL_LABELS, MODEL_LABELS_KO, GROUP_LABELS, apply_style
from run import load_bases, make_basis, predictor
from check_extension import fem_at_points, analytic
import mixed_thermoelastic_pino as mx
import interface_basis_pino as core
import benchmark_mixed_thermoelastic as benchmark
# Imported batch plotting modules select Agg; restore inline notebook display.
get_ipython().run_line_magic('matplotlib', 'inline')
apply_style()
torch.set_num_threads(2)
RUN = ROOT/'results/global_interface'
cfg = json.loads((RUN/'config.json').read_text())
print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available())
print('Correction seeds:', cfg['seeds'], '| steps per physics:', cfg['steps'])'''),
md('## 1. 게시된 결과 검증\n\nloss 길이, checkpoint 선택, 가중치 해시, 사례별 입력, 평균·표준편차, 8개 성분의 실제 차이를 다시 검사합니다.'),
code(r'''from validate_global_interface import validate
validate(RUN)
def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
summary = read_csv(RUN/'evaluation/summary_across_seeds.csv')
metrics = ['global_T','global_q','global_u','global_s','near_q','near_s']
models = ['proposed','high','high_local','global_local','conditioned']
group = 'new_OOD15'
table = ['| Model | T (%) | q (%) | u (%) | stress (%) | Interface q (%) | Interface stress (%) |', '|---|---:|---:|---:|---:|---:|---:|']
for name in models:
    row = next(r for r in summary if r['group']==group and r['model']==name)
    table.append('| '+MODEL_LABELS_KO[name]+' | '+' | '.join(f"{100*float(row[k+'_mean']):.3f}" for k in metrics)+' |')
display(Markdown('### '+GROUP_LABELS[group]+'\n\n'+'\n'.join(table)))
def mean_value(model,key):
    return 100*float(next(r for r in summary if r['group']==group and r['model']==model)[key+'_mean'])
display(Markdown(f"""**결과 해석.** 전체 영역 보정을 추가한 B의 변위 오차는 A의 {mean_value('high_local','global_u'):.2f}%에서 {mean_value('global_local','global_u'):.2f}%로 감소했습니다.
형상·물성 맞춤 C는 {mean_value('conditioned','global_u'):.2f}%로, B에 더한 평균 개선은 작습니다.
반면 C의 계면 열유속·응력 오차는 {mean_value('conditioned','near_q'):.2f}%, {mean_value('conditioned','near_s'):.2f}%로 기존 모델의 {mean_value('proposed','near_q'):.2f}%, {mean_value('proposed','near_s'):.2f}%보다 큽니다.
전체 변위 개선과 계면 정확도 개선을 구분해야 합니다. 물리식의 어긋남을 줄이는 학습과 FEM 장 오차가 서로 다른 목표라는 점, 제한된 보정함수 수가 가능한 설명입니다. 이 비교만으로 원인을 분리해 입증하지는 않았습니다."""))'''),
md('## 2. 같은 FEM 지표로 비교\n\n막대는 사례 평균을 seed 간 평균한 값입니다. 오차막대는 correction seed별 평균의 표준편차이며, 참해 불확실성이나 신뢰구간이 아닙니다. Previous Proposed와 High는 공통 단일 기본 실험입니다.'),
code(r'''labels = [MODEL_LABELS[m] for m in models]
colors = [MODEL_COLORS[m] for m in models]
titles = ['Whole-field temperature','Whole-field heat flux','Whole-field displacement','Whole-field stress','Near-interface heat flux','Near-interface stress']
fig, axes = plt.subplots(2,3,figsize=(12,6.8))
fig.subplots_adjust(top=.79,hspace=.5,bottom=.1,wspace=.3)
for ax,key,title in zip(axes.flat,metrics,titles):
    rr = [next(r for r in summary if r['group']==group and r['model']==m) for m in models]
    means = [100*float(r[key+'_mean']) for r in rr]
    sd = [100*float(r[key+'_std_seed_means']) for r in rr]
    ax.bar(range(5),means,color=colors,yerr=sd,capsize=3)
    ax.set_xticks(range(5),['Prev.','Base','A','B','C'])
    ax.set_title(title); ax.set_ylabel('Relative L2 (%)')
    ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
fig.legend([plt.Rectangle((0,0),1,1,color=c) for c in colors],labels,loc='upper center',bbox_to_anchor=(.5,.95),ncol=3,frameon=False)
fig.suptitle(GROUP_LABELS[group]+' — same FEM reference and evaluation points',y=1.0)
plt.show()'''),
md('## 3. 위치·물성·측정점을 바꿔 직접 대입\n\n`a_values = [cx, cy, R, k_ratio, E_ratio]`와 `query`를 바꾸면 새 FEM을 풀어 비교합니다. 아래는 학습 가중치를 바꾸지 않으며 온라인 QR 계수만 다시 계산합니다. 모든 값은 무차원입니다. 단일 원형 개재물이 영역 내부에 있어야 합니다. 원래 학습 범위는 중심 0.33–0.67, 반지름 0.10–0.20, 물성비 1–10입니다.'),
code(r'''a_values = np.array([0.4, 0.6, 0.15, 5.0, 5.0])
query = np.array([[0.5, 0.47]])
variant, seed = 'conditioned', 7
assert a_values[2]>0 and min(a_values[3:])>0
assert a_values[2] < min(*a_values[:2], *(1-a_values[:2]))
assert np.all((query>0)&(query<1))
nets = load_bases('cpu')
bases = []
for kind in ['thermal','mech']:
    net = make_basis(kind,variant,cfg,'cpu')
    net.load_state_dict(torch.load(RUN/f'{variant}_seed{seed}'/f'{kind}_best.pt',map_location='cpu',weights_only=True))
    bases.append(net.eval().requires_grad_(False))
a = torch.tensor(a_values,dtype=torch.float32)[None]
P = predictor(a,nets,*bases); P.ridge=cfg['ridge']
gen = torch.Generator().manual_seed(20261203)
fit = core.sample_points(a,cfg['test_points'],ring=True,generator=gen)
P.fit_thermal(fit); P.fit_mech(fit)
ref = benchmark.fem_thermoelastic(a_values,*cfg['fem'],'paper2d')
fem = fem_at_points(ref,a_values,query)
pred = benchmark.eval_fields(P,query,1024,True)
table=['| x | y | Field | FEM | PINO | PINO - FEM |','|---:|---:|---|---:|---:|---:|']
for j,point in enumerate(query):
    for i,field in enumerate(mx.ORDER):
        table.append(f'| {point[0]:.3f} | {point[1]:.3f} | {field} | {fem[j,i]:.7f} | {pred[j,i]:.7f} | {pred[j,i]-fem[j,i]:+.7f} |')
display(Markdown('\n'.join(table)))'''),
md('## 4. 선택적 전체 재학습·재평가\n\n아래 셀은 기본적으로 기존 결과를 읽기만 합니다. `RUN_TRAINING=True`로 바꾸면 지정한 새 폴더에 실제 학습을 수행합니다. 3개 변형 × 3개 correction seed × 열·역학 3,000회로 GPU에서도 시간이 걸립니다. 기존 폴더는 덮어쓰지 않습니다.'),
code(r'''RUN_TRAINING = False
NEW_RUN = ROOT/'runs/notebook_global_interface'
if RUN_TRAINING:
    device='cuda' if torch.cuda.is_available() else 'cpu'
    subprocess.run([sys.executable,'experiments/global_interface/run.py','--output',str(NEW_RUN),'--device',device],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'experiments/global_interface/evaluate.py','--run',str(NEW_RUN),'--output',str(NEW_RUN/'evaluation')],cwd=ROOT,check=True)
    validate(NEW_RUN)
else:
    print('Saved results inspected; set RUN_TRAINING=True to start a separate reproducible experiment.')'''),
md('## 해석 범위\n\n전역 보정 추가는 기저 차원 증가도 포함하므로 표현 방식만의 인과 효과로 단정하지 않습니다. 최종 모델은 FEM 시험 오차가 아니라 고정된 독립 물리 검증 잔차로 선택했습니다. 새 위치·물성에서의 정확도는 입력마다 다르며, 다중 개재물·새 경계조건·비선형 재료는 이번 검증 범위 밖입니다. 전체 수치와 성능이 나빠진 항목까지 `docs/GLOBAL_INTERFACE_KO.md`와 사례별 CSV에서 확인할 수 있습니다.')]
path=ROOT/'notebooks/Global_Interface_PINO.ipynb'; path.parent.mkdir(exist_ok=True)
nbf.write(n,path); nbf.validate(n); print(path)
