"""Create an executable Chapter 4 comparison and new-input substitution notebook."""
from pathlib import Path
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[1]
n=nbf.v4.new_notebook()
n.metadata.update(kernelspec={'display_name':'Python 3','language':'python','name':'python3'},language_info={'name':'python','version':'3.11'})
md=nbf.v4.new_markdown_cell; code=nbf.v4.new_code_cell
n.cells=[
md('# Chapter 4: 변분법을 이용한 PINO 보정\n\nMAS560 실라버스의 Part III, 10–11주차 **변분법**을 기존 무차원화·저차원 표현에 연결합니다. 저장된 PINO의 온도·변위에 에너지 정류조건을 적용하고, 열유속·응력을 구성식에서 계산합니다. 추가 신경망 학습은 없고 입력마다 선형계를 풉니다.\n\n이 노트북은 게시 수치 검증, 6개 지표 비교, 새로운 형상·물성의 직접 FEM 계산을 수행합니다. `pip install -r requirements.txt -r requirements-notebook.txt`로 준비하고 저장소 안에서 실행하십시오.'),
md('## 1. 환경과 자료\n\n기존 가중치는 고정합니다. 새 평가 입력의 난수 설정은 202612032이고, D와 B는 새 입력에서 보정 seed 7·17·27을 짝지어 비교합니다.'),
code(r'''from pathlib import Path
import sys, csv, json, subprocess, warnings
import numpy as np
import torch
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
warnings.filterwarnings('ignore', message=r'`torch\.jit\.script` is deprecated.*', category=DeprecationWarning)
ROOT=next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'configs/variational_ritz.json').exists())
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from experiments.variational_ritz.evaluate import load_models, make_prior, b, core, fem_at_points
from experiments.variational_ritz.solver import RitzPredictor, AnalyticPrior
from experiments.variational_ritz.report import stats, read, KEYS, NAMES, ENGLISH, MODELS
from plot_style import MODEL_COLORS, MODEL_LABELS, MODEL_LABELS_KO, apply_style
get_ipython().run_line_magic('matplotlib','inline')
apply_style(); torch.set_num_threads(2)
RUN=ROOT/'results/variational_ritz'
cfg=json.loads((RUN/'config.json').read_text())
summary=read(RUN/'summary_by_seed.csv')
print('CPU float64 variational solve; extra neural training steps = 0')'''),
md('## 2. 수치 자료 검증\n\n소스·가중치 해시, 새 입력의 독립성, 351개 평가, 14,040개 대입값, 평균·표준편차를 검사합니다. 계면 점프가 0이라고 가정하지 않습니다.'),
code(r'''check=subprocess.run([sys.executable,str(ROOT/'scripts/validate_variational_ritz.py')],cwd=ROOT,capture_output=True,text=True)
assert check.returncode==0, check.stderr
print(check.stdout.strip())'''),
md('## 3. 같은 FEM 기준으로 비교\n\n막대는 사례 평균을 보정 seed 간 평균한 값입니다. 오차막대는 그 seed 평균의 표준편차입니다. 기존 모델·C는 seed 7이고 신경망 없는 변분해는 결정론적이므로, 이들의 막대에 seed 불확실성이 추정되었다는 뜻은 아닙니다.'),
code(r'''group='fresh_OOD15'  # 'fresh_ID'로 변경 가능
fig,axes=plt.subplots(2,3,figsize=(12,7))
fig.subplots_adjust(top=.78,bottom=.09,wspace=.30,hspace=.45)
for ax,key,title in zip(axes.flat,KEYS,ENGLISH):
    means,stds=zip(*[stats(summary,group,m,key) for m in MODELS])
    means=np.array(means)*100; stds=np.array(stds)*100
    ax.bar(range(5),means,color=[MODEL_COLORS[m] for m in MODELS],yerr=stds,capsize=3)
    ax.set_xticks(range(5),['Prev.','B','C','D','No NN'])
    ax.set(title=title,ylabel='Relative L2 (%)',ylim=(0,max(means+stds)*1.2))
    ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
fig.legend([plt.Rectangle((0,0),1,1,color=MODEL_COLORS[m]) for m in MODELS],
           [MODEL_LABELS[m] for m in MODELS],ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,.95))
fig.suptitle(group+' | identical FEM reference and inputs',fontsize=13)
plt.show()
lines=['| 지표 | B (%) | D (%) | B 대비 감소율 (%) |','|---|---:|---:|---:|']
for key,name in zip(KEYS,NAMES):
    before=stats(summary,group,'global_local',key)[0]; after=stats(summary,group,'ritz',key)[0]
    lines.append(f'| {name} | {before*100:.3f} | {after*100:.3f} | {100*(1-after/before):+.1f} |')
display(Markdown('\n'.join(lines)))
q0=stats(summary,group,'ritz_only','global_q')[0]; qd=stats(summary,group,'ritz','global_q')[0]
display(Markdown(f'**해석:** 신경망 없는 변분해의 열유속 오차는 {q0*100:.3f}%, D는 {qd*100:.3f}%입니다. '
    '따라서 B 대비 큰 개선을 신경망 재학습의 효과로 해석할 수 없습니다. 에너지 계산·계면 함수 보강·신경망 진폭 조정이 함께 바뀌었으며, '
    '추가 계산비용과 점별 계면 전달조건의 한계를 함께 평가해야 합니다.'))'''),
md(r'''## 4. 새 형상·물성·위치에 직접 대입

아래 입력은 게시된 51개 평가와 별도의 예제입니다. 저장된 B 가중치에 같은 변분 보정을 적용하고, **FEM을 새로 계산**하여 8개 성분의 실제 값을 비교합니다. FEM은 보정 계수 계산에 전달하지 않습니다. 모든 값은 무차원입니다.

$$J_T=\frac12\int k|\nabla T|^2,\qquad J_u=\frac12\int\varepsilon:C:\varepsilon-\int\beta T\nabla\!\cdot u.$$

에너지 정류조건으로 두 선형계를 푼 뒤 $q=-k\nabla T$, $\sigma=C:\varepsilon-\beta TI$로 회복합니다.'''),
code(r'''a=torch.tensor([[.45,.53,.14,7.,9.]],dtype=torch.float32)  # cx,cy,R,k ratio,E ratio
query=np.vstack(([[.50,.47],[.45+.14-.01,.53]],a[0,:2].numpy()))  # include the exact inclusion center
nets,bases=load_models()
xf=core.sample_points(a,cfg['test_points'],ring=True,generator=torch.Generator().manual_seed(3022))
B=make_prior(a,'global_local',7,xf,nets,bases)
D=RitzPredictor(B,cfg).fit()
reference=b.fem_thermoelastic(a[0].numpy(),*cfg['fem'],'paper2d')
truth=fem_at_points(reference,a[0].numpy(),query)
pred_B=b.eval_fields(B,query,100,True); pred_D=b.eval_fields(D,query,100,True)
lines=['| x | y | 성분 | FEM | B | D | D − FEM |','|---:|---:|---|---:|---:|---:|---:|']
for i,p in enumerate(query):
    for j,field in enumerate(['T','qx','qy','ux','uy','sxx','syy','sxy']):
        lines.append(f'| {p[0]:.3f} | {p[1]:.3f} | {field} | {truth[i,j]:.7f} | {pred_B[i,j]:.7f} | {pred_D[i,j]:.7f} | {pred_D[i,j]-truth[i,j]:+.7f} |')
display(Markdown('\n'.join(lines)))
print('Neural amplitudes (temperature / displacement):',round(D.alphaT,4),round(D.alphaU,4))
print('Energy changes (temperature / mechanics):',D.diagnostics['thermal']['energy_change'],D.diagnostics['mech']['energy_change'])
print('Interface jump diagnostics:',{k:round(v,6) for k,v in b.interface_metrics(D,True).items() if k.startswith('jump')})'''),
md('## 5. 전체 비교 재실행\n\n아래 셀의 스위치를 켜면 별도 폴더에 전체 FEM 비교를 다시 수행합니다. 게시된 결과를 덮어쓰지 않습니다. 새 신경망을 학습하는 명령이 아닙니다.'),
code(r'''RUN_FULL_STUDY=False
if RUN_FULL_STUDY:
    subprocess.run([sys.executable,str(ROOT/'experiments/variational_ritz/evaluate.py'),
                    '--output',str(ROOT/'runs/notebook_ritz_reproduction')],cwd=ROOT,check=True)
else:
    print('Full comparison skipped; saved-evidence verification and the new-input FEM example above were executed.')'''),
md('## 적용 범위\n\n단일 원형 개재물, 선형 단방향 열탄성, 동일 외부 조건의 검증입니다. 에너지 감소가 모든 L2 지표나 점별 계면 오차의 감소를 보장하지 않습니다. 구성식은 직접 만족하지만 법선 열유속·표면력 연속은 약형이므로 별도 점프 지표를 확인하십시오. 전체 해석과 실패한 개발 설정은 `docs/VARIATIONAL_RITZ_KO.md`와 원자료에 있습니다.\n\n수업 연결: 사용자 제공 MAS560 v10 실라버스 3·4·6쪽. 변분 학습 배경: [E & Yu](https://arxiv.org/abs/1710.00211).')]
nbf.validate(n)
nbf.write(n,ROOT/'notebooks/Variational_Ritz_PINO.ipynb')
print('Created notebooks/Variational_Ritz_PINO.ipynb')
