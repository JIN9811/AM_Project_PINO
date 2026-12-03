"""Evidence-derived Korean Chapter 4 report and figures."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'scripts'))
from plot_style import MODEL_COLORS,MODEL_LABELS,MODEL_LABELS_KO,FIELD_CMAP,DIFFERENCE_CMAP,apply_style
RUN=ROOT/'results/variational_ritz'
MODELS=['proposed','global_local','conditioned','ritz','ritz_only']
KEYS=['global_T','global_q','global_u','global_s','near_q','near_s']
NAMES=['온도','열유속','변위','응력','계면 주변 열유속','계면 주변 응력']
ENGLISH=['Temperature','Heat flux','Displacement','Stress','Near-interface heat flux','Near-interface stress']
GROUPS={'fresh_ID':'새 입력: 학습 범위 안','fresh_OOD15':'새 입력: 물성비 15','legacy_ID':'기존 입력: 범위 안','legacy_OOD15':'기존 입력: 물성비 15','extension':'위치·크기·물성 변경'}


def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def stats(summary,group,model,key):
    vals=[float(r[key+'_mean']) for r in summary if r['group']==group and r['model']==model]
    return np.mean(vals),np.std(vals,ddof=1) if len(vals)>1 else 0.


def main():
    assert json.loads((RUN/'metadata.json').read_text())['status']=='completed'
    summary=read(RUN/'summary_by_seed.csv'); raw=read(RUN/'per_case.csv'); refs=read(RUN/'reference_convergence.csv')
    figs=RUN/'figures'; figs.mkdir(exist_ok=True); apply_style()
    for group in ['fresh_ID','fresh_OOD15']:
        fig,axes=plt.subplots(2,3,figsize=(12,7)); fig.subplots_adjust(top=.76,bottom=.09,wspace=.32,hspace=.45)
        for ax,key,title in zip(axes.flat,KEYS,ENGLISH):
            mean,std=zip(*[stats(summary,group,m,key) for m in MODELS]); mean=np.array(mean)*100; std=np.array(std)*100
            ax.bar(range(5),mean,color=[MODEL_COLORS[m] for m in MODELS],yerr=std,capsize=3)
            for j,v in enumerate(mean): ax.text(j,v+std[j]+max(mean)*.035,f'{v:.2f}',ha='center',fontsize=9)
            ax.set_xticks(range(5),['Prev.','B','C','D','No NN']); ax.set_ylim(0,max(mean+std)*1.25)
            ax.set_title(title,fontsize=11); ax.set_ylabel('Relative L2 (%)'); ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
        handles=[plt.Rectangle((0,0),1,1,color=MODEL_COLORS[m]) for m in MODELS]
        fig.legend(handles,[MODEL_LABELS[m] for m in MODELS],ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,.94))
        fig.suptitle(('Fresh cases within training range' if group=='fresh_ID' else 'Fresh cases with material ratios 15')+' | identical FEM reference',fontsize=13,y=.99)
        fig.savefig(figs/f'{group}.png'); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
    for ax,key,title in zip(axes,['alpha_T','alpha_u'],['Temperature prior amplitude','Displacement prior amplitude']):
        vals=[[float(r[key]) for r in raw if r['group']==g and r['model']=='ritz'] for g in ['fresh_ID','fresh_OOD15']]
        ax.boxplot(vals,tick_labels=['Within range','Material ratios 15'],patch_artist=True,boxprops=dict(facecolor=MODEL_COLORS['ritz'],alpha=.55))
        ax.axhline(1,color='#7b8794',ls='--',lw=1,label='Original prior weight = 1'); ax.axhline(0,color='black',lw=.6)
        ax.set(title=title,ylabel='Dimensionless amplitude'); ax.grid(axis='y',alpha=.15); ax.legend(frameon=False,fontsize=8)
    fig.savefig(figs/'neural_amplitudes.png'); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4.6)); fig.subplots_adjust(bottom=.18,top=.77,wspace=.3)
    for ax,key,title in zip(axes,['setup_seconds','field_seconds'],['Per-input setup','Evaluate the full FEM point set']):
        vals=[np.mean([float(r[key]) for r in raw if r['model']==m and r['group'].startswith('fresh')]) for m in MODELS]
        ax.bar(range(5),vals,color=[MODEL_COLORS[m] for m in MODELS]); ax.set_xticks(range(5),['Prev.','B','C','D','No NN'])
        ax.set(title=title,ylabel='Seconds (CPU, 2 threads)'); ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
        for j,v in enumerate(vals): ax.text(j,v+max(vals)*.025,f'{v:.2f}',ha='center',fontsize=9)
        ax.set_ylim(0,max(vals)*1.2)
    fig.suptitle('Accuracy requires additional online computation; no new neural training',fontsize=12)
    fig.savefig(figs/'online_cost.png'); plt.close(fig)
    cid='fresh_OOD15_000'; ref=np.load(RUN/f'field_{cid}_reference.npz'); truth=ref['Y']; a=ref['a']
    chosen=['global_local','ritz','ritz_only']; yy=[truth]+[np.load(RUN/f'field_{cid}_{m}.npz')['Y'] for m in chosen]
    labels=['FEM reference']+[MODEL_LABELS[m] for m in chosen]; channels=['T','qx','qy','ux','uy','sxx','syy','sxy']
    for block,chans in [('thermal',[0,1,2]),('mechanical',[3,4,5,6,7])]:
        for error in [False,True]:
            values=[v-truth for v in yy[1:]] if error else yy
            rowlabels=labels[1:] if error else labels
            fig,axes=plt.subplots(len(values),len(chans),figsize=(3.2*len(chans),2.55*len(values)),layout='constrained',squeeze=False)
            for j,c in enumerate(chans):
                if error:
                    limit=max(max(np.nanmax(np.abs(v[:,c])) for v in values),1e-9); lo,hi=-limit,limit
                else: lo,hi=np.nanmin(truth[:,c]),np.nanmax(truth[:,c])
                for i,(label,value) in enumerate(zip(rowlabels,values)):
                    ax=axes[i,j]; im=ax.imshow(value[:,c].reshape(100,100).T,origin='lower',extent=(0,1,0,1),vmin=lo,vmax=hi,cmap=DIFFERENCE_CMAP if error else FIELD_CMAP)
                    ax.add_patch(plt.Circle(a[:2],a[2],fill=False,color='black',lw=.5)); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(label+': '+channels[c],fontsize=9)
                cb=fig.colorbar(im,ax=axes[:,j],location='bottom',shrink=.8,extend='both',label='Prediction - FEM' if error else 'Dimensionless value')
                cb.locator=MaxNLocator(nbins=3); cb.update_ticks()
            fig.suptitle(cid+(' | shared full signed difference range' if error else ' | shared FEM color limits'),fontsize=12)
            fig.savefig(figs/f'{"errors" if error else "fields"}_{block}.png'); plt.close(fig)

    lines=['# Chapter 4 변분법을 적용한 PINO 추론 보정','',
      '## 실라버스와 추가 개선의 목적','',
      'MAS560 실라버스(v10)의 두 방법 연결 규칙은 Part I–II와 Part III에서 각각 한 방법 이상을 사용할 것을 요구합니다(3쪽). 또한 결과 실행뿐 아니라 직접 도출한 수학적 분석을 요구합니다(4쪽). 이번 추가 내용은 **10–11주차, Chapter 4의 변분법과 Euler 정류조건**입니다(6쪽). 기존 입력 무차원화·저차원 표현과 에너지 변분 문제를 연결했습니다. 사용자 제공 실라버스 PDF 자체는 저장소에 게시하지 않습니다.','',
      '첫 개선안 B는 보정을 계면 밖으로 넓혀 변위 예측을 개선했으나, 열유속·응력 정확도에는 한계가 있었습니다. 두 번째 개선안 D는 **기존 PINO 예측 위에서 에너지 정류조건을 풀고, 보정된 온도·변위로부터 열유속·응력을 계산**합니다. 추가 신경망 학습은 0회입니다. 학습된 FNO 자체를 교체한 결과가 아니라 입력마다 물리 계산을 더하는 혼합 방법입니다.','',
      '## 수학적 연결과 도출','',
      r'Chapter 1의 무차원화는 $\bar x=x/L$, $\bar T=(T-T_0)/\Delta T$, $\bar q=q/(k_m\Delta T/L)$, $\bar u=u/(\alpha\Delta T L)$, $\bar\sigma=\sigma/(E_m\alpha\Delta T)$를 사용합니다. 입력 물성은 $k_i/k_m$, $E_i/E_m$이고, 아래 수치와 실제 차이는 무차원 값입니다.','',
      '기존 FOSLS도 구성식 잔차에 에너지 가중치를 사용합니다. 이번 변화는 그 가중치를 다시 명명한 것이 아니라, 독립적인 혼합 출력의 강형 잔차 최소화에서 **일차장 에너지의 정류조건**으로 계수 계산을 바꾼 것입니다.','',
      r'온도와 변위에 대해 다음 두 에너지를 순서대로 정류시킵니다. $\beta=2(\lambda+\mu)$이며 기존 `paper2d` 열응력 규약과 같습니다.','',
      '$$',r'\begin{aligned}',r'J_T(T)&=\frac12\int_\Omega k\,|\nabla T|^2\,d\Omega,\\',r'J_u(u;T)&=\frac12\int_\Omega\varepsilon(u):C:\varepsilon(u)\,d\Omega-\int_\Omega\beta T\,\nabla\!\cdot u\,d\Omega.',r'\end{aligned}','$$','',
      r'허용 변분 $v$에 대한 $\delta J=0$에서 $\int k\nabla T\cdot\nabla v=0$과 $\int\varepsilon(v):C:\varepsilon(u)=\int\beta T\nabla\!\cdot v$를 얻습니다. 외부 변위·온도 조건은 시험함수에 포함하고 자연 경계조건과 계면 법선 전달조건은 약형에 포함됩니다.','',
      '$$',r'\begin{aligned}',r'T_h&=(1-x)+\alpha_T[T_B-(1-x)]+\sum_j c_j\phi_j,\\',r'u_h&=\alpha_u u_B+\sum_j d_j v_j.',r'\end{aligned}','$$','',
      r'보정 계수와 두 진폭 $\alpha_T,\alpha_u$를 함께 에너지로 결정합니다. $\alpha=1$은 기존 예측을 그대로 기반으로 삼고, $\alpha=0$은 해당 신경망 기여를 제거합니다. FEM 정답으로 진폭을 맞추지 않습니다. 대입 후 각 단계는 $Kc=-g$인 대칭 선형계로 귀결됩니다.','',
      r'**계수식의 도출.** 모든 온도 보정 방향(신경망 방향 포함)을 $\Phi_i$라 하면 $J_T(T_B+\sum c_i\Phi_i)=J_T(T_B)+c^\mathsf{T}g+\tfrac12c^\mathsf{T}Kc$입니다. 따라서 계수별 미분은 다음과 같습니다.','',
      '$$',r'\begin{aligned}',r'K^T_{ij}&=\int_\Omega k\nabla\Phi_i\cdot\nabla\Phi_j\,d\Omega,\\',r'g^T_i&=\int_\Omega k\nabla T_B\cdot\nabla\Phi_i\,d\Omega,\\',r'\frac{\partial J_T}{\partial c_i}&=g^T_i+\sum_jK^T_{ij}c_j=0.',r'\end{aligned}','$$','',
      r'역학에서는 $e_i=(\partial_xv_{ix},\partial_yv_{iy},\partial_yv_{ix}+\partial_xv_{iy})^\mathsf{T}$로 공학 전단변형률을 사용합니다. 세 번째 성분의 계수는 $\mu$이며, 전단 계수를 중복 계산하지 않습니다.','',
      '$$',r'D=\begin{bmatrix}\lambda+2\mu&\lambda&0\\\lambda&\lambda+2\mu&0\\0&0&\mu\end{bmatrix},\qquad b_T=\beta T_h\begin{bmatrix}1\\1\\0\end{bmatrix}.','$$','',
      '$$',r'\begin{aligned}',r'K^u_{ij}&=\int_\Omega e_i^\mathsf{T}D e_j\,d\Omega,\\',r'g^u_i&=\int_\Omega e_i^\mathsf{T}(D e_B-b_T)\,d\Omega.',r'\end{aligned}','$$','',
      r'각 에너지를 $c$ 또는 $d$로 미분하여 $Kc=-g$를 얻습니다. 구현에서 신경망 방향의 계수는 원래 예측에 더하는 증분이므로 최종 진폭은 $1+c_{\rm neural}$입니다. 물성비가 양수이고 허용 공간의 종속 방향을 제거하면 에너지 Hessian은 양의 정부호입니다.','',
      '$$',r'q_h=-k\nabla T_h,\qquad \sigma_h=C:\varepsilon(u_h)-\beta T_h I.','$$','',
      r'정확한 적분과 선형계 풀이를 가정하면 온도 에너지 오차는 $J_T(T_h)-J_T(T_*)=\tfrac12\|T_h-T_*\|_k^2$이고, 추가한 공간 안에서 Galerkin 직교성이 성립합니다. 이는 온도 에너지 노름에 관한 성질이며 열유속의 비가중 L2 오차나 계면 최대 오차의 단조 감소를 보장하지 않습니다. 역학 에너지는 고정된 온도에서 해석해야 하므로, 온도 근사 오차의 전달도 별도입니다. 실제 계산에는 수치 적분과 고유값 절단이 있어 정류조건의 잔차와 적분 민감도를 확인했습니다.','',
      '신경망과 변분 원리를 연결하는 배경은 [E와 Yu의 Deep Ritz 논문](https://arxiv.org/abs/1710.00211), 선형탄성 약형은 [Bleyer의 유한요소 해설](https://bleyerj.github.io/comet-fenicsx/intro/linear_elasticity/linear_elasticity.html)을 참고했습니다. 여기서는 Deep Ritz의 신경망 재학습을 그대로 수행하지 않고 저장된 예측과 명시적 시험함수의 선형 계수를 구합니다.','',
      '```mermaid','flowchart LR','    A[Geometry and materials] --> B[Frozen PINO prediction]','    B --> T[Temperature energy stationarity]','    T --> U[Elastic energy stationarity]','    U --> Y[Constitutive recovery of eight fields]','    Y --> F[Independent FEM comparison]','```','',
      '## 선택한 계산 조건과 근거','',
      '| 항목 | 선택값 |','|---|---|','| 전역 함수 | 좌표별 Legendre 8모드 |','| 계면 함수 | 각도 12모드, 반경 함수 5개 |','| 원형 조화함수 보강 | 12모드 |','| 온도 / 역학 계수 수 | 214 / 427 |','| 적분 | 각도 구간별 Gauss 32점, 반경 구간별 20점 |','| 고유값 상대 절단 기준 | 10⁻¹¹ |','| 참조 FEM / 반해상도 FEM | 384·48·96 / 192·24·48 |','| 신규 신경망 학습 | 0회 |','',
      '전역 다항함수는 외부 온도·변위 조건을 만족하도록 마스킹하고, 재료 경계에서 미분이 달라질 수 있는 연속 함수를 보강했습니다. 처음 시험한 좁은 계면 보정만으로는 열유속이 악화되어 원형 조화함수와 신경망 진폭 조정을 추가했습니다. 함수 수는 기존 개발 사례에서 정확도·비용을 확인하여 정했고, 더 큰 공간은 민감도 확인용으로 분리했습니다. 최적 함수 수를 찾았다는 주장은 하지 않습니다.','',
      '적분은 원 내부·외부, 보정 지지영역 끝점, 정사각형 모서리 방향을 분리합니다. 이는 물리 적분점이며 FEM 해·요소·라벨을 보정 계산에 사용하지 않습니다. 행렬의 대각 스케일링과 작은 고유값 절단은 선형계 수치 안정화를 위한 선택입니다. 순수 변분 대조군은 같은 해석 함수들을 사용하되 신경망 방향만 제외하여 213 / 426계수가 됩니다.','',
      '## 비교 범위와 지표','',
      '기존 16개, 명시적 확장 11개, 새 난수 설정 202612032의 12개 형상 및 같은 형상의 물성비 15 사례 12개를 합쳐 **51개 입력**을 평가했습니다. 이전 실험의 새 시험 입력은 이번 설계에서 이미 알려진 자료이므로 새 홀드아웃으로 재사용하지 않았습니다. 새 24개 입력에서 B와 D는 같은 보정기 seed 7·17·27로 짝지었고, 기존 모델·C는 seed 7, 신경망 없는 변분해는 결정론적 계산입니다. 전체는 **351개 평가, 14,040개 직접 대입 성분값**입니다.','',
      r'FEM과 같은 요소 중심에서 면적 가중 상대 L2를 계산합니다: $100\sqrt{\sum A_e\|y_h-y_F\|^2/\sum A_e\|y_F\|^2}$. 계면 주변은 $|d|<0.04$입니다. 응력 노름은 이전 보고서와 같은 $(\sigma_{xx},\sigma_{yy},\sigma_{xy})$의 Euclidean 노름입니다. ±는 사례 평균의 보정 seed 간 표준편차이며, 전체 모델의 독립 재학습이나 신뢰구간이 아닙니다.','']
    for group in GROUPS:
        lines+=['## '+GROUPS[group],'','| 지표 | 기존 (%) | B (%) | C (%) | D: 변분 보정 (%) | 신경망 없는 변분해 (%) |','|---|---:|---:|---:|---:|---:|']
        for key,name in zip(KEYS,NAMES):
            cells=[]
            for model in MODELS:
                v,s=stats(summary,group,model,key); cells.append(f'{100*v:.3f}'+(f' ± {100*s:.3f}' if model in ['global_local','ritz'] and group.startswith('fresh') else ''))
            lines.append('| '+name+' | '+' | '.join(cells)+' |')
        if group.startswith('fresh'):
            lines+=['',f'![{group}](../results/variational_ritz/figures/{group}.png)','',
                '| 지표 | B 대비 오차 감소율 (%) |','|---|---:|']
            for key,name in zip(KEYS,NAMES):
                before=stats(summary,group,'global_local',key)[0]; after=stats(summary,group,'ritz',key)[0]
                lines.append(f'| {name} | {100*(1-after/before):+.1f} |')
        lines.append('')
    lines+=['## 결과의 해석','']
    for group in ['fresh_ID','fresh_OOD15']:
        gain=[]
        for key in ['global_q','global_s','near_q','near_s']:
            old=stats(summary,group,'global_local',key)[0]; new=stats(summary,group,'ritz',key)[0]
            gain.append(f'{dict(zip(KEYS,NAMES))[key]} {100*old:.2f}% → {100*new:.2f}% ({100*(1-new/old):+.1f}% 감소)')
        lines.append('**'+GROUPS[group]+'**: '+', '.join(gain)+'.')
    lines+=['','**왜 달라졌는가.** D는 온도·변위와 열유속·응력을 독립적으로 유지하지 않고 구성식으로 연결합니다. 그 결과 구성식의 어긋남은 수치 정밀도 수준으로 줄고, 에너지 정류조건이 전체 영역의 균형을 결정합니다. 계면의 미분 변화에 맞춘 함수 보강과 불리한 신경망 방향의 진폭 감소가 함께 작용했습니다. 최종 D 대 B 비교는 이 세 변경을 포함하므로 효과 전체를 단일 원인에 귀속하지 않습니다.','',
      '**신경망 자체가 좋아졌다는 뜻인가.** 아닙니다. 가중치는 바뀌지 않았습니다. 신경망 없는 변분해도 상당한 정확도를 보이므로, 큰 개선의 상당 부분은 추가 변분 계산에 기인합니다. 신경망의 순효과는 아래 대조군 차이로 별도 확인해야 합니다. 음수 감소율은 신경망을 더한 D가 더 나빴다는 뜻입니다. 두 변분 방법 사이의 작은 차이는 FEM 격자 민감도와 같은 규모일 수 있으므로, 이 비교만으로 신경망의 순이득을 확정하지 않습니다.','',
      '| 새 입력 범위 | 지표 | 순수 변분해 (%) | D (%) | 순수 변분해 대비 감소율 (%) |','|---|---|---:|---:|---:|']
    for group in ['fresh_ID','fresh_OOD15']:
        for key,name in zip(KEYS,NAMES):
            refv=stats(summary,group,'ritz_only',key)[0]; value=stats(summary,group,'ritz',key)[0]
            lines.append(f'| {GROUPS[group]} | {name} | {100*refv:.3f} | {100*value:.3f} | {100*(1-value/refv):+.1f} |')
    lines+=['','![신경망 기여 진폭](../results/variational_ritz/figures/neural_amplitudes.png)','',
      '진폭이 1보다 작으면 변분 원리가 기존 신경망 예측의 비중을 줄인 것입니다. 이는 네트워크 재학습의 성공 지표가 아니며, 현재 예측에 남은 편향을 보정 계산이 얼마나 받아들였는지를 나타냅니다.','',
      '## 8개 출력 성분','',
      '성분별 분모는 이전 구현과 동일한 장 그룹 노름입니다. 예를 들어 qx와 qy는 모두 열유속 벡터 노름을 분모로 사용하며, 작은 성분 자체로 나누어 퍼센트를 부풀리지 않습니다.','',
      '| 입력 범위 | 성분 | B (%) | D (%) |','|---|---|---:|---:|']
    for group in ['fresh_ID','fresh_OOD15']:
        for field in channels:
            key='global_T' if field=='T' else 'global_'+field+'_sc'
            lines.append(f'| {GROUPS[group]} | {field} | {100*stats(summary,group,"global_local",key)[0]:.3f} | {100*stats(summary,group,"ritz",key)[0]:.3f} |')
    lines+=['','## 실제 장과 차이','',
      '새 범위 밖 집합의 첫 사례를 미리 지정했습니다. B와 D는 seed 7입니다. 물리장은 FEM 기준의 공통 범위, 차이는 모든 표시 모델의 최대 절댓값에 따른 공통 대칭 범위를 사용합니다. 백분위수 절단은 하지 않습니다.','']
    for block in ['thermal','mechanical']:
        lines += [f'![{block} fields](../results/variational_ritz/figures/fields_{block}.png)','',f'![{block} differences](../results/variational_ritz/figures/errors_{block}.png)','']
    lines+=['## 비용과 남은 한계','','![추가 계산비용](../results/variational_ritz/figures/online_cost.png)','',
      'D는 입력마다 두 에너지 행렬을 조립하고 계수를 풉니다. 그림은 같은 CPU 환경에서 측정한 실제 시간이며 GPU·CPU 학습속도 비교가 아닙니다. D의 준비 시간에는 B의 기존 계수 계산도 포함하며, 모든 방법에서 최초 가중치 로딩과 평가용 FEM 해석 시간은 제외합니다. 전장 평가 시간은 같은 FEM 요소 중심 집합에 8개 성분을 계산한 시간입니다. 별도 신경망 학습은 없지만 이전 PINO의 학습비용이 사라지는 것은 아닙니다. D의 큰 시험공간은 기존 8개 보정 계수보다 비싸므로, 이 결과를 FNO의 계산속도까지 개선했다고 해석하면 안 됩니다.','',
      '**계면 전달조건은 약형입니다.** 온도·변위의 연속성과 외부 본질 경계조건은 유지하지만, 계면 법선 열유속·표면력이 점별로 정확히 연속이라는 기존 혼합 모델의 성질은 D에서 보장하지 않습니다. 아래는 새 입력 24개와 모든 평가 seed에서의 최대 절댓값이며 무차원 값입니다. 평균 FEM 오차가 작아져도 이 한계가 없어지지는 않습니다.','',
      '| 모델 | 법선 열유속 점프 | 표면력 점프 | 외부 qy | 외부 전단응력 |','|---|---:|---:|---:|---:|']
    for model in ['global_local','ritz','ritz_only']:
        sub=[r for r in raw if r['model']==model and r['group'].startswith('fresh')]
        lines.append('| '+MODEL_LABELS_KO[model]+' | '+' | '.join(f'{max(float(r[k]) for r in sub):.4g}' for k in ['jump_qn','jump_tn','bc_qy','bc_sxy'])+' |')
    lines+=['','### 적분·시험공간 민감도','',
      '기존 ID_000/OOD15_000에서만 수행한 추가 확인입니다. 새 홀드아웃을 보면서 설정을 고르지 않았습니다.','',
      '| 사례 | 설정 | T (%) | q (%) | u (%) | 응력 (%) | 계면 q (%) | 계면 응력 (%) |','|---|---|---:|---:|---:|---:|---:|---:|']
    for row in read(RUN/'sensitivity/sensitivity.csv'):
        lines.append('| '+row['case']+' | '+row['setting']+' | '+' | '.join(f'{100*float(row[k]):.3f}' for k in KEYS)+' |')
    lines+=['','격자를 조밀하게 한 FEM과 반해상도 FEM의 차이는 참해 오차의 엄밀한 상한이 아닙니다. 작은 모델 오차는 이 민감도와 함께 읽어야 합니다.','',
      '| 지표 | 새 범위 안 평균 (%) | 새 물성비 15 평균 (%) | 전체 사례 최댓값 (%) |','|---|---:|---:|---:|']
    for key,name in zip(KEYS,NAMES):
        means=[100*np.mean([float(r[key]) for r in refs if r['group']==g]) for g in ['fresh_ID','fresh_OOD15']]
        lines.append(f'| {name} | {means[0]:.3f} | {means[1]:.3f} | {100*max(float(r[key]) for r in refs):.3f} |')
    lines+=['','## 재현과 자료','',
      '```bash','python scripts/validate_variational_ritz.py','python experiments/variational_ritz/evaluate.py --output runs/my_ritz','python experiments/variational_ritz/sensitivity.py','python experiments/variational_ritz/report.py','```','',
      '[실행 결과가 포함된 노트북](../notebooks/Variational_Ritz_PINO.ipynb) · [전체 사례 지표](../results/variational_ritz/per_case.csv) · [직접 대입값](../results/variational_ritz/point_values.csv) · [설정](../configs/variational_ritz.json)','',
      '원본 소스·이전 실험의 가중치와 수치 자료는 변경하지 않았습니다. 새 결과에는 계수, 실행 소스·가중치 해시, 모든 사례 지표와 실패했던 개발 비교도 보존합니다. 적용 범위는 단일 원형 개재물·선형 단방향 열탄성·동일 외부 조건입니다. 다음 단계는 전달조건을 더 엄밀하게 만족하는 변분 공간과 계산량 축소를 검토하는 것입니다.','',
      '최초 전체 계산 revision은 bcdcad5입니다. 최종 검증에서 절댓값 함수의 한쪽 미분 지정과 자동미분의 분기가 다른 문제를 수정한 뒤, 150개 변분 결과의 계면 진단 6개와 그 요약만 다시 계산했습니다. 일반 장 계산 분기는 동일하며, 각 결과에서 129개 점의 수정 전후 예측이 비트 단위로 같음을 확인했습니다. 저장 계수·장 배열·FEM 비교 오차·직접 대입값·시간은 유지했습니다. 수정 전 자료, 소스 차이, 변경한 진단과 해시는 [진단 갱신 기록](../results/variational_ritz/diagnostic_refresh/manifest.json)에 보존합니다.','',
      '독립 검토에서 원 중심의 극좌표 미분 예외를 추가로 수정했습니다. r/R < 10⁻⁸에서는 내부 조화함수의 Cartesian 다항식 표현을 사용합니다. 51개 입력의 저장 장·직접 대입·FEM 비교·적분·계수 추정·잔차 평가 위치가 모두 이 작은 영역 밖임을 확인했으므로 게시 비교 수치는 유지됩니다. 중심의 열유속·응력은 온도·변위의 독립 유한차분과 일치합니다. [중심점 수정 검증](../results/variational_ritz/center_correction/manifest.json)에 원 소스·변경·검증 위치를 보존했고, 노트북에는 정확한 중심점 대입도 포함했습니다. 기록된 시간은 최초 비교 실행의 실측값이며, 새 실행은 두 수정이 포함된 코드로 전체 과정을 수행합니다.','']
    (ROOT/'docs/VARIATIONAL_RITZ_KO.md').write_text('\n'.join(lines),encoding='utf-8',newline='\n')
    intro=['## 두 번째 개선 · Chapter 4 변분법','',
      '**추가 학습 없이, 예측값에 에너지 정류조건을 적용하는 보정 D를 추가했습니다.** MAS560 실라버스의 10–11주차 변분법을 기존 무차원화와 연결하고, 직접 유도한 선형계로 온도·변위를 보정합니다. 열유속·응력은 구성식에서 계산합니다. 기존 B와 동일 입력·참조 FEM으로 비교한 결과입니다.','',
      '| 지표 | 범위 안 B (%) | 범위 안 D (%) | 물성비 15 B (%) | 물성비 15 D (%) |','|---|---:|---:|---:|---:|']
    for key,name in zip(KEYS,NAMES):
        intro.append('| '+name+' | '+' | '.join(f'{100*stats(summary,g,m,key)[0]:.3f}' for g in ['fresh_ID','fresh_OOD15'] for m in ['global_local','ritz'])+' |')
    intro+=['','새 입력은 범위 안 12개와 같은 형상의 물성비 15인 12개이며, B와 D는 보정기 seed 7·17·27의 평균입니다. 기존·확장 입력까지 합치면 **51개 입력, 351개 평가, 14,040개 직접 대입 성분값**입니다. 앞선 실험과 새 입력 난수 설정이 다르므로 보고서 간 평균을 직접 연결하지 않습니다.','',
      '**개선의 해석.** 기존 가중치는 고정되어 있습니다. 신경망 없는 변분해도 높은 정확도를 보여, 큰 개선의 상당 부분은 추가 물리 계산에서 옵니다. 신경망 기여 진폭, 대조군과의 차이, 실패했던 설정까지 보고서에 공개했습니다. 입력마다 선형계를 푸는 비용이 늘고, 법선 열유속·표면력 연속은 약형으로만 만족하므로 점별 계면 점프가 남습니다.','',
      '![Chapter 4 comparison](results/variational_ritz/figures/fresh_OOD15.png)','',
      '[수학적 도출과 결과 해석](docs/VARIATIONAL_RITZ_KO.md) · [실행 결과를 포함한 노트북](notebooks/Variational_Ritz_PINO.ipynb) · [전체 비교값](results/variational_ritz/per_case.csv)','',
      '기존 색상을 유지하고 D는 빨강, 신경망 없는 변분해는 갈색으로 구분합니다. 두 방법 모두 추론 단계의 에너지 계산이며 새 GPU 학습 결과가 아닙니다.']
    readme=ROOT/'README.md'; body=readme.read_text(encoding='utf-8')
    start='<!-- VARIATIONAL_RITZ_START -->'; end='<!-- VARIATIONAL_RITZ_END -->'
    assert body.count(start)==body.count(end)==1
    before,rest=body.split(start); _,after=rest.split(end)
    readme.write_text(before+start+'\n'+'\n'.join(intro)+'\n'+end+after,encoding='utf-8',newline='\n')
    print('Generated Chapter 4 report and eight figures from completed evidence.')


if __name__=='__main__': main()
