"""Generate figures and a Korean report strictly from completed ablation records."""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'scripts'))
from plot_style import MODEL_COLORS, MODEL_LABELS, MODEL_LABELS_KO, FIELD_CMAP, DIFFERENCE_CMAP, GROUP_LABELS, GROUP_LABELS_KO, apply_style
MODELS=['proposed','high','high_local','global_local','conditioned']
LABELS=[MODEL_LABELS[m] for m in MODELS]
COLORS=[MODEL_COLORS[m] for m in MODELS]
KEYS=['global_T','global_q','global_u','global_s','near_q','near_s']
TITLES=['Whole-field temperature','Whole-field heat flux','Whole-field displacement','Whole-field stress','Near-interface heat flux','Near-interface stress']
TITLES_KO=['전체 영역 온도','전체 영역 열유속','전체 영역 변위','전체 영역 응력','재료 경계 주변 열유속','재료 경계 주변 응력']


def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def stats(rows,group,model,key):
    sub=[r for r in rows if r['group']==group and r['model']==model]
    vals=np.array([float(r[key+'_mean'])*100 for r in sub])
    return vals.mean(),vals.std(ddof=1) if len(vals)>1 else 0.


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'results/global_interface')
    p.add_argument('--docs',type=Path,default=ROOT/'docs')
    args=p.parse_args(); run=args.run; ev=run/'evaluation'; docs=args.docs
    meta=json.loads((ev/'metadata.json').read_text()); assert meta['status']=='completed'
    cfg=json.loads((run/'config.json').read_text()); rows=read_csv(ev/'summary_by_seed.csv'); raw=read_csv(ev/'per_case.csv')
    figs=run/'figures'; figs.mkdir(exist_ok=True)
    apply_style()
    for group in ['legacy_ID','legacy_OOD15','new_ID','new_OOD15','extension']:
        fig,axes=plt.subplots(2,3,figsize=(12,6.8)); fig.subplots_adjust(top=.78,hspace=.48,bottom=.10,wspace=.3)
        for ax,key,title in zip(axes.flat,KEYS,TITLES):
            means,errs=zip(*[stats(rows,group,m,key) for m in MODELS])
            for j,(v,e) in enumerate(zip(means,errs)):
                ax.bar(j,v,color=COLORS[j],width=.68,yerr=e,capsize=3)
                ax.text(j,v+e+max(means)*.035,f'{v:.2f}',ha='center',fontsize=9)
            ax.set_xticks(range(5),['Prev.','Base','A','B','C']); ax.set_ylim(0,max(np.array(means)+errs)*1.25)
            ax.set_title(title,loc='left',fontsize=11); ax.set_ylabel('Relative L2 (%)'); ax.grid(axis='y',alpha=.16); ax.set_axisbelow(True)
        fig.legend([plt.Rectangle((0,0),1,1,color=c) for c in COLORS],LABELS,loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,frameon=False)
        fig.suptitle(f'{GROUP_LABELS[group]} | mean FEM error; bars show variation across training seeds',y=.99,fontsize=11)
        fig.savefig(figs/f'accuracy_{group}.png'); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.6)); fig.subplots_adjust(top=.74,bottom=.16,wspace=.25)
    for ax,kind in zip(axes,['thermal','mech']):
        for variant,col,label in zip(cfg['variants'],COLORS[2:],LABELS[2:]):
            h=json.loads((run/f'{variant}_seed7'/f'{kind}_history.json').read_text())
            v=np.array(h['loss']); width=min(100,len(v)); sm=np.convolve(v,np.ones(width)/width,'valid')
            ax.plot(np.arange(len(v))+1,v,color=col,alpha=.12,lw=.5)
            ax.plot(np.arange(len(sm))+width,sm,color=col,lw=1.8,label=label)
            for item in h['validation']: ax.scatter(item['step'],item['physics_loss'],color=col,s=13,marker='x')
        ax.set(title='Heat transfer' if kind=='thermal' else 'Deformation and stress',xlabel='Correction training step',ylabel='Physics-equation mismatch (MSE)',yscale='log')
        ax.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.92),ncol=3,frameon=False)
    fig.suptitle('Seed 7: actual raw losses, 100-step means; crosses = held-out physics validation',y=.99,fontsize=11)
    fig.savefig(figs/'training_loss.png'); plt.close(fig)
    # Every field is included. Fixed first new OOD case; no visual cherry-picking.
    cid='new_OOD15_000'; rf=np.load(ev/f'field_{cid}_reference.npz'); truth=rf['Y']; a=rf['a']
    selected=['proposed','high','conditioned']; ys=[truth]+[np.load(ev/f'field_{cid}_{m}.npz')['Y'] for m in selected]
    names=['FEM reference','Previous interface model','Shared base model','C: Geometry/material-aware']
    channels=['T','qx','qy','ux','uy','sxx','syy','sxy']
    for block,chans in [('thermal',[0,1,2]),('mechanical',[3,4,5,6,7])]:
        fig,axes=plt.subplots(4,len(chans),figsize=(3*len(chans),10),layout='constrained',squeeze=False)
        for j,c in enumerate(chans):
            lo,hi=np.nanmin(truth[:,c]),np.nanmax(truth[:,c]); hi=max(hi,lo+1e-8)
            for i,y in enumerate(ys):
                ax=axes[i,j]; im=ax.imshow(y[:,c].reshape(100,100).T,origin='lower',extent=(0,1,0,1),vmin=lo,vmax=hi,cmap=FIELD_CMAP)
                ax.add_patch(plt.Circle(a[:2],a[2],fill=False,ec='black',lw=.5)); ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f'{names[i]}: {channels[c]}',fontsize=9)
            cb=fig.colorbar(im,ax=axes[:,j],location='bottom',shrink=.8,label='Dimensionless value',extend='both')
            cb.locator=MaxNLocator(nbins=3); cb.update_ticks()
        fig.suptitle(f'{cid}: shared FEM color limits in each column',fontsize=12)
        fig.savefig(figs/f'fields_{block}.png'); plt.close(fig)
        fig,axes=plt.subplots(3,len(chans),figsize=(3*len(chans),8),layout='constrained',squeeze=False)
        for j,c in enumerate(chans):
            errors=[y[:,c]-truth[:,c] for y in ys[1:]]
            bound=max(max(np.nanmax(np.abs(e)) for e in errors),1e-9)
            for i,e in enumerate(errors):
                ax=axes[i,j]; im=ax.imshow(e.reshape(100,100).T,origin='lower',extent=(0,1,0,1),vmin=-bound,vmax=bound,cmap=DIFFERENCE_CMAP)
                ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f'{names[i+1]}: {channels[c]}',fontsize=9)
            cb=fig.colorbar(im,ax=axes[:,j],location='bottom',shrink=.8,label='Prediction - FEM')
            cb.locator=MaxNLocator(nbins=3); cb.update_ticks()
        fig.suptitle(f'{cid}: signed differences; shared symmetric limits, no percentile clipping',fontsize=11)
        fig.savefig(figs/f'errors_{block}.png'); plt.close(fig)
    comparisons=[]
    for group in ['new_ID','new_OOD15']:
        before=[stats(rows,group,'proposed',k)[0] for k in KEYS]
        after=[stats(rows,group,'conditioned',k)[0] for k in KEYS]
        improved=sum(n<o for n,o in zip(after,before))
        comparisons.append(f'{GROUP_LABELS_KO[group]}에서 C는 사전에 정한 여섯 평균 지표 중 {improved}개를 개선했습니다. '
            f'전역 변위 오차는 {before[2]:.3f}% → {after[2]:.3f}%, '
            f'계면 열유속은 {before[4]:.3f}% → {after[4]:.3f}%, '
            f'계면 응력은 {before[5]:.3f}% → {after[5]:.3f}%입니다.')
    lines=['# 계면 보정을 전체 영역으로 확장한 PINO 실험','',
      '## 소개: 첫 개선안은 무엇인가','',
      '기존 방법은 기본 예측값에 재료 경계 주변의 보정만 더했습니다. 첫 개선안은 더 많은 공간 성분을 표현하는 High 기본모델을 공통으로 사용하고, **보정 범위를 재료 경계에서 영역 전체로 확장**하는 것입니다. 재료 경계에서 떨어진 곳에 남는 온도·변위 오차도 줄일 수 있는지 시험했습니다.','',
      'A는 공통 기본모델에 계면 보정만 적용한 비교 기준, B는 전체 영역 보정을 추가한 모델, C는 형상과 물성에 따라 보정 모양도 바꾸는 모델입니다. A→B로 보정 범위 확대를, B→C로 입력 맞춤의 추가 효과를 살펴봅니다.','',
      '| 보고서 용어 | 뜻 |','|---|---|',
      '| 계면 | 두 재료가 만나는 경계 |',
      '| 전체 영역 보정 | 재료 경계에서 떨어진 곳까지 예측값을 수정하는 보정 |',
      '| 형상·물성 맞춤 보정 | 중심 위치·크기·열전도도·탄성계수에 따라 보정 모양을 바꾸는 방식 |',
      '| 기본모델 (High) | 기존에 학습한 12개 공간 모드의 FNO; 이번 학습에서 고정 |',
      '| 보정함수 수 (rank) | 예측값을 수정할 때 조합하는 학습 함수의 개수 |',
      '| 물리 잔차 | 예측값이 지배방정식과 구성식을 얼마나 어기는지 나타내는 값 |',
      '| 학습 초기값 (seed) | 가중치 초기화와 학습점 추출에 쓰는 난수 설정 |',
      '| 학습 범위 안 / 밖 | ID / OOD; 이번 OOD15는 물성비를 학습 상한 10보다 큰 15로 설정 |','',
      '그림의 모델 색은 기존 계면 보정=회색, 공통 기본모델=파랑, A=초록, B=주황, C=보라로 통일했습니다. 물리장 값은 공통 연속 색상표(turbo), FEM과의 부호 있는 차이는 파랑(음수)–흰색(0)–빨강(양수)으로 표시합니다.','',
      '## 주요 결과','',*sum(([t,''] for t in comparisons),[]),
      '아래 비교는 새 24개 시험 입력에서 기존 Proposed와 새 모델을 같은 FEM 기준으로 평가한 결과입니다. 이 요약의 개선 개수는 통계적 유의성 판정이 아니며, 각 지표의 크기와 seed 편차를 함께 봐야 합니다. A·B 결과와 모든 악화 항목도 본문 표에 포함했습니다.','',
      '## 실험 목적과 비교 조건','',
      '기존 Proposed의 국소 보정은 계면에서 떨어진 영역의 오차를 수정할 수 없습니다. 이번 실험은 저장된 High 기본 모델을 고정하고, 계면 보정(A), 전역 보정 추가(B), 형상·물성 조건화(C)를 실제로 학습하여 비교합니다. 원본 코드와 이전 가중치는 그대로 보존했습니다.','',
      '$$',r'\widehat{\mathbf y}(\mathbf a,\mathbf x)=\mathbf y_{\mathrm{High}}(\mathbf a,\mathbf x)+\sum_j c_j^g\boldsymbol\psi_j^g(\mathbf a,\mathbf x)+w(d)\sum_j c_j^\ell\boldsymbol\psi_j^\ell(\mathbf a,\mathbf x).','$$','',
      'A는 전역 합이 없습니다. B는 학습 기저가 공간 좌표만 입력받고, C는 중심·반지름·로그 물성비를 추가 입력받습니다. 국소 항은 계면 양쪽의 온도·변위와 법선 열유속·표면력을 연속으로 유지합니다. 전역 항은 매끄럽고 외부 경계조건을 만족하도록 마스킹됩니다. 각 입력의 계수는 정규화된 QR 최소제곱으로 다시 계산합니다.','',
      '```mermaid','flowchart LR',
      '    A[Geometry and material ratios] --> H[Frozen High operator]',
      '    A --> L[Local interface basis]',
      '    A --> G[Global basis: B and C]',
      '    H --> Q[Physics residual: online QR coefficients]',
      '    L --> Q','    G --> Q',
      '    Q --> Y[Eight mixed output fields]',
      '    Y --> E[Independent FEM evaluation]',
      '    F[Fine FEM: evaluation only] --> E','```','',
      '| 항목 | 설정 |','|---|---|',
      '| 공통 기본 모델 | 기존 seed 7 High, modes 12, 30,000 steps/physics |',
      '| A 기저 차원 | 열·역학 각각 local 4 |',
      '| B / C 기저 차원 | 열·역학 각각 local 4 + global 4 |',
      f'| 추가 학습량 | 각 변형·seed마다 열 {cfg["steps"]:,} + 역학 {cfg["steps"]:,} steps |',
      f'| 보정기 seed | {cfg["seeds"]} |',
      f'| Batch / fit points / query points | {cfg["batch"]} / {cfg["points"]} / {cfg["points"]} |',
      '| 학습 목표 | 물리 잔차 + 기저 다양성; FEM 데이터 사용 없음 |',
      f'| 체크포인트 | {cfg["checkpoint_every"]} steps마다 저장; 독립 물리 잔차로 선택 |',
      f'| FEM mesh | {cfg["fem"]} (각도/내부/외부 분할) |','',
      '**동일 반복 횟수 비교이며 동일 시간·파라미터 수 비교가 아닙니다.** A→B는 전역 보정과 기저 차원 증가가 함께 바뀝니다. 세 seed는 보정기의 초기화와 샘플링만 바꾸며 기본 모델은 공통이므로, 전체 모델의 독립 3회 재학습으로 해석하면 안 됩니다. 이전 Proposed 보정기는 10,000회 학습되었고 이번 보정기는 3,000회 학습되었습니다.','',
      '## 평가 방법','',
      f'총 {meta["cases"]}개 입력에서 {meta["rows"]}개 사례·모델·seed 조합을 평가했습니다. 기존 16사례, 명시적 확장 11사례, 새 ID 12사례와 같은 형상의 물성비 15 OOD 12사례입니다. 새 시험 입력은 체크포인트 선택에 쓰지 않았습니다. 모든 모델에 같은 FEM과 계수 추정 점을 사용했습니다.','',
      '기존 Low·High·Proposed도 이전 평균을 복사하지 않고 같은 점에서 다시 평가했습니다. Proposed의 온라인 QR 계수는 추정 점에 따라 변하므로 이전 보고서 수치와 소폭 다를 수 있습니다. 기존 가중치는 변경되지 않았습니다.','',
      '$$',r'e_G=100\sqrt{\frac{\sum_{e\in G} A_e\|\widehat{\mathbf y}_e-\mathbf y_e^{\mathrm{FEM}}\|_2^2}{\sum_{e\in G} A_e\|\mathbf y_e^{\mathrm{FEM}}\|_2^2}}\;[\%].','$$','',
      '장별 T, q=(qx,qy), u=(ux,uy), stress=(sxx,syy,sxy)를 평가하며 기존 지표와 같은 응력 성분 노름을 유지합니다. 계면 영역은 |d| < 0.04입니다. 각 seed의 사례 평균을 먼저 계산한 뒤 seed 간 평균을 냅니다. ±는 사례 변동이 아니라 **보정 seed별 평균의 표준편차**입니다. 기존 두 모델은 한 seed이므로 ±가 없습니다.','']
    for group in ['legacy_ID','legacy_OOD15','new_ID','new_OOD15','extension']:
        lines += ['## '+GROUP_LABELS_KO[group],'','| 장 / 평가 영역 | 기존 계면 보정 (%) | 기본모델 (%) | A: 계면 보정 (%) | B: 전체 보정 (%) | C: 맞춤 보정 (%) |','|---|---:|---:|---:|---:|---:|']
        for key,title in zip(KEYS,TITLES_KO):
            cells=[]
            for model in MODELS:
                mean,sd=stats(rows,group,model,key)
                cells.append(f'{mean:.3f}'+(f' ± {sd:.3f}' if model in cfg['variants'] else ''))
            lines.append('| '+title+' | '+' | '.join(cells)+' |')
        lines += ['',f'![{group}](../results/global_interface/figures/accuracy_{group}.png)','']
    lines += ['## 8개 출력 성분의 비교','',
      '아래는 전역 영역의 성분별 지표입니다. T는 온도 노름으로, qx·qy는 열유속 벡터 노름으로, ux·uy는 변위 벡터 노름으로, 세 응력 성분은 응력 벡터 노름으로 정규화합니다. 각 성분 자체의 작은 값을 분모로 쓰는 상대오차와 구분합니다. 그룹 노름을 공유하는 이 정의는 기존 코드의 `*_sc` 지표를 그대로 사용한 것입니다.','',
      '| 입력 범위 | 성분 | 기존 계면 보정 (%) | 기본모델 (%) | A (%) | B (%) | C (%) |',
      '|---|---|---:|---:|---:|---:|---:|']
    components=['global_T','global_qx_sc','global_qy_sc','global_ux_sc','global_uy_sc','global_sxx_sc','global_syy_sc','global_sxy_sc']
    for group in ['new_ID','new_OOD15']:
        for key,field in zip(components,channels):
            cells=[]
            for model in MODELS:
                mean,sd=stats(rows,group,model,key)
                cells.append(f'{mean:.3f}'+(f' ± {sd:.3f}' if model in cfg['variants'] else ''))
            lines.append('| '+GROUP_LABELS_KO[group]+' | '+field+' | '+' | '.join(cells)+' |')
    lines += ['','## 기존 Proposed 대비 변화','',
       '아래 변화율은 (C − 이전 Proposed) / 이전 Proposed × 100입니다. 음수는 오차 감소, 양수는 증가입니다. 오차가 증가한 항목도 모두 포함합니다.','',
       '| 입력 범위 | 평가 항목 | 기존 계면 보정 (%) | C: 맞춤 보정 (%) | 오차 변화율 (%) |','|---|---|---:|---:|---:|']
    for group in ['legacy_ID','legacy_OOD15','new_ID','new_OOD15']:
        for key,title in zip(KEYS,TITLES_KO):
            old,_=stats(rows,group,'proposed',key); new,_=stats(rows,group,'conditioned',key)
            lines.append(f'| {GROUP_LABELS_KO[group]} | {title} | {old:.3f} | {new:.3f} | {100*(new-old)/old:+.1f} |')
    effects=[]
    for group in ['new_ID','new_OOD15']:
        av=stats(rows,group,'high_local','global_u')[0]; bv,bs=stats(rows,group,'global_local','global_u'); cv,cs=stats(rows,group,'conditioned','global_u')
        effects.append(f'{GROUP_LABELS_KO[group]}: A {av:.3f}% → B {bv:.3f}%로 변위 오차가 {100*(1-bv/av):.1f}% 감소했습니다. '
            f'C는 {cv:.3f}%로 B 대비 추가 감소율이 {100*(1-cv/bv):.1f}%입니다. '
            f'학습 초기값 간 표준편차는 B {bs:.3f}%p, C {cs:.3f}%p입니다.')
    lines += ['','## 결과의 해석','',
       '**1. 전체 영역 보정은 변위 예측에 도움이 되었습니다.** '+effects[0]+' '+effects[1]+' B의 결과는 계면 밖까지 수정할 수 있게 한 방향이 유용할 수 있음을 보여줍니다. 다만 보정함수 수도 4개에서 8개로 늘었으므로 효과를 보정 범위 확대 하나에만 돌릴 수는 없습니다.','',
       '**2. 형상·물성 맞춤의 추가 이득은 제한적입니다.** C의 평균 변위는 B보다 조금 좋아졌지만, 범위 밖 시험에서 초기값에 따른 변동은 더 컸습니다. 세 초기값으로 얻은 평균 차이만으로 C가 언제나 우세하다고 결론 내리기 어렵습니다.','',
       '**3. 전체 변위 개선이 계면 정확도 개선으로 이어지지는 않았습니다.** 온도·변위와 열유속·응력은 서로 다른 예측장입니다. 특히 이 혼합 모델에서는 각 장을 함께 예측하고 물리식으로 연결하므로, 온도·변위가 정확해져도 열유속·응력이 같은 정도로 정확해지는 것은 아닙니다. 법선 방향 연속조건을 만족하는 것과 FEM 국소값에 가까운 것도 서로 다른 요구입니다.','',
       '전역 변위와 계면 열유속·응력은 서로 다른 평가 대상입니다. 한 항목이 좋아져도 다른 항목까지 개선되었다고 해석할 수 없습니다. 새 기저를 넣지 않은 High 자체의 결과를 함께 제시한 이유는, 기본 모델 선택의 효과와 추가 보정의 효과를 구분하기 위해서입니다.','',
       '기존 Proposed와 A·B·C의 비교에는 Low/High 기본 모델 차이와 보정기 10,000/3,000-step 학습량 차이가 모두 포함됩니다. A→B에는 전역 표현 범위와 기저 차원의 증가가 함께 포함됩니다. B→C는 조건 입력을 추가한 비교이지만 파라미터 수까지 같지는 않습니다. 따라서 각 차이를 단일 설계 요소의 순수한 인과 효과로 단정하지 않습니다.','',
       '가능한 설명으로, QR 계수와 학습 기저가 최소화하는 것은 가중된 물리 잔차이고 보고서의 목표 지표는 FEM 대비 면적 가중 장 오차라는 차이가 있습니다. 제한된 기저 차원에서 여러 잔차 성분을 함께 줄이면 일부 장의 오차가 커질 수 있습니다. 이는 관측된 장별 차이와 양립하는 해석이며, 원인을 분리해 검증한 결과는 아닙니다.','',
       '다음 실험에서는 열유속·응력의 계면 보정 용량과 잔차 성분별 가중을 각각 하나씩 바꾸고, 공통 기본 모델·학습량에서 비교해야 합니다. 이번 결과만으로 더 긴 학습이나 더 큰 모델이 반드시 계면 정확도를 높인다고 주장하지 않습니다.','']
    inherited=json.loads((ROOT/'results/gpu_10x/training_seconds.json').read_text())
    lines += ['','전체 장·계면 장, 8개 성분, 물리 잔차, 경계·계면 조건과 추론 시간의 모든 집계는 [seed별 전체 지표](../results/global_interface/evaluation/summary_by_seed.csv)와 [seed 평균·표준편차](../results/global_interface/evaluation/summary_across_seeds.csv)에 포함하며 Low도 보존했습니다. 확장 집합 평균은 서로 다른 입력 유형이 섞인 기술통계이므로, 개별 사례도 함께 확인해야 합니다.','',
       '## 학습 과정과 계산 비용','',
       f'재사용한 High 기본 모델의 기존 학습 시간은 열 {inherited["thermal_high"]:.2f} s + 역학 {inherited["mech_high"]:.2f} s = {inherited["thermal_high"]+inherited["mech_high"]:.2f} s입니다. 아래는 그 이후에 추가된 비용입니다.','',
       '![Loss](../results/global_interface/figures/training_loss.png)','',
       '| 보정 방식 | 학습 초기값 | 물리 문제 | 선택 반복 | 추가 학습 시간 (s) | 파라미터 수 |','|---|---:|---|---:|---:|---:|']
    for variant in cfg['variants']:
        for seed in cfg['seeds']:
            for kind in ['thermal','mech']:
                m=json.loads((run/f'{variant}_seed{seed}'/f'{kind}_completed.json').read_text())
                lines.append(f'| {MODEL_LABELS_KO[variant]} | {seed} | {"열전도" if kind=="thermal" else "변형·응력"} | {m["selected_step"]} | {m["seconds"]:.1f} | {m["parameters"]} |')
    if (run/'recovery.json').exists():
        recovery=json.loads((run/'recovery.json').read_text())
        training_meta=json.loads((run/'training_metadata.json').read_text())
        invocation_seconds=recovery['initial_invocation_seconds']+training_meta['seconds_this_invocation']
        lines += ['','학습 중 Windows 진행률 파일 교체 오류가 한 번 발생했습니다. '
            f'{recovery["failed_stage"]}의 {recovery["failed_progress_step"]}회 지점에서 중단되어 '
            f'{recovery["resume_step"]}회 optimizer·scheduler·난수 체크포인트로 복구했고 '
            f'{recovery["replayed_steps"]}회를 다시 계산했습니다. 복구 과정에서 모델·목적함수·학습 예산은 바꾸지 않았습니다. '
            '위 학습 시간은 보존된 checkpoint 구간의 누적 실행 시간이며, 실패 후 버려진 계산과 복구 대기 시간은 포함하지 않습니다. '
            '[복구 기록](../results/global_interface/recovery.json)에 초기 실행 시간과 중단·복구 지점을 따로 보존했습니다.','',
            f'기록된 최초 실행과 재개 실행 시간의 합계는 약 {invocation_seconds:.1f} s ({invocation_seconds/3600:.2f} h)입니다. '
            '이 합계는 다시 계산한 구간을 포함하며, 프로세스가 멈춰 있던 수정·복구 대기 시간과 이후 FEM 평가 시간은 제외합니다.','']
    lines += ['','3,000 steps는 세 구조와 세 초기값을 비교하기 위해 정한 추가 학습 예산입니다. 충분한 수렴을 보장하는 기준은 아닙니다. local rank 4는 기존 구조와 같게 유지했고, global rank 4는 전역 보정의 유무를 조사하는 첫 설정입니다. 따라서 이 실험으로 최적 rank나 최적 학습량을 주장하지 않습니다.','',
       '학습 시간은 추가 보정기 시간이며 이전 High 모델 학습 비용을 포함하지 않습니다. GPU를 다른 학습 작업과 공유하여 시간 측정에는 경합이 포함될 수 있습니다. CPU/GPU 속도 우열을 평가한 실험이 아닙니다.','',
       '## 실제 장과 차이 분포','',
       '새 OOD 집합의 첫 번째 사례를 사전에 정해 그렸습니다. 가중치는 seed 7이며 최적 사례나 최적 seed를 고른 그림이 아닙니다. 열 3개와 역학 5개, 총 8개 출력 모두 포함합니다. 장 그림은 FEM 기준으로 열마다 동일한 색 범위를 쓰며 범위 밖 값은 포화됩니다. 차이 그림은 모델 전체의 최대 절댓값을 공통 한계로 사용합니다.','',
       '![Thermal fields](../results/global_interface/figures/fields_thermal.png)','',
       '![Thermal differences](../results/global_interface/figures/errors_thermal.png)','',
       '![Mechanical fields](../results/global_interface/figures/fields_mechanical.png)','',
       '![Mechanical differences](../results/global_interface/figures/errors_mechanical.png)','',
       '## 위치·물성 확장과 직접 대입','',
       f'11개 명시적 확장 사례도 모든 모델로 다시 계산했습니다. [사례별 수치](../results/global_interface/evaluation/per_case.csv)와 [{meta["point_rows"]:,}개 성분별 직접 대입값](../results/global_interface/evaluation/point_values.csv)에 5개 좌표의 FEM/PINO 값과 실제 차이를 저장했습니다. 영에 가까운 성분을 작은 분모로 나눠 과장된 퍼센트를 만들지 않았습니다.','',
       '범위 밖에서 실행된다는 것과 정확도가 유지된다는 것은 다릅니다. 학습 범위는 이전과 동일하며 위치·물성을 넓혀 재학습하지 않았습니다. 단일 원형 개재물·동일 경계조건·선형 열탄성에 한정된 검증입니다.','',
       '반해상도 FEM과 고운 FEM의 비교에서는 온도를 P1 보간하고, 그 온도 차이에 따른 정상 열응력도 보정했습니다. 이 수정은 참조 격자 민감도 계산에만 해당하며, 이전 모델 및 새 모델의 고운 FEM 대비 오차 정의는 같습니다.','',
       '### 확장 사례별 비교','',
       '| Case | Previous q (%) | C q (%) | Previous u (%) | C u (%) | Previous interface stress (%) | C interface stress (%) |',
       '|---|---:|---:|---:|---:|---:|---:|']
    for cid in [c['id'] for c in meta['config']['cases'] if c['group']=='extension']:
        sub=[r for r in raw if r['case']==cid]
        cells=[]
        for key in ['global_q','global_u','near_s']:
            for model in ['proposed','conditioned']:
                v=[float(r[key])*100 for r in sub if r['model']==model]
                cells.append(f'{np.mean(v):.3f}')
        lines.append('| '+cid+' | '+' | '.join(cells)+' |')
    # The fixed figure case, not the final extension-loop variable.
    example=[r for r in read_csv(ev/'point_values.csv') if r['case']=='new_OOD15_000' and int(r['point'])==0 and int(r['seed'])==7]
    lines += ['','### 고정한 첫 새 OOD 사례의 한 좌표에 직접 대입','',
      '장 그림과 같은 new_OOD15_000에서 첫 측정점 (0.17, 0.23)을 사용했습니다. C는 seed 7이며, 모든 수치와 차이는 무차원 실제 값입니다. 이 한 점을 전체 영역의 정확도로 해석하지 않습니다.','',
      f'입력 (cx, cy, R, k 비, E 비) = ({", ".join(f"{v:.6g}" for v in a)}).','',
      '| 성분 | FEM | 기존 계면 보정 | C, 초기값 7 | C − FEM |',
      '|---|---:|---:|---:|---:|']
    for field in channels:
        old=next(r for r in example if r['field']==field and r['model']=='proposed')
        new=next(r for r in example if r['field']==field and r['model']=='conditioned')
        lines.append(f'| {field} | {float(new["FEM"]):.7f} | {float(old["PINO"]):.7f} | {float(new["PINO"]):.7f} | {float(new["difference"]):+.7f} |')
    refrows=read_csv(ev/'reference_convergence.csv')
    lines += ['','### FEM 기준해의 격자 민감도','',
       '각 사례에서 반해상도 해를 고운 격자 평가점으로 보간했습니다. 아래 값은 격자 간 차이의 사례별 최댓값이며 참해 오차의 엄밀한 상한은 아닙니다.','',
       '| Global T (%) | Global q (%) | Global u (%) | Global stress (%) | Interface q (%) | Interface stress (%) |',
       '|---:|---:|---:|---:|---:|---:|','| '+' | '.join(f'{max(float(r[k]) for r in refrows)*100:.3f}' for k in KEYS)+' |','',
       '## 재현','',
       '```bash','python experiments/global_interface/run.py --output runs/my_global_interface',
       'python experiments/global_interface/evaluate.py --run runs/my_global_interface --output runs/my_global_interface/evaluation',
       'python scripts/validate_global_interface.py','```','',
       '마지막 명령은 게시된 results/global_interface의 결과 무결성을 검사합니다. 새 학습 결과를 검사하려면 해당 폴더를 위치 인수로 전달합니다. 체크포인트의 선택 step, 전체 loss, 물리 검증값과 모든 테스트 지표를 보존했습니다.','']
    lines += ['[실행 가능한 Jupyter 노트북](../notebooks/Global_Interface_PINO.ipynb)은 저장된 결과의 검증·비교와 새 입력에서 FEM을 다시 푸는 예제를 포함합니다. 선택적 전체 재학습 셀은 기본적으로 비활성화되어 있습니다.','']
    probe=run/'exploratory_fusion/summary_by_seed.csv'
    if probe.exists():
        lines += ['## 부록: 기존 계면 기저의 재사용 탐색','',
          'A·B의 첫 결과에서 확인된 전역/계면 정확도 차이를 조사하기 위해, 추가 학습 없이 기존 10,000-step local 기저와 B/seed7의 global 기저를 조합했습니다. reuse_local은 High 전체 장을, fused_base는 High의 T·u와 Low의 q·stress를 초기 장으로 사용합니다. 이후 열·역학 QR 계수를 함께 다시 계산합니다.','',
          '**기존 개발 사례 16개만 사용한 탐색입니다.** 본 A·B·C의 동일 추가 학습량 비교와 구분하며, 새 24개 홀드아웃에 대한 검증 결과가 아닙니다. 기존 모델과의 비교에서 전역 변위 개선이 계면 정확도 개선으로 이어지지 않았습니다.','',
          '| Group | Composition | T (%) | q (%) | u (%) | stress (%) | Interface q (%) | Interface stress (%) |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
        for r in read_csv(probe):
            lines.append('| '+r['group']+' | '+r['model']+' | '+' | '.join(f'{float(r[k+"_mean"])*100:.3f}' for k in KEYS)+' |')
        lines += ['','[탐색 원자료](../results/global_interface/exploratory_fusion/per_case.csv) · [실행 코드](../experiments/global_interface/fusion_probe.py)','']
    inv=run/'invariance_probe/thermal_invariance.csv'
    if inv.exists():
        ir=read_csv(inv)
        lines += ['## 부록: 열장의 탄성계수 독립성','',
          '단방향 열탄성 문제에서 열전도도와 형상이 같으면 탄성계수 E를 바꾸어도 열장은 같아야 합니다. 중심 (0.5,0.5), 반지름 0.15, 열전도도비 5에서 E비만 1, 5, 10, 20으로 바꾸고 같은 계수 추정 점과 51×51 측정 격자를 사용했습니다. 아래는 FEM 오차가 아니라 동일 모델의 E비 5 예측 대비 변화량입니다.','',
          '| Model | Maximum T change (%) | Maximum q change (%) | Maximum absolute T difference |',
          '|---|---:|---:|---:|']
        for m in ['high_local','global_local','conditioned']:
            rr=[r for r in ir if r['model']==m]
            lines.append('| '+m+' | '+' | '.join(f'{max(float(r[k]) for r in rr):.6f}' for k in ['T_change_percent','q_change_percent','max_T_difference'])+' |')
        lines += ['','C는 열 기저에도 E를 입력하므로 이 독립성을 구조적으로 보장하지 않습니다. 관측된 작은 변동을 주요 FEM 오차의 원인으로 단정할 수는 없지만, 후속 설계에서는 열 기저의 조건 입력에서 E를 제외해 이 성질을 정확히 보장할 수 있습니다. 이 진단 역시 seed 7에 한정됩니다.','',
          '[민감도 원자료](../results/global_interface/invariance_probe/thermal_invariance.csv) · [재실행 코드](../experiments/global_interface/invariance_probe.py)','']
    (docs/'GLOBAL_INTERFACE_KO.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Generated report and figures:',docs/'GLOBAL_INTERFACE_KO.md')


if __name__=='__main__': main()
