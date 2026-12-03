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

ROOT=Path(__file__).resolve().parents[2]
MODELS=['proposed','high','high_local','global_local','conditioned']
LABELS=['Previous Proposed','High base','A: High + local','B: + global','C: + conditioning']
COLORS=['#7b8794','#3377bb','#239b80','#e09135','#9b59b6']
KEYS=['global_T','global_q','global_u','global_s','near_q','near_s']
TITLES=['Global temperature','Global heat flux','Global displacement','Global stress','Interface heat flux','Interface stress']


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
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':170})
    for group in ['legacy_ID','legacy_OOD15','new_ID','new_OOD15','extension']:
        fig,axes=plt.subplots(2,3,figsize=(12,6.8)); fig.subplots_adjust(top=.78,hspace=.48,bottom=.10,wspace=.3)
        for ax,key,title in zip(axes.flat,KEYS,TITLES):
            means,errs=zip(*[stats(rows,group,m,key) for m in MODELS])
            for j,(v,e) in enumerate(zip(means,errs)):
                ax.bar(j,v,color=COLORS[j],width=.68,yerr=e,capsize=3)
                ax.text(j,v+e+max(means)*.035,f'{v:.2f}',ha='center',fontsize=9)
            ax.set_xticks(range(5),['Prev.','High','A','B','C']); ax.set_ylim(0,max(np.array(means)+errs)*1.25)
            ax.set_title(title,loc='left',fontsize=11); ax.set_ylabel('Relative L2 (%)'); ax.grid(axis='y',alpha=.16); ax.set_axisbelow(True)
        fig.legend([plt.Rectangle((0,0),1,1,color=c) for c in COLORS],LABELS,loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,frameon=False)
        fig.suptitle(f'{group}: mean FEM error | new-model bars: SD of correction-seed means',y=.99,fontsize=12)
        fig.savefig(figs/f'accuracy_{group}.png'); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.6)); fig.subplots_adjust(top=.74,bottom=.16,wspace=.25)
    for ax,kind in zip(axes,['thermal','mech']):
        for variant,col,label in zip(cfg['variants'],COLORS[2:],LABELS[2:]):
            h=json.loads((run/f'{variant}_seed7'/f'{kind}_history.json').read_text())
            v=np.array(h['loss']); width=min(100,len(v)); sm=np.convolve(v,np.ones(width)/width,'valid')
            ax.plot(np.arange(len(v))+1,v,color=col,alpha=.12,lw=.5)
            ax.plot(np.arange(len(sm))+width,sm,color=col,lw=1.8,label=label)
            for item in h['validation']: ax.scatter(item['step'],item['physics_loss'],color=col,s=13,marker='x')
        ax.set(title=kind.capitalize(),xlabel='Correction training step',ylabel='Mean squared physics residual',yscale='log')
        ax.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.92),ncol=3,frameon=False)
    fig.suptitle('Seed 7: actual raw losses, 100-step means; crosses = held-out physics validation',y=.99,fontsize=11)
    fig.savefig(figs/'training_loss.png'); plt.close(fig)
    # Every field is included. Fixed first new OOD case; no visual cherry-picking.
    cid='new_OOD15_000'; rf=np.load(ev/f'field_{cid}_reference.npz'); truth=rf['Y']; a=rf['a']
    selected=['proposed','high','conditioned']; ys=[truth]+[np.load(ev/f'field_{cid}_{m}.npz')['Y'] for m in selected]
    names=['FEM reference','Previous Proposed','High base','C: + conditioning']
    channels=['T','qx','qy','ux','uy','sxx','syy','sxy']
    for block,chans in [('thermal',[0,1,2]),('mechanical',[3,4,5,6,7])]:
        fig,axes=plt.subplots(4,len(chans),figsize=(3*len(chans),10),layout='constrained',squeeze=False)
        for j,c in enumerate(chans):
            lo,hi=np.nanmin(truth[:,c]),np.nanmax(truth[:,c]); hi=max(hi,lo+1e-8)
            for i,y in enumerate(ys):
                ax=axes[i,j]; im=ax.imshow(y[:,c].reshape(100,100).T,origin='lower',extent=(0,1,0,1),vmin=lo,vmax=hi,cmap='turbo')
                ax.add_patch(plt.Circle(a[:2],a[2],fill=False,ec='black',lw=.5)); ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f'{names[i]}: {channels[c]}',fontsize=9)
            fig.colorbar(im,ax=axes[:,j],location='bottom',shrink=.8,label='Dimensionless value',extend='both')
        fig.suptitle(f'{cid}: shared FEM color limits in each column',fontsize=12)
        fig.savefig(figs/f'fields_{block}.png'); plt.close(fig)
        fig,axes=plt.subplots(3,len(chans),figsize=(3*len(chans),8),layout='constrained',squeeze=False)
        for j,c in enumerate(chans):
            errors=[y[:,c]-truth[:,c] for y in ys[1:]]
            bound=max(max(np.nanmax(np.abs(e)) for e in errors),1e-9)
            for i,e in enumerate(errors):
                ax=axes[i,j]; im=ax.imshow(e.reshape(100,100).T,origin='lower',extent=(0,1,0,1),vmin=-bound,vmax=bound,cmap='RdBu_r')
                ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f'{names[i+1]}: {channels[c]}',fontsize=9)
            fig.colorbar(im,ax=axes[:,j],location='bottom',shrink=.8,label='Prediction - FEM')
        fig.suptitle(f'{cid}: signed differences; shared symmetric limits, no percentile clipping',fontsize=11)
        fig.savefig(figs/f'errors_{block}.png'); plt.close(fig)
    comparisons=[]
    for group in ['new_ID','new_OOD15']:
        before=[stats(rows,group,'proposed',k)[0] for k in KEYS]
        after=[stats(rows,group,'conditioned',k)[0] for k in KEYS]
        improved=sum(n<o for n,o in zip(after,before))
        comparisons.append(f'{group}에서 C는 사전에 정한 여섯 평균 지표 중 {improved}개를 개선했습니다. '
            f'전역 변위 오차는 {before[2]:.3f}% → {after[2]:.3f}%, '
            f'계면 열유속은 {before[4]:.3f}% → {after[4]:.3f}%, '
            f'계면 응력은 {before[5]:.3f}% → {after[5]:.3f}%입니다.')
    lines=['# High 기반 전역·계면 보정 실험','',
      '## 주요 결과','',*sum(([t,''] for t in comparisons),[]),
      '아래 비교는 새 24개 시험 입력에서 기존 Proposed와 새 모델을 같은 FEM 기준으로 평가한 결과입니다. 이 요약의 개선 개수는 통계적 유의성 판정이 아니며, 각 지표의 크기와 seed 편차를 함께 봐야 합니다. A·B 결과와 모든 악화 항목도 본문 표에 포함했습니다.','',
      '## 실험 목적과 비교 조건','',
      '기존 Proposed의 국소 보정은 계면에서 떨어진 영역의 오차를 수정할 수 없습니다. 이번 실험은 저장된 High 기본 모델을 고정하고, 계면 보정(A), 전역 보정 추가(B), 형상·물성 조건화(C)를 실제로 학습하여 비교합니다. 원본 코드와 이전 가중치는 그대로 보존했습니다.','',
      r'$$\widehat{\mathbf y}(\mathbf a,\mathbf x)=\mathbf y_{\mathrm{High}}(\mathbf a,\mathbf x)+\sum_j c_j^g\boldsymbol\psi_j^g(\mathbf a,\mathbf x)+w(d)\sum_j c_j^\ell\boldsymbol\psi_j^\ell(\mathbf a,\mathbf x).$$','',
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
      r'$$e_G=100\sqrt{\frac{\sum_{e\in G} A_e\|\widehat{\mathbf y}_e-\mathbf y_e^{\mathrm{FEM}}\|_2^2}{\sum_{e\in G} A_e\|\mathbf y_e^{\mathrm{FEM}}\|_2^2}}\;[\%].$$','',
      '장별 T, q=(qx,qy), u=(ux,uy), stress=(sxx,syy,sxy)를 평가하며 기존 지표와 같은 응력 성분 노름을 유지합니다. 계면 영역은 |d| < 0.04입니다. 각 seed의 사례 평균을 먼저 계산한 뒤 seed 간 평균을 냅니다. ±는 사례 변동이 아니라 **보정 seed별 평균의 표준편차**입니다. 기존 두 모델은 한 seed이므로 ±가 없습니다.','']
    for group in ['legacy_ID','legacy_OOD15','new_ID','new_OOD15','extension']:
        lines += ['## '+group,'','| Field / region | Previous Proposed (%) | High (%) | A (%) | B (%) | C (%) |','|---|---:|---:|---:|---:|---:|']
        for key,title in zip(KEYS,TITLES):
            cells=[]
            for model in MODELS:
                mean,sd=stats(rows,group,model,key)
                cells.append(f'{mean:.3f}'+(f' ± {sd:.3f}' if model in cfg['variants'] else ''))
            lines.append('| '+title+' | '+' | '.join(cells)+' |')
        lines += ['',f'![{group}](../results/global_interface/figures/accuracy_{group}.png)','']
    lines += ['## 기존 Proposed 대비 변화','',
       '아래 변화율은 (C − 이전 Proposed) / 이전 Proposed × 100입니다. 음수는 오차 감소, 양수는 증가입니다. 오차가 증가한 항목도 모두 포함합니다.','',
       '| Group | Metric | Previous (%) | C (%) | Change (%) |','|---|---|---:|---:|---:|']
    for group in ['legacy_ID','legacy_OOD15','new_ID','new_OOD15']:
        for key,title in zip(KEYS,TITLES):
            old,_=stats(rows,group,'proposed',key); new,_=stats(rows,group,'conditioned',key)
            lines.append(f'| {group} | {title} | {old:.3f} | {new:.3f} | {100*(new-old)/old:+.1f} |')
    inherited=json.loads((ROOT/'results/gpu_10x/training_seconds.json').read_text())
    lines += ['','전체 장·계면 장, 8개 성분, 물리 잔차, 경계·계면 조건과 추론 시간의 모든 집계는 [seed별 전체 지표](../results/global_interface/evaluation/summary_by_seed.csv)와 [seed 평균·표준편차](../results/global_interface/evaluation/summary_across_seeds.csv)에 포함하며 Low도 보존했습니다. 확장 집합 평균은 서로 다른 입력 유형이 섞인 기술통계이므로, 개별 사례도 함께 확인해야 합니다.','',
       '## 학습 과정과 계산 비용','',
       f'재사용한 High 기본 모델의 기존 학습 시간은 열 {inherited["thermal_high"]:.2f} s + 역학 {inherited["mech_high"]:.2f} s = {inherited["thermal_high"]+inherited["mech_high"]:.2f} s입니다. 아래는 그 이후에 추가된 비용입니다.','',
       '![Loss](../results/global_interface/figures/training_loss.png)','',
       '| Variant | Seed | Physics | Selected step | Added training (s) | Parameters |','|---|---:|---|---:|---:|---:|']
    for variant in cfg['variants']:
        for seed in cfg['seeds']:
            for kind in ['thermal','mech']:
                m=json.loads((run/f'{variant}_seed{seed}'/f'{kind}_completed.json').read_text())
                lines.append(f'| {variant} | {seed} | {kind} | {m["selected_step"]} | {m["seconds"]:.1f} | {m["parameters"]} |')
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
