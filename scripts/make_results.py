"""Regenerate publication figures and Korean result tables from recorded CSV/JSON."""
import csv
from datetime import datetime
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plot_style import MODEL_COLORS, apply_style

ROOT = Path(__file__).resolve().parents[1]
RUN, BASE = ROOT/'results/gpu_10x', ROOT/'results/baseline_cpu'
OUT = ROOT/'docs/figures'
METRICS = [('global_T','Global T'), ('global_q','Global q'), ('near_q','Interface q'),
           ('global_u','Global u'), ('global_s','Global stress'), ('near_s','Interface stress')]
NAMES = ['thermal_low','thermal_high','thermal_basis','mech_low','mech_high','mech_basis']

def csv_rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream: return list(csv.DictReader(stream))

def load(path): return json.loads(path.read_text(encoding='utf-8'))

def main():
    if load(RUN/'status.json')['status'] != 'completed': raise RuntimeError('Do not publish incomplete results')
    OUT.mkdir(parents=True,exist_ok=True)
    current, baseline = csv_rows(RUN/'summary.csv'), csv_rows(BASE/'summary.csv')
    cur = {(r['group'],r['model']):r for r in current}
    old = {(r['group'],r['model']):r for r in baseline}
    history, timings = load(RUN/'training_history.json'), load(RUN/'training_seconds.json')
    apply_style()
    fig,axes=plt.subplots(2,3,figsize=(12,6.6),layout='constrained')
    for ax,name in zip(axes.flat,NAMES):
        y=np.array(history[name]); x=np.arange(1,len(y)+1)
        cumulative=np.concatenate(([0.],np.cumsum(y)))
        start=np.maximum(0,x-250); mean=(cumulative[x]-cumulative[start])/(x-start)
        color=MODEL_COLORS['proposed' if name.endswith('basis') else name.rsplit('_',1)[1]]
        ax.semilogy(x,y,color=color,alpha=.2,lw=.45,label='Recorded loss',rasterized=True)
        ax.semilogy(x,mean,color=color,lw=1.6,label='250-step moving mean')
        ax.set_title(name.replace('_',' ').title(),loc='left',fontsize=11)
        ax.set_xlabel('Iteration'); ax.set_ylabel('Query MSE' if name.endswith('basis') else 'FOSLS')
        ax.grid(axis='y',alpha=.15); ax.set_xlim(1,len(y))
    # Raw and moving-average curves use opacity, preserving each model's color.
    fig.suptitle('Actual GPU training histories | seed 7 | 140,000 iterations',fontsize=15,fontweight='bold')
    fig.savefig(OUT/'training_curves.png',dpi=180); plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(11.6,5.7))
    fig.subplots_adjust(left=.105,right=.985,bottom=.115,top=.76,wspace=.43)
    shared_max=max(100*float(rows[group,'proposed'][key+'_mean']) for rows in [cur,old] for group in ['ID','OOD15'] for key,_ in METRICS)
    for ax,group in zip(axes,['ID','OOD15']):
        yy=np.arange(len(METRICS)); a=[100*float(old[group,'proposed'][k+'_mean']) for k,_ in METRICS]
        b=[100*float(cur[group,'proposed'][k+'_mean']) for k,_ in METRICS]
        ax.barh(yy-.18,a,height=.33,color=MODEL_COLORS['proposed'],alpha=.4,hatch='//',label='Earlier budget: Base 3,000 / Correction 1,000 steps')
        ax.barh(yy+.18,b,height=.33,color=MODEL_COLORS['proposed'],label='Extended budget: Base 30,000 / Correction 10,000 steps')
        for values,offset in [(a,-.18),(b,.18)]:
            for yi,v in zip(yy,values): ax.text(v+max(a+b)*.015,yi+offset,f'{v:.2f}',va='center',fontsize=9)
        ax.set_yticks(yy,[label for _,label in METRICS]); ax.invert_yaxis()
        ax.set_xlim(0,shared_max*1.23); ax.set_xlabel('Mean relative error (%)'); ax.set_title(group+' | Proposed',loc='left')
        ax.grid(axis='x',alpha=.15); ax.set_axisbelow(True)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,frameon=False,loc='upper center',bbox_to_anchor=(.5,.92),ncol=2,fontsize=9)
    fig.suptitle('FEM comparison by training budget',y=.985,fontsize=15,fontweight='bold')
    fig.savefig(OUT/'budget_comparison.png',dpi=180); plt.close(fig)

    lines=['# 기준 실험: R3 학습량 확대 결과','',
           '추가 개선안의 비교와 해석은 [전체 영역·계면 보정 보고서](GLOBAL_INTERFACE_KO.md)에 있습니다. 이 문서는 그 이전 기준 실험을 보존합니다.','', '## 실행 완료 및 검증','']
    state=load(RUN/'status.json'); meta=load(RUN/'metadata.json')
    elapsed=(datetime.fromisoformat(state['completed'])-datetime.fromisoformat(state['started'])).total_seconds()
    lines += [f"실험은 {state['started']}에 시작하여 {state['completed']}에 학습·평가를 모두 완료했습니다. 전체 경과 시간은 {elapsed/60:.1f}분, 기록된 순수 학습 단계 합계는 {sum(timings.values())/60:.1f}분입니다.",'',
              '6개 가중치, 유한한 loss 140,000개, 사례·모델 조합 64개, 그룹 요약 8개와 FEM 격자 비교 16개를 확인했습니다. 요약 평균과 표준편차는 사례별 CSV에서 재계산하여 일치 여부를 검증합니다. 실행 명령은 `python scripts/validate_results.py`입니다.','',
              '## 최종 FEM 대비 오차','',
              '아래 표는 각각 8사례의 상대 오차 산술평균입니다. 모든 열의 단위는 %이며, 낮을수록 FEM 결과와 가깝습니다. 표준편차와 8개 출력 성분의 상세 지표는 원본 CSV에 보존했습니다.','']
    for group in ['ID','OOD15']:
        lines += ['### '+group,'','| Field / region | Low (%) | High (%) | Lift (%) | Proposed (%) |','|---|---:|---:|---:|---:|']
        for key,label in METRICS:
            lines.append('| '+label+' | '+' | '.join(f'{100*float(cur[group,m][key+"_mean"]):.3f}' for m in ['low','high','lift','proposed'])+' |')
        lines.append('')
    lines += ['## 기존 학습량 대비 변화','', '비교 대상은 두 실험의 Proposed 모델입니다. 기존 결과는 CPU 3,000/1,000회, 현재 결과는 GPU 30,000/10,000회입니다. **증가한 오차도 그대로 기재합니다.** 변화율의 음수는 감소, 양수는 증가이며 차이는 %p입니다.','',
              '| Group | Metric | Previous (%) | Current (%) | Change (%) | Difference (%p) |','|---|---|---:|---:|---:|---:|']
    improvements=[]; regressions=[]
    for group in ['ID','OOD15']:
        for key,label in METRICS:
            a=float(old[group,'proposed'][key+'_mean']); b=float(cur[group,'proposed'][key+'_mean']); change=100*(b/a-1)
            lines.append(f'| {group} | {label} | {100*a:.3f} | {100*b:.3f} | {change:+.1f} | {100*(b-a):+.3f} |')
            (improvements if change<0 else regressions).append(f'{group} {label} ({change:+.1f}%)')
    oldcases={(r['case'],r['model']):r for r in csv_rows(BASE/'per_case.csv')}
    maxdelta=max(abs(float(r[k])-float(oldcases[r['case'],r['model']][k])) for r in csv_rows(RUN/'per_case.csv') for k in ['cx','cy','radius','k_ratio','E_ratio'])
    lines += ['', f'두 CSV의 사례별 형상·물성 입력을 대조한 최대 절대 차이는 {maxdelta:.3g}입니다. 비교는 같은 사례 ID와 같은 지표로 수행합니다.', '',
              '**오차가 감소한 항목:** '+', '.join(improvements)+'.','',
              '**오차가 증가한 항목:** '+(', '.join(regressions) if regressions else '없음')+'.','',
              '학습량과 장치·소프트웨어 환경이 동시에 바뀌었습니다. 따라서 위 차이를 학습량 증가만의 효과로 단정할 수 없습니다. 장시간 학습 자체가 모든 장의 FEM 오차 감소를 보장하지 않습니다.','',
              '![학습량 비교](figures/budget_comparison.png)','',
              '## 계면 보정의 효과','', '| Group | Metric | Low (%) | Proposed (%) | Reduction from Low (%) |','|---|---|---:|---:|---:|']
    for group in ['ID','OOD15']:
        for key,label in [('near_q','Interface q'),('near_s','Interface stress')]:
            a=float(cur[group,'low'][key+'_mean']); b=float(cur[group,'proposed'][key+'_mean'])
            lines.append(f'| {group} | {label} | {100*a:.3f} | {100*b:.3f} | {100*(1-b/a):.1f} |')
    mesh=csv_rows(RUN/'reference_mesh.csv'); conv=csv_rows(RUN/'reference_convergence.csv')
    lines += ['', '## FEM reference의 해상도 민감도','',
              f"이번 FEM은 사례당 {int(mesh[0]['elements']):,}개 요소를 사용했습니다. 모델 오차와 별도로, 반해상도 FEM과 현재 FEM의 차이도 저장했습니다.",'',
              '| Metric | Maximum over 16 cases (%) |','|---|---:|']
    for key,label in METRICS: lines.append(f'| {label} | {100*max(float(r[key]) for r in conv):.3f} |')
    lines += ['', '이 차이는 수치 reference의 해상도 민감도이며, PINO 오차의 보장된 하한·상한 또는 통계적 신뢰구간은 아닙니다.','',
              '## 학습 이력과 비용','', '| Network | Iterations | Training (s) | Final recorded loss |','|---|---:|---:|---:|']
    for name in NAMES: lines.append(f'| {name} | {len(history[name]):,} | {timings[name]:.2f} | {history[name][-1]:.6g} |')
    lines += ['', '![실제 학습 loss](figures/training_curves.png)','',
              '색은 보정 방식과 기본모델에 공통으로 대응합니다. 흐린 선은 저장된 loss, 진한 선은 250회 이동평균입니다.','',
              '미니배치와 collocation 점이 달라지므로 loss는 단조 감소하지 않습니다. 마지막 iteration 값 하나를 최적 모델 선정 기준이나 FEM 오차의 대용 지표로 사용하지 않습니다. 이번 실행에는 validation 기반 best checkpoint 선택이 없으며 stage 마지막 가중치를 평가했습니다.','',
              '## 실제 물리장과 차이 그림','', '저장된 가중치와 원래 계수 추정 점으로 각 그룹 첫 사례를 다시 계산하고, 기존 CSV와 수치가 일치하는지 확인한 뒤 공통 색상으로 그렸습니다. 생성 코드는 `scripts/restyle_baseline_figures.py`이며, 원래 결과 파일은 보존했습니다. 물리장은 FEM의 범위, 차이는 0 중심의 공통 대칭 범위를 사용하며 백분위수 절단은 하지 않습니다. 전체 사례의 평가는 CSV에 있습니다.','']
    for group in ['ID','OOD15']:
        lines += [f'### {group}', '', f'![{group} thermal fields](figures/baseline_fields_{group}_thermal.png)','',f'![{group} mechanical fields](figures/baseline_fields_{group}_mech.png)','',f'![{group} thermal differences](figures/baseline_error_{group}_thermal.png)','',f'![{group} mechanical differences](figures/baseline_error_{group}_mech.png)','']
    lines += ['## 해석 범위','', '본 결과는 단일 seed, ID/OOD15 각 8사례, 고정 rank 4 및 level 0 설정에 한정됩니다. 여러 seed에 대한 평균 성능, 형상 OOD 일반화, rank·loss 가중치 최적화, 원 논문 전 사례의 재현 성공을 입증하는 결과는 아닙니다. 다음 실험은 악화된 지표의 사례별 분포와 열/역학 residual 균형을 먼저 확인하고, seed 반복과 rank·sampling 민감도 분석으로 진행하는 것이 적합합니다.','']
    (ROOT/'docs/RESULTS_KO.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Generated two figures and docs/RESULTS_KO.md from actual results.')

if __name__=='__main__': main()
