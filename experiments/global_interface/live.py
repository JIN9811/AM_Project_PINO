"""Read-only local progress page for the correction ablation (loopback only)."""
import argparse
import csv
from datetime import datetime,timezone,timedelta
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import html
import json
from pathlib import Path
import threading
import time
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts'))
from plot_style import MODEL_COLORS, MODEL_LABELS, apply_style


def read(path):
    try: return json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError,json.JSONDecodeError): return {}


def refresh(run,previous):
    state=read(run/'status.json'); cfg=read(run/'config.json'); ev=read(run/'evaluation/status.json')
    histories=sorted(run.glob('*_seed*/*_history.json'))
    signature=tuple((str(p),p.stat().st_mtime_ns) for p in histories)
    if signature!=previous and histories:
        apply_style()
        fig,axes=plt.subplots(1,2,figsize=(12,4.8)); fig.subplots_adjust(top=.72,bottom=.16,wspace=.25)
        colors=[MODEL_COLORS[m] for m in cfg['variants']]; styles=['-','--',':']
        for ax,kind in zip(axes,['thermal','mech']):
            for i,variant in enumerate(cfg['variants']):
                for j,seed in enumerate(cfg['seeds']):
                    vals=read(run/f'{variant}_seed{seed}'/f'{kind}_history.json').get('loss',[])
                    if not vals: continue
                    n=min(100,len(vals)); curve=np.convolve(vals,np.ones(n)/n,'valid')
                    ax.plot(np.arange(len(curve))+n,curve,color=colors[i],ls=styles[j%3],lw=1.8)
            ax.set(xlim=(0,cfg['steps']),yscale='log',xlabel='Training step',ylabel='Physics-equation mismatch (100-step mean)',title='Heat transfer' if kind=='thermal' else 'Deformation and stress')
            ax.grid(alpha=.15); ax.spines[['top','right']].set_visible(False)
        handles=[plt.Line2D([0],[0],color=c,lw=2) for c in colors]+[plt.Line2D([0],[0],color='#555',ls=s) for s in styles]
        labels=[MODEL_LABELS[m] for m in cfg['variants']]+[f'Training seed {s}' for s in cfg['seeds']]
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.98),ncol=3,frameon=False)
        fig.savefig(run/'live_loss.png',dpi=145); plt.close(fig)
    pct=state.get('percent',0); done=state.get('completed_steps',0); total=state.get('total_steps',54000)
    current=' · '.join(str(state.get(k,'')) for k in ['variant','seed','physics'])
    stage=f"{state.get('step',0):,} / {state.get('stage_steps',cfg.get('steps',3000)):,}"
    if state.get('status')=='training_completed': current='학습 완료 · FEM 평가 대기/진행'; stage='모든 학습 단계 완료'
    if ev.get('status')=='completed': current='학습 및 FEM 비교 완료'; stage='51개 입력의 평가 완료'
    results=''
    if ev.get('status')=='completed':
        with (run/'evaluation/summary_across_seeds.csv').open(encoding='utf-8',newline='') as f:
            summary={(r['group'],r['model']):r for r in csv.DictReader(f)}
        def val(g,m,k): return 100*float(summary[g,m][k+'_mean'])
        table=[]
        for k,label in [('global_T','온도'),('global_q','열유속'),('global_u','변위'),('global_s','응력'),('near_q','계면 열유속'),('near_s','계면 응력')]:
            table.append('<tr><th>'+label+'</th>'+''.join(f'<td>{val(g,m,k):.2f}</td>' for g in ['new_ID','new_OOD15'] for m in ['proposed','conditioned'])+'</tr>')
        results=f'''<div class="card"><h2>새 입력에서 실제로 확인한 결과</h2>
<p class="sub">학습 범위 안 12개와 범위 밖 물성 12개를 같은 FEM으로 비교했습니다. C는 세 학습 초기값의 평균입니다. 모든 수치는 FEM 대비 오차이며 작을수록 좋습니다.</p>
<div style="overflow-x:auto"><table><tr><th>평가 항목</th><th>범위 안 · 기존 (%)</th><th>범위 안 · C (%)</th><th>범위 밖 · 기존 (%)</th><th>범위 밖 · C (%)</th></tr>{''.join(table)}</table></div>
<h3>이 결과의 의미</h3><p class="sub"><strong>전체 변위는 개선됐지만 재료 경계의 열유속·응력 문제는 남았습니다.</strong>
전체 영역 보정 B는 계면 보정 A보다 변위 오차를 범위 안 {100*(1-val('new_ID','global_local','global_u')/val('new_ID','high_local','global_u')):.1f}%, 범위 밖 {100*(1-val('new_OOD15','global_local','global_u')/val('new_OOD15','high_local','global_u')):.1f}% 줄였습니다.
이는 경계에서 떨어진 영역까지 보정하는 방향이 변위 예측에 유효할 수 있음을 보여줍니다. 형상·물성 맞춤 C가 B에 더한 평균 변위 개선은 각각 {100*(1-val('new_ID','conditioned','global_u')/val('new_ID','global_local','global_u')):.1f}%, {100*(1-val('new_OOD15','conditioned','global_u')/val('new_OOD15','global_local','global_u')):.1f}%로 작았습니다.</p>
<p class="sub">온도·변위와 열유속·응력은 서로 다른 예측장입니다. 물리식의 어긋남을 줄이는 학습이 각 장의 FEM 오차를 같은 비율로 줄이지는 않습니다. 재료 경계의 급격한 변화와 여러 물리식 사이의 균형이 가능한 원인이지만, 이번 비교만으로 원인을 분리해 입증하지는 않았습니다. 다음 개선은 계면 열유속·응력에 집중해야 합니다.</p>
<p class="sub"><a href="https://github.com/JIN9811/AM_Project_PINO/blob/main/docs/GLOBAL_INTERFACE_KO.md">전체 비교 보고서</a> · <a href="https://github.com/JIN9811/AM_Project_PINO/blob/main/notebooks/Global_Interface_PINO.ipynb">재현 노트북</a></p></div>'''
    stamp=datetime.now(timezone(timedelta(hours=9))).strftime('%Y-%m-%d %H:%M:%S KST')
    page=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta http-equiv="refresh" content="20">
<title>PINO · 전역·계면 보정 실험</title><style>
body{{font-family:Segoe UI,Malgun Gothic,sans-serif;background:#f4f6f8;color:#172b3a;margin:0;padding:38px}}
main{{max-width:1150px;margin:auto}}h1{{font-size:29px;letter-spacing:-.6px}}.sub{{color:#5c6c79;line-height:1.8}}
.card{{background:white;border:1px solid #e2e8ed;border-radius:14px;padding:24px;margin:20px 0}}
.grid{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:25px}}.value{{font-size:29px;font-weight:650;margin:10px 0}}
progress{{width:100%;height:16px;accent-color:#239b80}}img{{width:100%;height:auto}}.tag{{font-size:12px;color:#087f6e;letter-spacing:1px}}
table{{width:100%;border-collapse:collapse;font-size:14px}}th,td{{padding:12px;border-bottom:1px solid #e2e8ed;text-align:right}}th:first-child{{text-align:left}}th{{color:#536174}}a{{color:#3377bb}}h3{{margin-top:28px}}
@media(max-width:700px){{body{{padding:18px}}.grid{{grid-template-columns:1fr}}}}</style><main>
<div class="tag">AM PROJECT · GLOBAL / INTERFACE CORRECTION</div><h1>전역·계면 보정 PINO 실험</h1>
<p class="sub"><strong>첫 개선안: 재료 경계에만 적용하던 보정을 영역 전체로 넓힙니다.</strong><br>
공통 기본모델 위에서 A는 계면 보정, B는 전체 영역 보정 추가, C는 형상·물성에 맞춘 보정입니다. 재료 경계에서 떨어진 곳에 남는 예측 오차도 줄일 수 있는지 확인합니다.</p>
<div class="card"><div class="grid"><div>학습 진행률<div class="value">{pct:.1f}%</div>{done:,} / {total:,} steps</div>
<div>현재 단계<div class="value" style="font-size:21px">{html.escape(current)}</div>{stage}</div>
<div>FEM 비교<div class="value">{ev.get('percent',0):.1f}%</div>{ev.get('completed_cases',0)} / {ev.get('total_cases',51)} inputs</div></div>
<p><progress value="{pct}" max="100"></progress></p></div>
<div class="card"><h2>학습 과정: 물리식의 어긋남 (loss)</h2><p class="sub">초록=A 계면 보정, 주황=B 전체 보정 추가, 보라=C 형상·물성 맞춤 보정입니다. 선 모양은 학습 초기값이며, 보고서·노트북에도 같은 색을 씁니다. 물리식의 어긋남이 줄어도 모든 장의 FEM 오차가 함께 줄어드는 것은 아닙니다.</p>
<img src="live_loss.png?v={int(time.time())}" alt="Thermal and mechanical loss histories"></div>
{results}
<p class="sub">{stamp} · 20초마다 새로고침 · 기본 모델과 학습된 가중치는 변경하지 않습니다.</p></main></html>'''
    (run/'live.html').write_text(page,encoding='utf-8')
    return signature


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run',type=Path,default=Path('runs/global_interface')); p.add_argument('--port',type=int,default=8766)
    a=p.parse_args(); run=a.run.resolve()
    if not (run/'config.json').exists(): raise FileNotFoundError('Training config not found')
    handler=partial(SimpleHTTPRequestHandler,directory=str(run))
    server=ThreadingHTTPServer(('127.0.0.1',a.port),handler)
    threading.Thread(target=server.serve_forever,daemon=True).start(); signature=()
    print(f'http://127.0.0.1:{a.port}/live.html',flush=True)
    try:
        while True:
            signature=refresh(run,signature); time.sleep(20)
    finally: server.shutdown()


if __name__=='__main__': main()
