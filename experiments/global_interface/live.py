"""Read-only local progress page for the correction ablation (loopback only)."""
import argparse
from datetime import datetime,timezone,timedelta
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import html
import json
from pathlib import Path
import threading
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    try: return json.loads(path.read_text(encoding='utf-8'))
    except (FileNotFoundError,json.JSONDecodeError): return {}


def refresh(run,previous):
    state=read(run/'status.json'); cfg=read(run/'config.json'); ev=read(run/'evaluation/status.json')
    histories=sorted(run.glob('*_seed*/*_history.json'))
    signature=tuple((str(p),p.stat().st_mtime_ns) for p in histories)
    if signature!=previous and histories:
        fig,axes=plt.subplots(1,2,figsize=(12,4.8)); fig.subplots_adjust(top=.72,bottom=.16,wspace=.25)
        colors=['#239b80','#e09135','#9b59b6']; styles=['-','--',':']
        for ax,kind in zip(axes,['thermal','mech']):
            for i,variant in enumerate(cfg['variants']):
                for j,seed in enumerate(cfg['seeds']):
                    vals=read(run/f'{variant}_seed{seed}'/f'{kind}_history.json').get('loss',[])
                    if not vals: continue
                    n=min(100,len(vals)); curve=np.convolve(vals,np.ones(n)/n,'valid')
                    ax.plot(np.arange(len(curve))+n,curve,color=colors[i],ls=styles[j%3],lw=1.8)
            ax.set(xlim=(0,cfg['steps']),yscale='log',xlabel='Optimizer step',ylabel='Physics loss (100-step mean)',title=kind.capitalize())
            ax.grid(alpha=.15); ax.spines[['top','right']].set_visible(False)
        handles=[plt.Line2D([0],[0],color=c,lw=2) for c in colors]+[plt.Line2D([0],[0],color='#555',ls=s) for s in styles]
        labels=['A: High + local','B: + global','C: + conditioning']+[f'Correction seed {s}' for s in cfg['seeds']]
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.98),ncol=3,frameon=False)
        fig.savefig(run/'live_loss.png',dpi=145); plt.close(fig)
    pct=state.get('percent',0); done=state.get('completed_steps',0); total=state.get('total_steps',54000)
    current=' · '.join(str(state.get(k,'')) for k in ['variant','seed','physics'])
    stage=f"{state.get('step',0):,} / {state.get('stage_steps',cfg.get('steps',3000)):,}"
    if state.get('status')=='training_completed': current='학습 완료 · FEM 평가 대기/진행'; stage='모든 학습 단계 완료'
    if ev.get('status')=='completed': current='학습 및 FEM 비교 완료'; stage='51개 입력의 평가 완료'
    stamp=datetime.now(timezone(timedelta(hours=9))).strftime('%Y-%m-%d %H:%M:%S KST')
    page=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta http-equiv="refresh" content="20">
<title>PINO · 전역·계면 보정 실험</title><style>
body{{font-family:Segoe UI,Malgun Gothic,sans-serif;background:#f4f6f8;color:#172b3a;margin:0;padding:38px}}
main{{max-width:1150px;margin:auto}}h1{{font-size:29px;letter-spacing:-.6px}}.sub{{color:#5c6c79;line-height:1.8}}
.card{{background:white;border:1px solid #e2e8ed;border-radius:14px;padding:24px;margin:20px 0}}
.grid{{display:grid;grid-template-columns:1fr 1fr 1fr;gap:25px}}.value{{font-size:29px;font-weight:650;margin:10px 0}}
progress{{width:100%;height:16px;accent-color:#239b80}}img{{width:100%;height:auto}}.tag{{font-size:12px;color:#087f6e;letter-spacing:1px}}
@media(max-width:700px){{body{{padding:18px}}.grid{{grid-template-columns:1fr}}}}</style><main>
<div class="tag">AM PROJECT · GLOBAL / INTERFACE CORRECTION</div><h1>전역·계면 보정 PINO 실험</h1>
<p class="sub">동일한 High 기본 모델에서 A·B·C 구조를 비교합니다. 이 페이지는 학습 파일을 읽기만 합니다.</p>
<div class="card"><div class="grid"><div>학습 진행률<div class="value">{pct:.1f}%</div>{done:,} / {total:,} steps</div>
<div>현재 단계<div class="value" style="font-size:21px">{html.escape(current)}</div>{stage}</div>
<div>FEM 비교<div class="value">{ev.get('percent',0):.1f}%</div>{ev.get('completed_cases',0)} / {ev.get('total_cases',51)} inputs</div></div>
<p><progress value="{pct}" max="100"></progress></p></div>
<div class="card"><h2>학습 loss</h2><p class="sub">색상은 구조, 선 모양은 보정기 초기값입니다. 곡선은 500-step 저장 시점마다 갱신되며, loss 감소가 FEM 오차 감소를 보장하지는 않습니다.</p>
<img src="live_loss.png?v={int(time.time())}" alt="Thermal and mechanical loss histories"></div>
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
