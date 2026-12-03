"""Render the original study's first ID/OOD cases with the shared figure style.

Original checkpoints, CSVs and archived images remain unchanged. Recomputed field
metrics must agree with the recorded values before any presentation image is saved.
"""
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from plot_style import MODEL_LABELS, FIELD_CMAP, DIFFERENCE_CMAP, apply_style

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments/global_interface'))
from run import load_bases
import mixed_thermoelastic_pino as mx
import interface_basis_pino as core
import benchmark_mixed_thermoelastic as b


def plot_fields(path,ref,ys,chans,error):
    names=([] if error else ['FEM reference'])+[MODEL_LABELS[m] for m in b.MODELS]
    fig,axes=plt.subplots(len(names),len(chans),figsize=(3*len(chans),2.5*len(names)),layout='constrained',squeeze=False)
    for j,c in enumerate(chans):
        truth=ref['Y'][:,c]
        if error:
            values=[ys[m][:,c]-truth for m in b.MODELS]
            limit=max(max(np.abs(v).max() for v in values),1e-9)
            kw=dict(cmap=DIFFERENCE_CMAP,vmin=-limit,vmax=limit)
        else:
            values=[truth]+[ys[m][:,c] for m in b.MODELS]
            kw=dict(cmap=FIELD_CMAP,vmin=truth.min(),vmax=max(truth.max(),truth.min()+1e-9))
        for i,(name,value) in enumerate(zip(names,values)):
            ax=axes[i,j]
            im=ax.tripcolor(ref['xy'][:,0],ref['xy'][:,1],ref['tri'],facecolors=value,rasterized=True,**kw)
            ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(name+': '+mx.ORDER[c],fontsize=9)
        cb=fig.colorbar(im,ax=axes[:,j],location='bottom',shrink=.8,extend='both',
                       label='Prediction - FEM' if error else 'Dimensionless value')
        cb.locator=MaxNLocator(nbins=3); cb.update_ticks()
    fig.suptitle('Shared color limits within each field; '+('signed differences, no percentile clipping' if error else 'limits from FEM'),fontsize=11)
    fig.savefig(path); plt.close(fig)


def main():
    torch.set_num_threads(2); apply_style(); out=ROOT/'docs/figures'; out.mkdir(exist_ok=True)
    cfg=json.loads((ROOT/'configs/gpu_10x.json').read_text())
    with (ROOT/'results/gpu_10x/per_case.csv').open(newline='',encoding='utf-8') as f: old=list(csv.DictReader(f))
    nets=load_bases('cpu',True); maximum=0.
    for group in ['ID','OOD15']:
        cid=group+'_000'; records={r['model']:r for r in old if r['case']==cid}
        av=np.array([float(records['high'][k]) for k in ['cx','cy','radius','k_ratio','E_ratio']])
        a=torch.tensor(av,dtype=torch.float32)[None]
        ref=b.fem_thermoelastic(av,cfg['fem_angle'],cfg['fem_inner'],cfg['fem_outer'],cfg['convention'])
        gen=torch.Generator().manual_seed(cfg['seed']+200000)
        xf=core.sample_points(a,cfg['test_points'],ring=True,generator=gen)
        d=np.linalg.norm(ref['p']-av[:2],axis=1)-av[2]
        good=(d<0)==ref['phase']; near=np.abs(d)<cfg['near_band']; ys={}
        for model in b.MODELS:
            kw=dict(convention=cfg['convention'],ridge=cfg['ridge'],source=cfg['flux_source'])
            if model in ['low','high']:
                p=mx.Predictor(a,nets['thermal_'+model],nets['mech_'+model],mode='base',**kw)
            elif model=='lift':
                p=mx.Predictor(a,nets['thermal_low'],nets['mech_low'],mode='lift',level=max(1,cfg['level']),**kw)
            else:
                p=mx.Predictor(a,nets['thermal_low'],nets['mech_low'],nets['thermal_basis'],nets['mech_basis'],'proposed',cfg['level'],**kw)
                p.fit_thermal(xf);p.fit_mech(xf)
            ys[model]=b.eval_fields(p,ref['p'],cfg['chunk'],True)
            metrics=b.field_metrics(ys[model],ref['Y'],ref['area'],good,near,8)
            for key,value in metrics.items():
                delta=abs(value-float(records[model][key])); maximum=max(maximum,delta)
                assert np.isclose(value,float(records[model][key]),rtol=1e-5,atol=1e-7),(cid,model,key,delta)
        for block,chans in [('thermal',[0,1,2]),('mech',[3,4,5,6,7])]:
            for error in [False,True]:
                plot_fields(out/f'baseline_{"error" if error else "fields"}_{group}_{block}.png',ref,ys,chans,error)
        print('Verified and rendered',cid,flush=True)
    cases=json.loads((ROOT/'configs/extension_cases.json').read_text())
    names=['Homogeneous material','Reference geometry','In-range position','Shifted left','Shifted right',
           'Smaller inclusion','Larger inclusion','In-range conductivity','Higher conductivity','Higher stiffness','Lower conductivity']
    fig,axes=plt.subplots(3,4,figsize=(11,8),layout='constrained')
    for ax,case,title in zip(axes.flat,cases,names):
        cx,cy,r,k,e=case['a']
        ax.add_patch(plt.Circle((.5,.5),.15,fill=False,ls='--',ec='#7b8794',lw=1))
        ax.add_patch(plt.Circle((cx,cy),r,facecolor='#94a3b844',edgecolor='#536174',lw=1.5))
        ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',title=title)
        ax.text(.03,.04,f'k ratio {k:g} | E ratio {e:g}',transform=ax.transAxes,fontsize=8)
    axes.flat[-1].axis('off');fig.savefig(out/'test_geometries.png');plt.close(fig)
    provenance={'source_csv_sha256':hashlib.sha256((ROOT/'results/gpu_10x/per_case.csv').read_bytes()).hexdigest(),
        'maximum_recomputed_metric_difference':maximum,'original_files_modified':False,
        'field_colormap':FIELD_CMAP,'difference_colormap':DIFFERENCE_CMAP,
        'limits':'FEM min/max for fields; common symmetric full error range per column; no percentile clipping',
        'fit_point_seed':cfg['seed']+200000,'cases':['ID_000','OOD15_000']}
    (out/'style_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    print('Maximum original-metric difference:',maximum)


if __name__=='__main__': main()
