"""Paired Ritz/PINO comparisons, fresh holdout, no-neural control and saved evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ROOT/'experiments/global_interface'))
from experiments.variational_ritz.solver import RitzPredictor,AnalyticPrior
from experiments.global_interface.run import load_bases,make_basis,predictor,digest
from experiments.global_interface.evaluate import cases_for,summarize,reference_sensitivity
from experiments.global_interface.evidence import pin_manifest,save_json,save_case,load_case
import mixed_thermoelastic_pino as mx
import interface_basis_pino as core
import benchmark_mixed_thermoelastic as b
sys.path.insert(0,str(ROOT/'scripts'))
from check_extension import fem_at_points,analytic


def make_cases(cfg):
    previous=json.loads((ROOT/'results/global_interface/config.json').read_text())
    cases=cases_for(previous)[:27]
    gen=torch.Generator().manual_seed(cfg['heldout_seed'])
    aa=mx.sample_cases(cfg['heldout_cases'],'cpu',generator=gen).numpy().astype(float)
    for group in ['fresh_ID','fresh_OOD15']:
        for i,value in enumerate(aa):
            a=value.copy()
            if group=='fresh_OOD15': a[3:]=15.
            cases.append(dict(id=f'{group}_{i:03d}',group=group,a=a.tolist()))
    return cases


def models_for(case,cfg):
    models=[('proposed',7),('global_local',7),('conditioned',7),('ritz',7),('ritz_only',0)]
    if case['group'].startswith('fresh_'):
        models += [(m,s) for s in cfg['correction_seeds'] if s!=7 for m in ['global_local','ritz']]
    return models


def load_models():
    nets=load_bases('cpu',True); bases={}
    oldcfg=json.loads((ROOT/'results/global_interface/config.json').read_text())
    for variant,seed in [('global_local',7),('global_local',17),('global_local',27),('conditioned',7)]:
        pair=[]
        for kind in ['thermal','mech']:
            net=make_basis(kind,variant,oldcfg,'cpu')
            net.load_state_dict(torch.load(ROOT/'results/global_interface'/f'{variant}_seed{seed}'/f'{kind}_best.pt',weights_only=True))
            net.eval().requires_grad_(False); pair.append(net)
        bases[variant,seed]=pair
    return nets,bases


def make_prior(a,model,seed,xf,nets,bases):
    if model=='proposed':
        P=mx.Predictor(a,nets['thermal_low'],nets['mech_low'],nets['thermal_basis'],nets['mech_basis'],'proposed',0)
    else: P=predictor(a,nets,*bases[model,seed])
    P.fit_thermal(xf); P.fit_mech(xf)
    return P


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/variational_ritz.json')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/variational_ritz')
    parser.add_argument('--resume',action='store_true'); parser.add_argument('--limit',type=int)
    args=parser.parse_args(); cfg=json.loads(args.config.read_text()); out=args.output.resolve()
    if out.exists() and not args.resume: raise FileExistsError('Use a fresh folder or --resume')
    out.mkdir(parents=True,exist_ok=True); (out/'cases').mkdir(exist_ok=True); (out/'coefficients').mkdir(exist_ok=True)
    torch.set_num_threads(2); cases=make_cases(cfg)
    if args.limit: cases=cases[:args.limit]
    sources=['experiments/variational_ritz/solver.py','experiments/variational_ritz/evaluate.py',
        'experiments/global_interface/model.py','experiments/global_interface/run.py','experiments/global_interface/evaluate.py',
        'src/mixed_thermoelastic_pino.py','src/interface_basis_pino.py','src/benchmark_mixed_thermoelastic.py',
        'src/benchmark_interface_pino.py','scripts/check_extension.py']
    weights=list((ROOT/'results/gpu_10x').glob('*.pt'))
    for variant,seed in [('global_local',7),('global_local',17),('global_local',27),('conditioned',7)]:
        weights+=list((ROOT/'results/global_interface'/f'{variant}_seed{seed}').glob('*_best.pt'))
    manifest=dict(config=cfg,cases=cases,source_sha256={s:digest(ROOT/s) for s in sources},
        weight_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in weights},
        torch=torch.__version__,numpy=np.__version__,device='cpu',threads=2,
        protocol='Frozen prior; energy-only online solve; no FEM labels; new seed 202612032; main configuration frozen before fresh tests')
    pin_manifest(out/'provenance.json',manifest)
    save_json(out/'config.json',cfg)
    if (out/'metadata.json').exists():
        meta=json.loads((out/'metadata.json').read_text())
        if meta['status']=='completed':
            for case in cases: load_case(out/'cases'/f'{case["id"]}.json',case['id'],models_for(case,cfg))
            print('Complete run preserved; no timing/provenance overwritten.',flush=True)
            return
    nets,bases=load_models(); rows=[]; points=[]; refs=[]; start=time.perf_counter()
    cache=ROOT/'runs/global_interface_fem_cache'; cache.mkdir(exist_ok=True)
    for i,case in enumerate(cases):
        cid=case['id']; models=models_for(case,cfg); bundle=out/'cases'/f'{cid}.json'
        if args.resume and bundle.exists():
            saved=load_case(bundle,cid,models); rows+=saved['rows']; points+=saved['points']; refs+=saved['references']; continue
        av=np.asarray(case['a']); a=torch.tensor(av,dtype=torch.float32)[None]
        key=hashlib.sha256(json.dumps([case['a'],cfg['fem']]).encode()).hexdigest()[:20]; f=cache/f'{key}.npz'
        ref_start=time.perf_counter()
        if f.exists():
            with np.load(f) as data: ref={k:data[k] for k in data.files}
        else:
            ref=b.fem_thermoelastic(av,*cfg['fem'],'paper2d'); np.savez_compressed(f,**ref)
        coarse=b.fem_thermoelastic(av,*cfg['coarse_fem'],'paper2d')
        refrow=dict(case=cid,group=case['group'],elements=len(ref['tri']),reference_seconds=time.perf_counter()-ref_start,
                    **reference_sensitivity(coarse,ref,av,cfg['near_band']))
        d=np.linalg.norm(ref['p']-av[:2],axis=1)-av[2]; good=(d<0)==ref['phase']; near=np.abs(d)<cfg['near_band']
        gen=torch.Generator().manual_seed(cfg['fit_seed']+i)
        xf=core.sample_points(a,cfg['test_points'],ring=True,generator=gen)
        xq=core.sample_points(a,cfg['test_points'],ring=True,generator=gen)
        query=np.array([[.17,.23],[.50,.47],[.83,.77],[av[0]+av[2]-.02,av[1]],[av[0]+av[2]+.02,av[1]]])
        truth=fem_at_points(ref,av,query); exact=analytic(query) if cid=='homogeneous' else None
        capture=cid in ['ID_000','fresh_ID_000','fresh_OOD15_000']
        if capture:
            t=np.linspace(.003,.997,100); xx,yy=np.meshgrid(t,t,indexing='ij'); gridxy=np.c_[xx.ravel(),yy.ravel()]
            finder=b.mtri.Triangulation(ref['xy'][:,0],ref['xy'][:,1],ref['tri']).get_trifinder()
            ix=finder(gridxy[:,0],gridxy[:,1]); valid=(ix>=0)&(ref['phase'][np.maximum(ix,0)]==(np.linalg.norm(gridxy-av[:2],axis=1)<av[2]))
            gy=np.full((len(gridxy),8),np.nan); gy[valid]=fem_at_points(ref,av,gridxy[valid])
            np.savez_compressed(out/f'field_{cid}_reference.npz',xy=gridxy,Y=gy,a=av,valid=valid)
        localrows=[]; localpoints=[]; priors={}; diagnostics={}
        for model,seed in models:
            t0=time.perf_counter()
            if model=='ritz_only':
                Q=RitzPredictor(AnalyticPrior(a.double()),dict(cfg,calibrate_neural=False)).fit(); setup=time.perf_counter()-t0
            elif model=='ritz':
                base,base_seconds=priors['global_local',seed]
                Q=RitzPredictor(base,cfg).fit(); setup=base_seconds+time.perf_counter()-t0
            else:
                Q=make_prior(a,model,seed,xf,nets,bases); setup=time.perf_counter()-t0; priors[model,seed]=(Q,setup)
            row=dict(case=cid,group=case['group'],model=model,seed=seed,**dict(zip(['cx','cy','radius','k_ratio','E_ratio'],av)),setup_seconds=setup)
            t0=time.perf_counter(); Y=b.eval_fields(Q,ref['p'],2048,True); row['field_seconds']=time.perf_counter()-t0
            row.update(b.field_metrics(Y,ref['Y'],ref['area'],good,near,8))
            row.update(b.bc_metrics(Q,True)); row.update(b.interface_metrics(Q,True)); row.update(b.residual_metrics(Q,xq.double() if model.startswith('ritz') else xq,True))
            if model.startswith('ritz'):
                diagnostics[f'{model}_seed{seed}']=Q.diagnostics
                row.update(alpha_T=Q.alphaT if model=='ritz' else 0.,alpha_u=Q.alphaU if model=='ritz' else 0.,
                    energy_delta_T=Q.diagnostics['thermal']['energy_change'],energy_delta_u=Q.diagnostics['mech']['energy_change'],
                    stationarity_T=Q.diagnostics['thermal']['stationarity'],stationarity_u=Q.diagnostics['mech']['stationarity'])
                np.savez_compressed(out/'coefficients'/f'{cid}_{model}_seed{seed}.npz',cT=Q.cT.numpy(),cu=Q.cu.numpy(),alphaT=Q.alphaT,alphaU=Q.alphaU)
            else: row.update(alpha_T=1.,alpha_u=1.,energy_delta_T=0.,energy_delta_u=0.,stationarity_T=0.,stationarity_u=0.)
            assert all(math.isfinite(v) for v in row.values() if isinstance(v,(int,float,np.floating)))
            localrows.append(row); yp=b.eval_fields(Q,query,100,True)
            for j,p in enumerate(query):
                for k,field in enumerate(mx.ORDER):
                    record=dict(case=cid,model=model,seed=seed,point=j,x=p[0],y=p[1],field=field,FEM=truth[j,k],PINO=float(yp[j,k]),difference=float(yp[j,k]-truth[j,k]))
                    if exact is not None: record['analytic']=exact[j,k]
                    localpoints.append(record)
            if capture and seed in [0,7]: np.savez_compressed(out/f'field_{cid}_{model}.npz',Y=b.eval_fields(Q,gridxy,2048,True))
            print(cid,model,seed,'T/q/u/s/nearq/nears (%)',*[round(100*row[k],3) for k in ['global_T','global_q','global_u','global_s','near_q','near_s']],flush=True)
        save_json(out/'cases'/f'{cid}_diagnostics.json',diagnostics)
        save_case(bundle,cid,models,localrows,localpoints,[refrow]); rows+=localrows; points+=localpoints; refs.append(refrow)
        b.csv_write(out/'per_case.csv',rows); b.csv_write(out/'point_values.csv',points)
        save_json(out/'status.json',dict(status='evaluating',completed_cases=i+1,total_cases=len(cases),percent=100*(i+1)/len(cases),elapsed_seconds=time.perf_counter()-start))
    b.csv_write(out/'per_case.csv',rows); b.csv_write(out/'point_values.csv',points); b.csv_write(out/'reference_convergence.csv',refs)
    summary=summarize(rows); b.csv_write(out/'summary_by_seed.csv',summary)
    save_json(out/'metadata.json',dict(status='completed',cases=len(cases),rows=len(rows),point_rows=len(points),
        seconds_this_invocation=time.perf_counter()-start,extra_training_steps=0,
        seed_scope='B and B+Ritz: seeds 7,17,27 on fresh cases; other cases and C: seed7; no-neural control: deterministic',
        reference='Independent SciPy P1 FEM, evaluation only',interface_constraint='Weak flux/traction continuity; measured one-sided jumps are retained'))
    save_json(out/'status.json',dict(status='completed',completed_cases=len(cases),total_cases=len(cases),percent=100))


if __name__=='__main__': main()
