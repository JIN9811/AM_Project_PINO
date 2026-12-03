"""Evaluate original and new models on shared FEM references and shared fit points."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
from model import ROOT, VARIANTS
from run import load_bases, make_basis, predictor, save_json, digest
from evidence import pin_manifest, save_case, load_case
import mixed_thermoelastic_pino as mx
import interface_basis_pino as core
import benchmark_mixed_thermoelastic as b
sys.path.insert(0,str(ROOT/'scripts'))
from check_extension import fem_at_points, analytic


def cases_for(cfg):
    result=[]; seen=set()
    with (ROOT/'results/gpu_10x/per_case.csv').open(newline='',encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['case'] in seen: continue
            seen.add(row['case'])
            a=[float(row[k]) for k in ['cx','cy','radius','k_ratio','E_ratio']]
            result.append(dict(id=row['case'],group='legacy_'+row['group'],a=a))
    extension=json.loads((ROOT/'configs/extension_cases.json').read_text())
    result += [dict(id=c['id'],group='extension',scope=c['scope'],a=c['a']) for c in extension]
    gen=torch.Generator().manual_seed(cfg['heldout_seed'])
    aa=mx.sample_cases(cfg['heldout_cases'],'cpu',generator=gen).numpy().astype(float)
    for i,a in enumerate(aa):
        result.append(dict(id=f'new_ID_{i:03d}',group='new_ID',a=a.tolist()))
        ood=a.copy(); ood[3:]=15
        result.append(dict(id=f'new_OOD15_{i:03d}',group='new_OOD15',a=ood.tolist()))
    return result


def summarize(rows):
    skip={'case','group','model','seed','cx','cy','radius','k_ratio','E_ratio'}
    keys=[k for k in rows[0] if k not in skip]
    result=[]
    for group,model,seed in sorted({(r['group'],r['model'],r['seed']) for r in rows}):
        subset=[r for r in rows if (r['group'],r['model'],r['seed'])==(group,model,seed)]
        row=dict(group=group,model=model,seed=seed,n=len(subset))
        for k in keys:
            vals=np.array([r[k] for r in subset])
            row[k+'_mean']=float(vals.mean()); row[k+'_std_cases']=float(vals.std(ddof=1)) if len(vals)>1 else 0.
        result.append(row)
    return result


def reference_sensitivity(coarse,fine,a,band):
    p=fine['p']; finder=b.mtri.Triangulation(coarse['xy'][:,0],coarse['xy'][:,1],coarse['tri']).get_trifinder()
    ix=finder(p[:,0],p[:,1]); exact=np.linalg.norm(p-np.asarray(a[:2]),axis=1)<a[2]
    good=(ix>=0)&(coarse['phase'][np.maximum(ix,0)]==fine['phase'])&(exact==fine['phase'])
    yc=np.zeros_like(fine['Y']); yc[good]=fem_at_points(coarse,np.asarray(a),p[good])
    near=np.abs(np.linalg.norm(p-np.asarray(a[:2]),axis=1)-a[2])<band
    out={k:v for k,v in b.field_metrics(yc,fine['Y'],fine['area'],good,near,8).items() if not k.endswith('_sc')}
    out['excluded_area_fraction']=float(1-fine['area'][good].sum()/fine['area'].sum())
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'runs/global_interface')
    p.add_argument('--output',type=Path,default=ROOT/'runs/global_interface/evaluation')
    p.add_argument('--seeds',nargs='+',type=int)
    p.add_argument('--variants',nargs='+',choices=VARIANTS)
    p.add_argument('--limit',type=int); p.add_argument('--resume',action='store_true')
    args=p.parse_args(); run=args.run.resolve(); out=args.output.resolve()
    cfg=json.loads((run/'config.json').read_text()); seeds=args.seeds or cfg['seeds']; variants=args.variants or cfg['variants']
    if out.exists() and not args.resume: raise FileExistsError('Select new output or --resume')
    out.mkdir(exist_ok=True,parents=True); torch.set_num_threads(2)
    cases=cases_for(cfg)
    if args.limit: cases=cases[:args.limit]
    evaluation_config=dict(cases=cases,seeds=seeds,variants=variants,training_config=cfg,fem=cfg['fem'],test_points=cfg['test_points'],
        near_band=cfg['near_band'],coarse_fem=cfg['coarse_fem'],ridge=cfg['ridge'],device='cpu',torch=torch.__version__)
    if (out/'evaluation_config.json').exists() and json.loads((out/'evaluation_config.json').read_text())!=evaluation_config:
        raise ValueError('Evaluation resume configuration differs')
    save_json(out/'evaluation_config.json',evaluation_config)
    nets=load_bases('cpu',True); bases={}; fingerprints={}
    for name in b.NETS: fingerprints['original/'+name+'.pt']=digest(ROOT/'results/gpu_10x'/f'{name}.pt')
    for variant in variants:
        for seed in seeds:
            pair=[]
            for kind in ['thermal','mech']:
                folder=run/f'{variant}_seed{seed}'
                if not (folder/f'{kind}_completed.json').exists(): raise RuntimeError(f'Incomplete training: {folder.name}/{kind}')
                net=make_basis(kind,variant,cfg,'cpu')
                file=folder/f'{kind}_best.pt'; net.load_state_dict(torch.load(file,map_location='cpu',weights_only=True))
                net.eval().requires_grad_(False); pair.append(net)
                fingerprints[f'{folder.name}/{file.name}']=digest(file)
            bases[(variant,seed)]=pair
    pin_manifest(out/'provenance.json',dict(config=evaluation_config,weight_sha256=fingerprints,
        evaluation_schema=2,evaluator_sha256=digest(__file__),model_sha256=digest(Path(__file__).with_name('model.py')),
        numerical_sources={name:digest(ROOT/'src'/name) for name in ['mixed_thermoelastic_pino.py','interface_basis_pino.py','benchmark_mixed_thermoelastic.py','benchmark_interface_pino.py']},
        interpolation_sha256=digest(ROOT/'scripts/check_extension.py')))
    rows=[]; pts=[]; refs=[]
    all_models=[('low',7),('high',7),('proposed',7)]+list(bases)
    bundles=out/'cases'; bundles.mkdir(exist_ok=True)
    if args.resume:
        for case in cases:
            path=bundles/f'{case["id"]}.json'
            if path.exists():
                saved=load_case(path,case['id'],all_models)
                rows.extend(saved['rows']); pts.extend(saved['points']); refs.extend(saved['references'])
    completed={(r['case'],r['model'],r['seed']) for r in rows}
    cache=ROOT/'runs/global_interface_fem_cache'; cache.mkdir(exist_ok=True)
    start=time.perf_counter()
    for i,case in enumerate(cases):
        cid=case['id']; av=np.asarray(case['a'],float); a=torch.tensor(av,dtype=torch.float32)[None]
        if all((cid,m,s) in completed for m,s in all_models): continue
        key=__import__('hashlib').sha256(json.dumps([case['a'],cfg['fem']]).encode()).hexdigest()[:20]
        cached=cache/f'{key}.npz'
        if cached.exists():
            with np.load(cached) as f: ref={k:f[k] for k in f.files}
        else:
            ref=b.fem_thermoelastic(av,*cfg['fem'],'paper2d'); np.savez_compressed(cached,**ref)
        if not any(r['case']==cid for r in refs):
            coarse=b.fem_thermoelastic(av,*cfg['coarse_fem'],'paper2d')
            refs.append(dict(case=cid,group=case['group'],elements=len(ref['tri']),**reference_sensitivity(coarse,ref,av,cfg['near_band'])))
        d=np.linalg.norm(ref['p']-av[:2],axis=1)-av[2]
        good=(d<0)==ref['phase']; near=np.abs(d)<cfg['near_band']
        cg=torch.Generator().manual_seed(902000+i)
        xf=core.sample_points(a,cfg['test_points'],ring=True,generator=cg)
        xq=core.sample_points(a,cfg['test_points'],ring=True,generator=cg)
        query=np.array([[.17,.23],[.50,.47],[.83,.77],[av[0]+av[2]-.02,av[1]],[av[0]+av[2]+.02,av[1]]])
        truth=fem_at_points(ref,av,query)
        # Fixed representative cases chosen before looking at new-model errors.
        capture=cid in ['ID_000','OOD15_000','radius_large','new_ID_000','new_OOD15_000']
        grid=np.linspace(.003,.997,100); xx,yy=np.meshgrid(grid,grid,indexing='ij'); gridxy=np.c_[xx.ravel(),yy.ravel()]
        if capture:
            # Avoid representing polygon/analytic-interface slivers as trustworthy FEM points.
            finder=b.mtri.Triangulation(ref['xy'][:,0],ref['xy'][:,1],ref['tri']).get_trifinder()
            ix=finder(gridxy[:,0],gridxy[:,1]); valid=(ix>=0)&(ref['phase'][np.maximum(ix,0)]==(np.linalg.norm(gridxy-av[:2],axis=1)<av[2]))
            gridref=np.full((len(gridxy),8),np.nan); gridref[valid]=fem_at_points(ref,av,gridxy[valid])
            np.savez_compressed(out/f'field_{cid}_reference.npz',xy=gridxy,Y=gridref,a=av,valid=valid)
        for model,seed in all_models:
            if (cid,model,seed) in completed: continue
            t0=time.perf_counter()
            if model in ['low','high']:
                P=mx.Predictor(a,nets['thermal_'+model],nets['mech_'+model],mode='base')
            elif model=='proposed':
                P=mx.Predictor(a,nets['thermal_low'],nets['mech_low'],nets['thermal_basis'],nets['mech_basis'],'proposed',0,ridge=cfg['ridge'])
                P.fit_thermal(xf); P.fit_mech(xf)
            else:
                tb,mb=bases[(model,seed)]; P=predictor(a,nets,tb,mb); P.ridge=cfg['ridge']
                P.fit_thermal(xf); P.fit_mech(xf)
            setup=time.perf_counter()-t0; t0=time.perf_counter(); Y=b.eval_fields(P,ref['p'],8192,True); field_time=time.perf_counter()-t0
            row=dict(case=cid,group=case['group'],model=model,seed=seed,**dict(zip(['cx','cy','radius','k_ratio','E_ratio'],av)),
                setup_seconds=setup,field_seconds=field_time,**b.field_metrics(Y,ref['Y'],ref['area'],good,near,8),
                **b.bc_metrics(P,True),**b.interface_metrics(P,True),**b.residual_metrics(P,xq,True))
            assert all(math.isfinite(v) for v in row.values() if isinstance(v,(float,int,np.floating)))
            rows.append(row); completed.add((cid,model,seed))
            point_y=b.eval_fields(P,query,100,True)
            exact=analytic(query) if cid=='homogeneous' else None
            for j,pnt in enumerate(query):
                for k,field in enumerate(mx.ORDER):
                    r=dict(case=cid,model=model,seed=seed,point=j,x=pnt[0],y=pnt[1],field=field,
                        FEM=truth[j,k],PINO=float(point_y[j,k]),difference=float(point_y[j,k]-truth[j,k]))
                    if exact is not None: r['analytic']=exact[j,k]
                    pts.append(r)
            if capture and seed==7:
                np.savez_compressed(out/f'field_{cid}_{model}.npz',Y=b.eval_fields(P,gridxy,8192,True))
            print(cid,model,seed,'T/q/u/s (%)',*[round(100*row['global_'+k],3) for k in ['T','q','u','s']],flush=True)
        save_case(bundles/f'{cid}.json',cid,all_models,[r for r in rows if r['case']==cid],
                  [r for r in pts if r['case']==cid],[r for r in refs if r['case']==cid])
        save_json(out/'records.json',rows); save_json(out/'points.json',pts); save_json(out/'references.json',refs)
        b.csv_write(out/'per_case.csv',rows); b.csv_write(out/'point_values.csv',pts); b.csv_write(out/'reference_convergence.csv',refs)
        save_json(out/'status.json',dict(status='evaluating',completed_cases=i+1,total_cases=len(cases),percent=100*(i+1)/len(cases)))
    # Rebuild derived tables even when all case bundles were recovered after a crash.
    save_json(out/'records.json',rows); save_json(out/'points.json',pts); save_json(out/'references.json',refs)
    b.csv_write(out/'per_case.csv',rows); b.csv_write(out/'point_values.csv',pts); b.csv_write(out/'reference_convergence.csv',refs)
    summary=summarize(rows); b.csv_write(out/'summary_by_seed.csv',summary)
    aggregates=[]
    metric_keys=[k[:-5] for k in summary[0] if k.endswith('_mean')]
    for group,model in sorted({(r['group'],r['model']) for r in summary}):
        sub=[r for r in summary if r['group']==group and r['model']==model]
        rec=dict(group=group,model=model,n_cases=sub[0]['n'],n_correction_seeds=len(sub))
        for key in metric_keys:
            vv=np.array([r[key+'_mean'] for r in sub]); rec[key+'_mean']=float(vv.mean())
            rec[key+'_std_seed_means']=float(vv.std(ddof=1)) if len(vv)>1 else 0.
        aggregates.append(rec)
    b.csv_write(out/'summary_across_seeds.csv',aggregates)
    save_json(out/'metadata.json',dict(status='completed',cases=len(cases),models=len(all_models),rows=len(rows),point_rows=len(pts),
        weight_sha256=fingerprints,seconds_this_invocation=time.perf_counter()-start,config=evaluation_config,
        reference='independent SciPy P1 FEM; no FEM labels used for training or checkpoint selection',
        aggregation='per seed: arithmetic mean over cases; report then averages those means over correction seeds',
        seed_scope='correction initialization and sampling only; all bases are the same original seed-7 weights'))
    save_json(out/'status.json',dict(status='completed',percent=100,completed_cases=len(cases),total_cases=len(cases)))
    print('Evaluation complete:',len(rows),'case-model-seed rows;',len(pts),'point-field values',flush=True)


if __name__=='__main__': main()
