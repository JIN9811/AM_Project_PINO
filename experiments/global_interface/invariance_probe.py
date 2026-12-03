"""Check spurious thermal sensitivity to E in the one-way coupled problem.

Reported changes are relative to the same model at E_ratio=5, not FEM errors.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from model import ROOT
from run import load_bases,make_basis,digest,save_json
import mixed_thermoelastic_pino as mx
import interface_basis_pino as core
import benchmark_mixed_thermoelastic as b


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'runs/global_interface')
    p.add_argument('--output',type=Path,default=ROOT/'runs/invariance_probe')
    args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True); torch.set_num_threads(2)
    cfg=json.loads((args.run/'config.json').read_text()); nets=load_bases('cpu')
    t=np.linspace(.01,.99,51); xx,yy=np.meshgrid(t,t); points=np.c_[xx.ravel(),yy.ravel()]
    rows=[]; fingerprints={}
    for variant in cfg['variants']:
        basis=make_basis('thermal',variant,cfg,'cpu'); path=args.run/f'{variant}_seed7'/'thermal_best.pt'
        basis.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)); basis.eval().requires_grad_(False)
        fingerprints[variant]=digest(path); fields={}
        for E in [5.,1.,10.,20.]:
            a=torch.tensor([[.5,.5,.15,5.,E]])
            P=mx.Predictor(a,nets['thermal_high'],th_basis=basis,mode='proposed',ridge=cfg['ridge'])
            xf=core.sample_points(a,2048,ring=True,generator=torch.Generator().manual_seed(7348)); P.fit_thermal(xf)
            fields[E]=b.eval_fields(P,points,4096,False)
        ref=fields[5.]
        for E,y in fields.items():
            delta=y-ref
            rows.append(dict(model=variant,seed=7,k_ratio=5,E_ratio=E,
                T_change_percent=float(100*np.linalg.norm(delta[:,0])/np.linalg.norm(ref[:,0])),
                q_change_percent=float(100*np.linalg.norm(delta[:,1:])/np.linalg.norm(ref[:,1:])),
                max_T_difference=float(np.abs(delta[:,0]).max()),max_q_difference=float(np.abs(delta[:,1:]).max())))
    b.csv_write(args.output/'thermal_invariance.csv',rows)
    save_json(args.output/'metadata.json',dict(status='completed',geometry=[.5,.5,.15],k_ratio=5,E_ratios=[5,1,10,20],
        reference_E=5,fit_seed=7348,fit_points=2048,grid=[51,51],coordinate_range=[.01,.99],weight_sha256=fingerprints,
        baseline_high_sha256=digest(ROOT/'results/gpu_10x/thermal_high.pt'),
        definition='relative grid L2 change against the same predictor at E_ratio=5; not FEM error',seed_scope='correction seed 7 only'))
    print('Maximum thermal change (%):',max(r['T_change_percent'] for r in rows),max(r['q_change_percent'] for r in rows))


if __name__=='__main__': main()
