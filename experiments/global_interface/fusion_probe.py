"""Exploratory frozen-basis reuse on development cases only; no retraining."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from model import ROOT
from run import load_bases,make_basis,save_json,digest
from evaluate import cases_for,summarize
import mixed_thermoelastic_pino as mx
import interface_basis_pino as core
import benchmark_mixed_thermoelastic as b


class ReusedBasis(nn.Module):
    def __init__(self,local,global_basis):
        super().__init__(); self.local=local; self.global_basis=global_basis
        self.rank=local.rank+global_basis.global_rank; self.level=0
    def forward(self,a,xy,phase=None):
        return torch.cat((self.local(a,xy,phase),self.global_basis(a,xy,phase)[...,self.global_basis.local_rank:,:]),-2)
    def trace_T(self,a,xy): return self(a,mx.geom(a,xy)['foot'],'outside')[...,0]


def build(a,nets,pair,mixed_base,points,ridge):
    tb,mb=pair
    P=mx.Predictor(a,nets['thermal_high'],nets['mech_high'],ReusedBasis(nets['thermal_basis'],tb),
        ReusedBasis(nets['mech_basis'],mb),'proposed',0,ridge=ridge)
    if mixed_base:
        with torch.no_grad():
            th=nets['thermal_low'](a); me=nets['mech_low'](a); k=th.shape[-1]
            # High T/u, Low q/sigma. This is only an initial field; QR then jointly fits the mixed physics.
            P.cth[:,1:]=0; P.cth[:,1:,:k,:k]=th[:,1:]
            P.cme[:,2:]=0; P.cme[:,2:,:k,:k]=me[:,2:]
    P.fit_thermal(points); P.fit_mech(points)
    return P


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'runs/global_interface')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/fusion_probe')
    args=parser.parse_args(); out=args.output
    if out.exists(): raise FileExistsError(out)
    out.mkdir(parents=True); torch.set_num_threads(2)
    cfg=json.loads((args.run/'config.json').read_text()); nets=load_bases('cpu',True); pair=[]; fingerprints={}
    for k in ['thermal','mech']:
        p=args.run/'global_local_seed7'/f'{k}_best.pt'; net=make_basis(k,'global_local',cfg,'cpu')
        net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True)); pair.append(net.eval().requires_grad_(False))
        fingerprints[k+'_global']=digest(p)
    fingerprints.update({n:digest(ROOT/'results/gpu_10x'/f'{n}.pt') for n in b.NETS})
    rows=[]
    for i,case in enumerate(cases_for(cfg)[:16]):
        av=np.array(case['a']); a=torch.tensor(av,dtype=torch.float32)[None]
        key=hashlib.sha256(json.dumps([case['a'],cfg['fem']]).encode()).hexdigest()[:20]
        with np.load(ROOT/'runs/global_interface_fem_cache'/f'{key}.npz') as f: ref={k:f[k] for k in f.files}
        d=np.linalg.norm(ref['p']-av[:2],axis=1)-av[2]; good=(d<0)==ref['phase']; near=np.abs(d)<cfg['near_band']
        cg=torch.Generator().manual_seed(902000+i); xf=core.sample_points(a,cfg['test_points'],ring=True,generator=cg)
        xq=core.sample_points(a,cfg['test_points'],ring=True,generator=cg)
        for name,mixed in [('reuse_local',False),('fused_base',True)]:
            t=time.perf_counter(); P=build(a,nets,pair,mixed,xf,cfg['ridge']); setup=time.perf_counter()-t
            t=time.perf_counter(); y=b.eval_fields(P,ref['p'],16384,True); field=time.perf_counter()-t
            r=dict(case=case['id'],group=case['group'],model=name,seed=7,setup_seconds=setup,field_seconds=field,
                   **b.field_metrics(y,ref['Y'],ref['area'],good,near,8),**b.bc_metrics(P,True),**b.interface_metrics(P,True),**b.residual_metrics(P,xq,True))
            rows.append(r); print(case['id'],name,*[round(100*r[k],3) for k in ['global_q','global_u','near_q','near_s']],flush=True)
        b.csv_write(out/'per_case.csv',rows)
    b.csv_write(out/'summary_by_seed.csv',summarize(rows))
    save_json(out/'metadata.json',dict(status='completed',scope='exploratory development cases only; new holdout untouched',
        training_performed=False,seed=7,models=['reuse_local','fused_base'],weight_sha256=fingerprints,
        note='Reuses original 10,000-step Low-trained local bases and new 3,000-step High-trained global bases. Not an equal-training-budget ablation.'))


if __name__=='__main__': main()
