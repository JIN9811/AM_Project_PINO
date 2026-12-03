"""Prespecified legacy-case quadrature/enrichment controls; no holdout selection."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from experiments.variational_ritz.evaluate import make_cases,load_models,make_prior,b,core
from experiments.variational_ritz.solver import RitzPredictor
from experiments.global_interface.evidence import save_json


def main():
    torch.set_num_threads(2); cfg=json.loads((ROOT/'configs/variational_ritz.json').read_text())
    out=ROOT/'runs/ritz_sensitivity'; out.mkdir(exist_ok=True)
    nets,bases=load_models(); rows=[]
    settings={'main':cfg,'quadrature_refined':dict(cfg,n_angle=48,n_radial=32),
        'larger_trial_space':dict(cfg,global_modes=12,angular_modes=16),
        'without_interface_enrichment':dict(cfg,angular_modes=-1,harmonic_modes=0)}
    save_json(out/'settings.json',settings)
    for i,case in enumerate(make_cases(cfg)):
        if case['id'] not in ['ID_000','OOD15_000']: continue
        a=torch.tensor(case['a'],dtype=torch.float32)[None]
        xf=core.sample_points(a,cfg['test_points'],ring=True,generator=torch.Generator().manual_seed(cfg['fit_seed']+i))
        P=make_prior(a,'global_local',7,xf,nets,bases)
        key=hashlib.sha256(json.dumps([case['a'],cfg['fem']]).encode()).hexdigest()[:20]
        with np.load(ROOT/'runs/global_interface_fem_cache'/f'{key}.npz') as f: ref={k:f[k] for k in f.files}
        d=np.linalg.norm(ref['p']-a[0,:2].numpy(),axis=1)-case['a'][2]; good=(d<0)==ref['phase']; near=np.abs(d)<cfg['near_band']
        for name,setting in settings.items():
            start=time.perf_counter(); Q=RitzPredictor(P,setting).fit(); Y=b.eval_fields(Q,ref['p'],2048,True)
            row=dict(case=case['id'],setting=name,seconds=time.perf_counter()-start,**b.field_metrics(Y,ref['Y'],ref['area'],good,near,8),**b.bc_metrics(Q,True),**b.interface_metrics(Q,True))
            rows.append(row); save_json(out/f'{case["id"]}_{name}_diagnostics.json',Q.diagnostics)
            print(case['id'],name,*[round(100*row[k],4) for k in ['global_T','global_q','global_u','global_s','near_q','near_s']],flush=True)
            b.csv_write(out/'sensitivity.csv',rows)
    save_json(out/'provenance.json',dict(solver_sha256=hashlib.sha256((ROOT/'experiments/variational_ritz/solver.py').read_bytes()).hexdigest(),
        driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),cases=['ID_000','OOD15_000'],scope='legacy development cases only; primary settings already frozen'))


if __name__=='__main__': main()
