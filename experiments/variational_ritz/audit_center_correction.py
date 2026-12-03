"""Record the center-limit fix and check that published evaluation sites avoid it."""
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from experiments.variational_ritz.evaluate import core,b,load_models,make_prior
from experiments.variational_ritz.solver import RitzPredictor,AnalyticPrior,quadrature
from experiments.global_interface.evidence import save_json


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    run=ROOT/'results/variational_ritz'; out=run/'center_correction'; out.mkdir(exist_ok=True)
    source=ROOT/'experiments/variational_ritz/solver.py'
    old=subprocess.check_output(['git','show','10ca1a2:experiments/variational_ritz/solver.py'],cwd=ROOT)
    (out/'solver_before.py').write_bytes(old)
    before=old.decode(); after=source.read_text(); edits=[]
    for op,i,j,k,l in difflib.SequenceMatcher(None,before,after,autojunk=False).get_opcodes():
        if op!='equal': edits.append(dict(start=i,end=j,before=before[i:j],after=after[k:l]))
    save_json(out/'source_edits.json',edits)
    prov=json.loads((run/'provenance.json').read_text()); cfg=prov['config']; rows=[]
    torch.set_num_threads(2)
    for i,case in enumerate(prov['cases']):
        a=np.array(case['a']); at=torch.tensor(a,dtype=torch.float32)[None]
        key=hashlib.sha256(json.dumps([case['a'],cfg['fem']]).encode()).hexdigest()[:20]
        with np.load(ROOT/'runs/global_interface_fem_cache'/f'{key}.npz') as f: sites={'FEM':f['p'].copy()}
        gen=torch.Generator().manual_seed(cfg['fit_seed']+i)
        sites['fit']=core.sample_points(at,cfg['test_points'],ring=True,generator=gen)[0].numpy()
        sites['residual']=core.sample_points(at,cfg['test_points'],ring=True,generator=gen)[0].numpy()
        sites['quadrature']=quadrature(a,cfg['n_angle'],cfg['n_radial'])[0]
        bundle=json.loads((ROOT/'runs/variational_ritz/cases'/f'{case["id"]}.json').read_text())
        sites['direct']=np.array([[r['x'],r['y']] for r in bundle['points']])
        f=run/f'field_{case["id"]}_reference.npz'
        if f.exists():
            with np.load(f) as data: sites['field_map']=data['xy'].copy()
        for name,xy in sites.items():
            ratio=np.linalg.norm(xy-a[:2],axis=1)/a[2]
            assert ratio.min()>1e-8,(case['id'],name)
            rows.append(dict(case=case['id'],sites=name,n=len(xy),min_radius_ratio=float(ratio.min())))
    b.csv_write(out/'evaluation_sites.csv',rows)
    # Reproduce the reviewer-reported real coefficient example, including stress.
    case=next(c for c in prov['cases'] if c['id']=='fresh_OOD15_000')
    at=torch.tensor(case['a'],dtype=torch.float64)[None]
    Q=RitzPredictor(AnalyticPrior(at),dict(cfg,calibrate_neural=False))
    with np.load(run/'coefficients/fresh_OOD15_000_ritz_only_seed0.npz') as d:
        Q.cT=torch.from_numpy(d['cT']);Q.cu=torch.from_numpy(d['cu']);Q.alphaT=float(d['alphaT']);Q.alphaU=float(d['alphaU'])
    center=at[:,:2][:,None,:]; Y=Q.all(center)[0,0].numpy(); gradients=[]
    for axis in [0,1]:
        h=torch.zeros_like(center);h[...,axis]=1e-6
        gradients.append(((Q.all(center+h)-Q.all(center-h))/(2e-6))[0,0].numpy())
    gx,gy=gradients; lam,mu=__import__('mixed_thermoelastic_pino').lame(at[0,4]); beta=2*(lam+mu)
    independent=np.array([-float(at[0,3])*gx[0],-float(at[0,3])*gy[0],
        float(lam+2*mu)*gx[3]+float(lam)*gy[4]-float(beta)*Y[0],
        float(lam)*gx[3]+float(lam+2*mu)*gy[4]-float(beta)*Y[0],float(mu)*(gy[3]+gx[4])])
    recovered=Y[[1,2,5,6,7]];np.testing.assert_allclose(recovered,independent,rtol=1e-6,atol=1e-6)
    save_json(out/'manifest.json',dict(predecessor_revision='10ca1a2',before_solver_sha256=hashlib.sha256(old).hexdigest(),
        current_solver_sha256=sha(source),driver_sha256=sha(Path(__file__)),edits_sha256=sha(out/'source_edits.json'),
        sites_sha256=sha(out/'evaluation_sites.csv'),cases=51,threshold_radius_ratio=1e-8,
        min_evaluated_radius_ratio=min(r['min_radius_ratio'] for r in rows),
        center_fields=Y.tolist(),center_q_stress=recovered.tolist(),finite_difference_q_stress=independent.tolist(),
        scope='Cartesian limit only for r/R<1e-8; published quadrature, fit, residual, FEM, direct and map sites are outside this region. Existing coefficients, errors, fields and recorded timings are retained; center queries are corrected.'))
    print('PASS: all recorded evaluation-site classes avoid corrected region; center flux/stress match finite differences.')


if __name__=='__main__': main()
