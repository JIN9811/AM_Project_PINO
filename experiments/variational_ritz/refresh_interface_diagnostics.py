"""Audited one-time refresh of phase-trace diagnostics after the derivative fix.

The exact source delta leaves phase=None (fit and physical-field evaluation)
unchanged. Preserve the original records and prove ordinary predictions agree.
No coefficients, field arrays, reference solutions, or timing values are changed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import types
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from experiments.variational_ritz.evaluate import load_models,make_prior,core,b,summarize
from experiments.variational_ritz.solver import RitzPredictor,AnalyticPrior
from experiments.global_interface.evidence import save_json


def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('run',type=Path)
    args=p.parse_args(); run=args.run.resolve(); audit=run/'diagnostic_refresh'; audit.mkdir(exist_ok=True)
    result=audit/'manifest.json'
    if result.exists(): raise FileExistsError('Refresh already completed; original evidence is retained')
    cfg=json.loads((run/'config.json').read_text()); prov=json.loads((run/'provenance.json').read_text())
    source='experiments/variational_ritz/solver.py'
    oldcode=subprocess.check_output(['git','show','bcdcad5:'+source],cwd=ROOT)
    assert hashlib.sha256(oldcode).hexdigest()==prov['source_sha256'][source]
    expected=oldcode.decode().replace('    az=z.abs()\n',
        '    # A requested trace is a smooth one-sided extension, including for autograd.\n    az=z.abs() if phase is None else z*sign\n')
    assert (ROOT/source).read_text()==expected,'Only the prescribed-phase trace fix is allowed'
    original=audit/'original'; original.mkdir(exist_ok=True)
    for name in ['per_case.csv','summary_by_seed.csv','provenance.json']:
        dst=original/name
        if dst.exists(): assert dst.read_bytes()==(run/name).read_bytes()
        else: shutil.copyfile(run/name,dst)
    (original/'solver.py').write_bytes(oldcode)
    oldmodule=types.ModuleType('original_ritz_solver'); oldmodule.__file__=str(ROOT/source)
    exec(compile(oldcode,source,'exec'),oldmodule.__dict__)
    untouched={p.relative_to(run).as_posix():digest(p) for p in list((run/'coefficients').glob('*.npz'))+list(run.glob('field_*.npz'))+[run/'point_values.csv',run/'reference_convergence.csv']}
    torch.set_num_threads(2); nets,bases=load_models(); rows=[]; changes=[]; bundles=[]; max_saved_difference=0.
    probe=torch.rand((1,129,2),generator=torch.Generator().manual_seed(781)).double()
    for i,case in enumerate(prov['cases']):
        path=run/'cases'/f'{case["id"]}.json'; bundle=json.loads(path.read_text())
        a=torch.tensor(case['a'],dtype=torch.float32)[None]
        xf=core.sample_points(a,cfg['test_points'],ring=True,generator=torch.Generator().manual_seed(cfg['fit_seed']+i))
        for row in bundle['rows']:
            if not row['model'].startswith('ritz'): continue
            prior=AnalyticPrior(a.double()) if row['model']=='ritz_only' else make_prior(a,'global_local',row['seed'],xf,nets,bases)
            predictor=RitzPredictor(prior,cfg); old=oldmodule.RitzPredictor(prior,cfg)
            coef=run/'coefficients'/f'{case["id"]}_{row["model"]}_seed{row["seed"]}.npz'
            with np.load(coef) as d:
                for Q in [predictor,old]:
                    Q.cT=torch.from_numpy(d['cT'].copy()); Q.cu=torch.from_numpy(d['cu'].copy())
                    Q.alphaT=float(d['alphaT']); Q.alphaU=float(d['alphaU'])
            with torch.no_grad():
                np.testing.assert_array_equal(predictor.all(probe).numpy(),old.all(probe).numpy())
            points=[r for r in bundle['points'] if r['model']==row['model'] and r['seed']==row['seed']]
            xy=np.array([[r['x'],r['y']] for r in points[::8]])
            actual=b.eval_fields(predictor,xy,100,True).ravel(); saved=np.array([r['PINO'] for r in points])
            delta=float(np.max(np.abs(actual-saved))); max_saved_difference=max(max_saved_difference,delta)
            np.testing.assert_allclose(actual,saved,rtol=0,atol=5e-9)
            new=b.interface_metrics(predictor,True)
            assert new['if_fourier']<1e-5 and new['if_hooke']<1e-5
            changes.append(dict(case=case['id'],model=row['model'],seed=row['seed'],
                before={k:row[k] for k in new},after=new))
            row.update(new)
        rows+=bundle['rows']; bundles.append((path,bundle))
        print('Refreshed',case['id'],flush=True)
    assert len(changes)==150 and len(rows)==351
    for path,bundle in bundles: save_json(path,bundle)
    b.csv_write(run/'per_case.csv',rows); b.csv_write(run/'summary_by_seed.csv',summarize(rows))
    assert all(digest(run/f)==sha for f,sha in untouched.items())
    save_json(audit/'changes.json',changes)
    manifest=dict(original_revision='bcdcad5',scope='Only six interface trace diagnostics and their summaries refreshed; physical evaluation uses unchanged phase=None branch',
        original_solver_sha256=hashlib.sha256(oldcode).hexdigest(),current_solver_sha256=digest(ROOT/source),
        refresh_driver_sha256=digest(Path(__file__)),updated_rows=len(changes),
        bit_identical_probe_points_per_row=129,max_saved_point_difference=max_saved_difference,
        untouched_sha256=untouched,original_sha256={f.name:digest(f) for f in original.iterdir()},
        refreshed_sha256={f:digest(run/f) for f in ['per_case.csv','summary_by_seed.csv']},changes_sha256=digest(audit/'changes.json'))
    save_json(result,manifest)
    print('Audited refresh complete:',len(changes),'rows;',max_saved_difference,'maximum saved-point difference')


if __name__=='__main__': main()
