"""Independent arithmetic, analytic-point and checkpoint audit of extension tests."""
import csv
import hashlib
import json
import math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def validate():
    out=ROOT/'results/extension_check'
    meta=json.loads((out/'metadata.json').read_text())
    assert meta['status']=='completed' and meta['weights_unchanged'] and not meta['training_performed']
    for name,digest in meta['weights_sha256'].items():
        assert hashlib.sha256((ROOT/'results/gpu_10x'/(name+'.pt')).read_bytes()).hexdigest()==digest
    with (out/'per_case.csv').open(newline='') as f: cases=list(csv.DictReader(f))
    with (out/'point_values.csv').open(newline='') as f: points=list(csv.DictReader(f))
    assert len(cases)==33 and len({(r['case'],r['model']) for r in cases})==33
    assert len(points)==1320
    for row in points:
        pred,ref=float(row['PINO']),float(row['FEM'])
        assert math.isfinite(pred) and math.isfinite(ref)
        assert math.isclose(pred-ref,float(row['difference']),abs_tol=1e-12)
        assert math.isclose(abs(pred-ref),float(row['absolute_difference']),abs_tol=1e-12)
        if row['case']=='homogeneous':
            x=float(row['x']); nu=.3
            lam=nu/((1+nu)*(1-2*nu)); mu=1/(2*(1+nu)); beta=2*(lam+mu); m=lam+2*mu
            exact={'T':1-x,'qx':1.,'qy':0.,'ux':beta*x*(1-x)/(2*m),'uy':0.,'sxx':-beta/2,'syy':lam*beta*(1-2*x)/(2*m)-beta*(1-x),'sxy':0.}[row['field']]
            assert math.isclose(float(row['analytic']),exact,abs_tol=1e-12)
            assert abs(ref-exact)<.005, f'FEM point check failed: {row}'
    print('PASS: 11 explicit cases, 33 evaluations, 1,320 field/point values, homogeneous analytic substitution, unchanged weights.')

if __name__=='__main__': validate()
