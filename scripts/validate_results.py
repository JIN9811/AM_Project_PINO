"""Validate published measurements against per-case records and source hashes."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
NETS = ('thermal_low','thermal_high','thermal_basis','mech_low','mech_high','mech_basis')

def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))

def validate(run):
    status = json.loads((run/'status.json').read_text(encoding='utf-8'))
    assert status['status'] == 'completed', 'Training/evaluation is not complete'
    hist = json.loads((run/'training_history.json').read_text(encoding='utf-8'))
    for name in NETS:
        expected = 10000 if name.endswith('basis') else 30000
        assert len(hist[name]) == expected, f'Incomplete history: {name}'
        assert all(math.isfinite(v) for v in hist[name]), f'Nonfinite history: {name}'
        assert (run/f'{name}.pt').stat().st_size > 1000, f'Missing weights: {name}'
    cases, summary = read_csv(run/'per_case.csv'), read_csv(run/'summary.csv')
    assert len(cases) == 64 and len(summary) == 8
    assert len({(r['case'],r['model']) for r in cases}) == 64
    assert {(r['group'],r['model']) for r in summary} == {(g,m) for g in ['ID','OOD15'] for m in ['low','high','lift','proposed']}
    for r in cases:
        for key,value in r.items():
            if key not in ('case','group','model') and value != '':
                assert math.isfinite(float(value)), f'Nonfinite {r["case"]} {key}'
    checked = 0
    for row in summary:
        subset = [r for r in cases if r['group']==row['group'] and r['model']==row['model']]
        assert len(subset)==int(row['n'])==8
        for key,value in row.items():
            if not key.endswith(('_mean','_std')): continue
            field,stat = key.rsplit('_',1)
            values = [float(r[field]) for r in subset]
            expected = statistics.mean(values) if stat=='mean' else statistics.stdev(values)
            assert math.isclose(float(value), expected, rel_tol=1e-10, abs_tol=1e-12), key
            checked += 1
    assert len(read_csv(run/'reference_mesh.csv')) == 16
    assert len(read_csv(run/'reference_convergence.csv')) == 16
    provenance = json.loads((ROOT/'docs/source_provenance.json').read_text(encoding='utf-8'))
    for name,digest in provenance['original_source_sha256'].items():
        assert hashlib.sha256((ROOT/'src'/name).read_bytes()).hexdigest()==digest, name
    print(f'PASS: 6 weights; 140,000 finite losses; 64 case/model rows; {checked} summary values; 16 FEM convergence records; 11 original sources.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',nargs='?',type=Path,default=ROOT/'results/gpu_10x')
    validate(parser.parse_args().run)
