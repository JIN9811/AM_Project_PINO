"""Validate the complete Chapter 4 experiment using only the standard library."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]
FIELDS=['T','qx','qy','ux','uy','sxx','syy','sxy']


def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def verify_center_correction(run):
    directory=run/'center_correction'
    if not directory.exists(): return None
    m=json.loads((directory/'manifest.json').read_text())
    original=(directory/'solver_before.py').read_bytes()
    assert hashlib.sha256(original).hexdigest()==m['before_solver_sha256']
    assert hashlib.sha256((directory/'source_edits.json').read_bytes()).hexdigest()==m['edits_sha256']
    edits=json.loads((directory/'source_edits.json').read_text()); rebuilt=original.decode()
    for edit in reversed(edits):
        assert rebuilt[edit['start']:edit['end']]==edit['before']
        rebuilt=rebuilt[:edit['start']]+edit['after']+rebuilt[edit['end']:]
    source=ROOT/'experiments/variational_ritz/solver.py'
    assert source.read_text()==rebuilt and hashlib.sha256(source.read_bytes()).hexdigest()==m['current_solver_sha256']
    driver=ROOT/'experiments/variational_ritz/audit_center_correction.py'
    assert hashlib.sha256(driver.read_bytes()).hexdigest()==m['driver_sha256']
    assert hashlib.sha256((directory/'evaluation_sites.csv').read_bytes()).hexdigest()==m['sites_sha256']
    rows=read_csv(directory/'evaluation_sites.csv'); cases={r['case'] for r in rows}
    assert len(cases)==m['cases']==51 and m['threshold_radius_ratio']==1e-8
    assert all(float(r['min_radius_ratio'])>1e-8 for r in rows)
    for case in cases:
        assert {'FEM','fit','residual','quadrature','direct'} <= {r['sites'] for r in rows if r['case']==case}
    for a,b in zip(m['center_q_stress'],m['finite_difference_q_stress']):
        assert math.isclose(a,b,rel_tol=1e-6,abs_tol=1e-6)
    return m


def verify_trace_refresh(run):
    audit=run/'diagnostic_refresh'; path=audit/'manifest.json'
    if not path.exists(): return {}
    m=json.loads(path.read_text()); original=audit/'original'
    assert m['updated_rows']==150 and m['bit_identical_probe_points_per_row']==129
    assert m['max_saved_point_difference']<5e-9
    oldcode=(original/'solver.py').read_bytes()
    assert hashlib.sha256(oldcode).hexdigest()==m['original_solver_sha256']
    source='experiments/variational_ritz/solver.py'
    expected=oldcode.decode().replace('    az=z.abs()\n',
        '    # A requested trace is a smooth one-sided extension, including for autograd.\n    az=z.abs() if phase is None else z*sign\n')
    center=verify_center_correction(run)
    predecessor=run/'center_correction/solver_before.py' if center else ROOT/source
    assert predecessor.read_text()==expected
    assert hashlib.sha256(predecessor.read_bytes()).hexdigest()==m['current_solver_sha256']
    driver=ROOT/'experiments/variational_ritz/refresh_interface_diagnostics.py'
    assert hashlib.sha256(driver.read_bytes()).hexdigest()==m['refresh_driver_sha256']
    for f,sha in m['original_sha256'].items(): assert hashlib.sha256((original/f).read_bytes()).hexdigest()==sha
    for f,sha in {**m['untouched_sha256'],**m['refreshed_sha256']}.items(): assert hashlib.sha256((run/f).read_bytes()).hexdigest()==sha
    assert hashlib.sha256((audit/'changes.json').read_bytes()).hexdigest()==m['changes_sha256']
    assert (original/'provenance.json').read_bytes()==(run/'provenance.json').read_bytes()
    index=lambda rows:{(r['case'],r['model'],int(r['seed'])):r for r in rows}
    before=index(read_csv(original/'per_case.csv')); after=index(read_csv(run/'per_case.csv'))
    updates=index(json.loads((audit/'changes.json').read_text()))
    assert len(updates)==150 and before.keys()==after.keys()
    fields={'jump_T','jump_qn','if_fourier','jump_u','jump_tn','if_hooke'}
    for key,old in before.items():
        new=after[key]; assert old.keys()==new.keys()
        for column in old:
            if key in updates and column in fields:
                assert float(old[column])==updates[key]['before'][column]
                assert float(new[column])==updates[key]['after'][column]
            else: assert new[column]==old[column],(key,column)
    return {source:center['current_solver_sha256'] if center else m['current_solver_sha256']}


def validate_sensitivity(directory,previous_solver_sha256=None):
    """Check the prespecified legacy-case ablation and its execution sources."""
    settings=json.loads((directory/'settings.json').read_text())
    expected_settings={'main','quadrature_refined','larger_trial_space','without_interface_enrichment'}
    assert set(settings)==expected_settings
    assert settings['main']==json.loads((ROOT/'configs/variational_ritz.json').read_text())
    provenance=json.loads((directory/'provenance.json').read_text())
    for name,key in [('solver.py','solver_sha256'),('sensitivity.py','driver_sha256')]:
        actual=hashlib.sha256((ROOT/'experiments/variational_ritz'/name).read_bytes()).hexdigest()
        assert provenance[key]==actual or (name=='solver.py' and provenance[key]==previous_solver_sha256),name
    rows=read_csv(directory/'sensitivity.csv')
    expected={(c,s) for c in ['ID_000','OOD15_000'] for s in expected_settings}
    assert len(rows)==8 and {(r['case'],r['setting']) for r in rows}==expected
    for r in rows:
        for k,v in r.items():
            if k not in ['case','setting']: assert math.isfinite(float(v)),k
        diag=json.loads((directory/f"{r['case']}_{r['setting']}_diagnostics.json").read_text())
        assert math.isclose(diag['quadrature_area'],1.,abs_tol=1e-8)
        for block in ['thermal','mech']:
            assert diag[block]['stationarity']<1e-6
            assert diag[block]['energy_change']<1e-7


def validate(run):
    meta=json.loads((run/'metadata.json').read_text()); assert meta['status']=='completed'
    cfg=json.loads((run/'config.json').read_text()); prov=json.loads((run/'provenance.json').read_text())
    assert cfg==prov['config'] and cfg['heldout_seed']==202612032
    refreshed=verify_trace_refresh(run)
    for file,sha in {**prov['source_sha256'],**prov['weight_sha256'],**refreshed}.items():
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==sha,file
    cases={c['id']:c for c in prov['cases']}; assert len(cases)==51
    old=json.loads((ROOT/'results/global_interface/evaluation/evaluation_config.json').read_text())['cases']
    old_geometry={tuple(c['a'][:3]) for c in old if c['group']=='new_ID'}
    assert all(tuple(c['a'][:3]) not in old_geometry for c in cases.values() if c['group']=='fresh_ID')
    expected=set()
    for cid,c in cases.items():
        models=[('proposed',7),('global_local',7),('conditioned',7),('ritz',7),('ritz_only',0)]
        if c['group'].startswith('fresh_'): models += [(m,s) for s in [17,27] for m in ['global_local','ritz']]
        expected.update((cid,m,s) for m,s in models)
    rows=read_csv(run/'per_case.csv'); points=read_csv(run/'point_values.csv'); summary=read_csv(run/'summary_by_seed.csv')
    assert len(rows)==len(expected)==meta['rows']==351
    assert {(r['case'],r['model'],int(r['seed'])) for r in rows}==expected
    for r in rows:
        assert r['group']==cases[r['case']]['group']
        for k,v in zip(['cx','cy','radius','k_ratio','E_ratio'],cases[r['case']]['a']): assert math.isclose(float(r[k]),v,abs_tol=1e-14)
        for k,v in r.items():
            if k not in ['case','group','model']: assert math.isfinite(float(v)),(r['case'],k)
        for k in ['bc_T','bc_ux','bc_uy','jump_T','jump_u']: assert float(r[k])<1e-5,(r['case'],k)
        if r['model'].startswith('ritz'):
            assert float(r['if_fourier'])<1e-5 and float(r['if_hooke'])<1e-5
            assert float(r['energy_delta_T'])<1e-7 and float(r['energy_delta_u'])<1e-7
            assert float(r['stationarity_T'])<1e-6 and float(r['stationarity_u'])<1e-6
            assert (run/'coefficients'/f"{r['case']}_{r['model']}_seed{r['seed']}.npz").exists()
    assert len(points)==meta['point_rows']==14040
    assert len({(r['case'],r['model'],r['seed'],r['point'],r['field']) for r in points})==len(points)
    grouped={key:[] for key in expected}
    for p in points:
        key=(p['case'],p['model'],int(p['seed'])); assert key in grouped; grouped[key].append(p)
        for k in ['x','y','FEM','PINO','difference']: assert math.isfinite(float(p[k]))
        assert math.isclose(float(p['difference']),float(p['PINO'])-float(p['FEM']),abs_tol=1e-12)
        if p['case']=='homogeneous' and p['model']=='ritz_only': assert abs(float(p['PINO'])-float(p['analytic']))<1e-7
    for group in grouped.values(): assert {(int(r['point']),r['field']) for r in group}=={(i,f) for i in range(5) for f in FIELDS}
    groups={(r['group'],r['model'],r['seed']) for r in rows}
    assert len(summary)==len(groups)==33 and {(r['group'],r['model'],r['seed']) for r in summary}==groups
    for r in summary:
        group=[v for v in rows if (v['group'],v['model'],v['seed'])==(r['group'],r['model'],r['seed'])]
        assert int(r['n'])==len(group)
        for key,val in r.items():
            if key.endswith('_mean'): field=key[:-5]; actual=statistics.mean(float(v[field]) for v in group)
            elif key.endswith('_std_cases'): field=key[:-10]; actual=statistics.stdev(float(v[field]) for v in group)
            else: continue
            assert math.isclose(float(val),actual,rel_tol=1e-9,abs_tol=1e-11),key
    refs=read_csv(run/'reference_convergence.csv'); assert len(refs)==51 and {r['case'] for r in refs}==set(cases)
    for r in refs:
        for key,val in r.items():
            if key not in ['case','group']: assert math.isfinite(float(val))
    center=run/'center_correction/manifest.json'
    previous=json.loads(center.read_text())['before_solver_sha256'] if center.exists() else None
    if (run/'sensitivity').exists(): validate_sensitivity(run/'sensitivity',previous)
    package=run/'packaged_evidence_sha256.json'
    if package.exists():
        for file,sha in json.loads(package.read_text()).items():
            path=(run/file).resolve(); assert path.is_relative_to(run.resolve()),file
            assert hashlib.sha256(path.read_bytes()).hexdigest()==sha,file
    print('PASS: 351 paired evaluations; 14,040 direct field values; 33 seed summaries; 51 FEM references; frozen sources/weights; independent fresh cases.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('run',type=Path,nargs='?',default=ROOT/'results/variational_ritz')
    validate(p.parse_args().run)
