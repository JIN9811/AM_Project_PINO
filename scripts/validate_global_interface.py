"""Standard-library audit of completed global/interface ablation evidence."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
KEYS=['global_T','global_q','global_u','global_s','near_q','near_s','setup_seconds','field_seconds']


def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def checkpoint_payload(path):
    """Compare tensor archives while ignoring the outer torch.save filename."""
    with zipfile.ZipFile(path) as z:
        return {n.split('/',1)[1]:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist()}


def validate(run):
    cfg=json.loads((run/'config.json').read_text()); ev=run/'evaluation'
    meta=json.loads((ev/'metadata.json').read_text()); assert meta['status']=='completed'
    ecfg=json.loads((ev/'evaluation_config.json').read_text())
    assert meta['config']==ecfg
    provenance=json.loads((ev/'provenance.json').read_text())
    for key,file in [('evaluator_sha256',ROOT/'experiments/global_interface/evaluate.py'),
                     ('model_sha256',ROOT/'experiments/global_interface/model.py'),
                     ('interpolation_sha256',ROOT/'scripts/check_extension.py')]:
        assert hashlib.sha256(file.read_bytes()).hexdigest()==provenance[key],str(file)
    for name,sha in provenance['numerical_sources'].items():
        assert hashlib.sha256((ROOT/'src'/name).read_bytes()).hexdigest()==sha,name
    models=[('low',7),('high',7),('proposed',7)]+[(m,s) for m in cfg['variants'] for s in cfg['seeds']]
    assert ecfg['seeds']==cfg['seeds'] and ecfg['variants']==cfg['variants']
    cases={c['id']:c for c in ecfg['cases']}; assert len(cases)==27+2*cfg['heldout_cases']
    rows=read_csv(ev/'per_case.csv'); summary=read_csv(ev/'summary_by_seed.csv')
    metric_keys=[k for k in rows[0] if k not in ['case','group','model','seed','cx','cy','radius','k_ratio','E_ratio']]
    expected={(c,m,s) for c in cases for m,s in models}
    assert len(rows)==len(expected)==meta['rows']
    assert {(r['case'],r['model'],int(r['seed'])) for r in rows}==expected
    for r in rows:
        assert r['group']==cases[r['case']]['group']
        for key,truth in zip(['cx','cy','radius','k_ratio','E_ratio'],cases[r['case']]['a']):
            assert math.isclose(float(r[key]),truth,abs_tol=1e-12,rel_tol=1e-12)
        for k,v in r.items():
            if k not in ['case','group','model']: assert math.isfinite(float(v)),(r['case'],k)
        for k in ['bc_T','bc_qy','bc_ux','bc_uy','bc_sxy','jump_T','jump_qn','jump_u','jump_tn']:
            assert abs(float(r[k]))<2e-4,(r['case'],r['model'],k,r[k])
    summary_expected={(r['group'],r['model'],r['seed']) for r in rows}
    assert len(summary)==len(summary_expected)
    assert {(r['group'],r['model'],r['seed']) for r in summary}==summary_expected
    for r in summary:
        sub=[x for x in rows if (x['group'],x['model'],x['seed'])==(r['group'],r['model'],r['seed'])]
        assert len(sub)==int(r['n'])
        for key in metric_keys:
            vals=[float(x[key]) for x in sub]
            assert math.isclose(float(r[key+'_mean']),statistics.mean(vals),abs_tol=1e-12,rel_tol=1e-10)
            assert math.isclose(float(r[key+'_std_cases']),statistics.stdev(vals) if len(vals)>1 else 0.,abs_tol=1e-12,rel_tol=1e-10)
    across=read_csv(ev/'summary_across_seeds.csv')
    across_expected={(r['group'],r['model']) for r in summary}
    assert len(across)==len(across_expected)
    assert {(r['group'],r['model']) for r in across}==across_expected
    for r in across:
        sub=[x for x in summary if (x['group'],x['model'])==(r['group'],r['model'])]
        assert len(sub)==int(r['n_correction_seeds'])
        for key in metric_keys:
            vals=[float(x[key+'_mean']) for x in sub]
            assert math.isclose(float(r[key+'_mean']),statistics.mean(vals),abs_tol=1e-12,rel_tol=1e-10)
            assert math.isclose(float(r[key+'_std_seed_means']),statistics.stdev(vals) if len(vals)>1 else 0.,abs_tol=1e-12,rel_tol=1e-10)
    loss_count=0
    for model in cfg['variants']:
        for seed in cfg['seeds']:
            folder=run/f'{model}_seed{seed}'
            for kind in ['thermal','mech']:
                h=json.loads((folder/f'{kind}_history.json').read_text())
                m=json.loads((folder/f'{kind}_completed.json').read_text())
                assert len(h['loss'])==m['steps']==cfg['steps']
                assert all(math.isfinite(v) and v>=0 for v in h['loss'])
                best=min(h['validation'],key=lambda x:x['physics_loss'])
                assert best['step']==m['selected_step']
                assert best['physics_loss']==m['validation_physics_loss']
                assert checkpoint_payload(folder/f'{kind}_best.pt')==checkpoint_payload(folder/f'{kind}_step{m["selected_step"]:05d}.pt')
                for v in h['validation']: assert (folder/f'{kind}_step{v["step"]:05d}.pt').stat().st_size>1000
                loss_count+=len(h['loss'])
    for name,sha in meta['weight_sha256'].items():
        file=ROOT/'results/gpu_10x'/Path(name).name if name.startswith('original/') else run/name
        assert hashlib.sha256(file.read_bytes()).hexdigest()==sha,name
    points=read_csv(ev/'point_values.csv'); assert len(points)==len(rows)*5*8==meta['point_rows']
    point_keys={(r['case'],r['model'],int(r['seed']),int(r['point']),r['field']) for r in points}
    assert len(point_keys)==len(points)
    for r in points:
        assert math.isclose(float(r['difference']),float(r['PINO'])-float(r['FEM']),abs_tol=1e-12,rel_tol=1e-9)
        if r.get('analytic'):
            assert abs(float(r['FEM'])-float(r['analytic']))<.005
    refs=read_csv(ev/'reference_convergence.csv'); assert {r['case'] for r in refs}==set(cases)
    assert len(refs)==len(cases)
    for r in refs:
        for k,v in r.items():
            if k not in ['case','group']: assert math.isfinite(float(v))
    probe=run/'exploratory_fusion'
    if probe.exists():
        rr=read_csv(probe/'per_case.csv'); ss=read_csv(probe/'summary_by_seed.csv')
        mm=json.loads((probe/'metadata.json').read_text())
        assert mm['status']=='completed' and mm['training_performed'] is False
        assert len(rr)==32 and len(ss)==4
        assert len({(r['case'],r['model']) for r in rr})==32
        for name,sha in mm['weight_sha256'].items():
            file=run/'global_local_seed7'/f'{name.split("_")[0]}_best.pt' if name.endswith('_global') else ROOT/'results/gpu_10x'/f'{name}.pt'
            assert hashlib.sha256(file.read_bytes()).hexdigest()==sha
        for r in ss:
            sub=[x for x in rr if x['group']==r['group'] and x['model']==r['model']]
            assert len(sub)==int(r['n'])==8
            for key,value in r.items():
                if key.endswith('_mean'):
                    assert math.isclose(float(value),statistics.mean(float(x[key[:-5]]) for x in sub),rel_tol=1e-10,abs_tol=1e-12)
    inv=run/'invariance_probe'
    if inv.exists():
        rr=read_csv(inv/'thermal_invariance.csv'); im=json.loads((inv/'metadata.json').read_text())
        assert len(rr)==12
        assert {(r['model'],float(r['E_ratio'])) for r in rr}=={(m,e) for m in cfg['variants'] for e in [1,5,10,20]}
        for r in rr:
            for k in ['T_change_percent','q_change_percent','max_T_difference','max_q_difference']:
                v=float(r[k]); assert math.isfinite(v) and v>=0
                if r['model']!='conditioned' or float(r['E_ratio'])==5: assert v<1e-8
        for m,sha in im['weight_sha256'].items():
            assert hashlib.sha256((run/f'{m}_seed7/thermal_best.pt').read_bytes()).hexdigest()==sha
    if (run/'recovery.json').exists():
        recovery=json.loads((run/'recovery.json').read_text())
        assert recovery['replayed_steps']==recovery['failed_progress_step']-recovery['resume_step']
        verification=recovery['replay_verification']
        assert verification['loss_before']==verification['loss_after']==recovery['failed_attempt_status']['loss']
        assert verification['exact_float_match'] and recovery['objective_ast_unchanged']
        resumed=json.loads((run/'resumed_implementation_sha256.json').read_text())
        for name,sha in resumed.items():
            assert hashlib.sha256((ROOT/'experiments/global_interface'/name).read_bytes()).hexdigest()==sha,name
    package=run/'packaged_evidence_sha256.json'
    if package.exists():
        for relative,sha in json.loads(package.read_text()).items():
            file=(run/relative).resolve()
            assert file.is_relative_to(run.resolve()),relative
            assert hashlib.sha256(file.read_bytes()).hexdigest()==sha,relative
    print(f'PASS: {loss_count:,} losses; {len(rows)} evaluations; {len(summary)} seed summaries; {len(points):,} point values; {len(refs)} FEM convergence checks.')


if __name__=='__main__': validate(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'results/global_interface')
