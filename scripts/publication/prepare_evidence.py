"""Build publication tables from committed results, without training or reevaluation."""
from pathlib import Path
import csv
import hashlib
import json
import statistics as st

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'deliverables/data'
MODELS = ['proposed', 'global_local', 'conditioned', 'ritz', 'ritz_only']
KEYS = ['global_T', 'global_q', 'global_u', 'global_s', 'near_q', 'near_s']
FIELDS = ['T', 'qx', 'qy', 'ux', 'uy', 'sxx', 'syy', 'sxy']


def read(path):
    with (ROOT / path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def stats(rows, group, model, key):
    values = [100 * float(r[key + '_mean']) for r in rows
              if r['group'] == group and r['model'] == model]
    return {'mean': st.mean(values), 'sd': st.stdev(values) if len(values) > 1 else 0,
            'seeds': len(values)}


def source_digest(path):
    payload=(ROOT/path).read_bytes()
    if path.startswith('configs/'):
        payload=payload.replace(b'\r\n',b'\n')
    return hashlib.sha256(payload).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    paths = ['results/variational_ritz/summary_by_seed.csv',
             'results/variational_ritz/per_case.csv',
             'results/variational_ritz/reference_convergence.csv',
             'results/variational_ritz/point_values.csv',
             'results/global_interface/evaluation/summary_by_seed.csv',
             'results/gpu_10x/training_history.json',
             'configs/gpu_10x.json', 'configs/global_interface.json',
             'configs/variational_ritz.json']
    summary, raw, refs = (read(p) for p in paths[:3])
    abc = read(paths[4])
    result = {'evidence_commit': '2ebb0b994ea0d8f168766963ad2e43c10ff87b52',
              'models': MODELS, 'keys': KEYS, 'fields': FIELDS, 'groups': {}, 'abc': {},
              'source_sha256': {p: source_digest(p) for p in paths},
              'source_text_lf': [p for p in paths if p.startswith('configs/')]}
    rows = []
    for group in ['fresh_ID', 'fresh_OOD15', 'legacy_ID', 'legacy_OOD15', 'extension']:
        result['groups'][group] = {}
        for model in MODELS:
            item = {k: stats(summary, group, model, k) for k in KEYS}
            item['components'] = {f: stats(summary, group, model,
                'global_T' if f == 'T' else 'global_' + f + '_sc') for f in FIELDS}
            result['groups'][group][model] = item
            for k in KEYS:
                rows.append({'group': group, 'model': model, 'metric': k,
                             'mean_percent': item[k]['mean'], 'seed_sd_percent': item[k]['sd'],
                             'correction_seed_count': item[k]['seeds']})
    for group in ['new_ID', 'new_OOD15']:
        result['abc'][group] = {m: {k: stats(abc, group, m, k) for k in KEYS}
                               for m in ['proposed', 'high_local', 'global_local', 'conditioned']}
    result['cost'] = {}
    result['jumps'] = {}
    for model in MODELS:
        subset = [r for r in raw if r['model'] == model and r['group'].startswith('fresh')]
        result['cost'][model] = {k: st.mean(float(r[k]) for r in subset)
                                for k in ['setup_seconds', 'field_seconds']}
        result['jumps'][model] = {k: max(float(r[k]) for r in subset)
                                  for k in ['jump_qn', 'jump_tn', 'bc_qy', 'bc_sxy']}
    result['reference'] = {g: {k: 100 * st.mean(float(r[k]) for r in refs if r['group'] == g)
                              for k in KEYS} for g in ['fresh_ID', 'fresh_OOD15']}
    result['amplitudes'] = {g: {k: st.mean(float(r[k]) for r in raw if r['group'] == g and r['model'] == 'ritz')
                              for k in ['alpha_T', 'alpha_u']} for g in ['fresh_ID', 'fresh_OOD15']}
    result['counts'] = {'inputs': len({r['case'] for r in raw}), 'evaluations': len(raw),
                        'point_components': len(read(paths[3]))}
    points=[r for r in read(paths[3]) if r['case']=='fresh_OOD15_000' and r['seed']=='7' and r['point']=='0']
    result['point_example']={'case':'fresh_OOD15_000','x':float(points[0]['x']),'y':float(points[0]['y']),'rows':[]}
    for field in FIELDS:
        b=next(r for r in points if r['field']==field and r['model']=='global_local')
        d=next(r for r in points if r['field']==field and r['model']=='ritz')
        assert float(b['FEM'])==float(d['FEM'])
        result['point_example']['rows'].append({'field':field,'FEM':float(d['FEM']),'B':float(b['PINO']),
                                               'D':float(d['PINO']),'difference':float(d['difference'])})
    for g in ['fresh_ID', 'fresh_OOD15']:
        for k in KEYS:
            b = result['groups'][g]['global_local'][k]['mean']
            d = result['groups'][g]['ritz'][k]['mean']
            assert 0 < d < b, (g, k, b, d)
    assert result['counts'] == {'inputs': 51, 'evaluations': 351, 'point_components': 14040}
    (OUT / 'evidence.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    with (OUT / 'comparison_percent.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(json.dumps({'counts': result['counts'], 'cost': result['cost'], 'reference': result['reference']}, indent=2))


if __name__ == '__main__':
    main()
