"""Rebuild summary_*.png from an existing per_case.csv: python replot.py RUN_DIR [RUN_DIR ...]"""
import csv, sys
from pathlib import Path
import benchmark_mixed_thermoelastic as b
for d in map(Path, sys.argv[1:]):
    rows = [{k: (float(v) if k not in ('case', 'group', 'model') and v != '' else v) for k, v in r.items()} for r in csv.DictReader(open(d/'per_case.csv'))]
    for g in sorted({r['group'] for r in rows}): b.plot_summary(d/f'summary_{g}.png', [r for r in rows if r['group'] == g], 'global_s' in rows[0], g)
    print('replotted', d)
