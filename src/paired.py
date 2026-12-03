"""Paired per-case comparison from per_case.csv: python paired.py RUN_DIR metric [metric ...]"""
import csv, sys
import numpy as np
d = sys.argv[1]; rows = list(csv.DictReader(open(d+'/per_case.csv')))
for g in ('ID', 'OOD15'):
    for m in sys.argv[2:]:
        v = {mod: np.array([float(r[m]) for r in rows if r['group'] == g and r['model'] == mod]) for mod in ('low', 'high', 'lift', 'proposed')}
        if not len(v['low']): continue
        p = v['proposed']
        print(f"{g:6s}{m:10s} mean low/high/lift/prop = {v['low'].mean():.4f}/{v['high'].mean():.4f}/{v['lift'].mean():.4f}/{p.mean():.4f} | "
              f"prop better than low in {(p < v['low']).sum()}/{len(p)}, than high in {(p < v['high']).sum()}/{len(p)}, than lift in {(p < v['lift']).sum()}/{len(p)} | "
              f"mean reduction vs low {100*(1-p.mean()/v['low'].mean()):.1f}%, vs high {100*(1-p.mean()/v['high'].mean()):.1f}%")
