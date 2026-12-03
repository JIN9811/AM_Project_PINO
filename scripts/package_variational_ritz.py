"""Publish only validated, reproducible Ritz evidence, without FEM caches."""
import hashlib
import json
from pathlib import Path
import shutil
from validate_variational_ritz import validate

ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'runs/variational_ritz'; target=ROOT/'results/variational_ritz'
validate(source)
files=[p for p in source.iterdir() if p.is_file() and p.suffix in ['.json','.csv','.npz']]
pairs=[(p,p.relative_to(source)) for p in files]
pairs += [(p,p.relative_to(source)) for p in (source/'coefficients').glob('*.npz')]
pairs += [(p,Path('diagnostics')/p.name) for p in (source/'cases').glob('*_diagnostics.json')]
pairs += [(p,p.relative_to(source)) for p in (source/'diagnostic_refresh').rglob('*') if p.is_file()]
pairs += [(p,p.relative_to(source)) for p in (source/'center_correction').rglob('*') if p.is_file()]
pairs += [(p,Path('sensitivity')/p.name) for p in (ROOT/'runs/ritz_sensitivity').iterdir() if p.suffix in ['.csv','.json']]
for name in ['ritz_development.json','ritz_development_enriched.json','ritz_development_calibrated.json']:
    p=ROOT/'runs'/name
    if p.exists(): pairs.append((p,Path('development')/p.name))
hashes={}
for p,relative in pairs:
    dst=target/relative; dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists() and dst.read_bytes()!=p.read_bytes(): raise ValueError('Conflicting evidence: '+str(relative))
    if not dst.exists(): shutil.copyfile(p,dst)
    hashes[relative.as_posix()]=hashlib.sha256(dst.read_bytes()).hexdigest()
(target/'packaged_evidence_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n',encoding='utf-8',newline='\n')
validate(target)
print('Published',len(pairs),'evidence files; no FEM caches or new network weights.')
