"""Atomic evidence writes and strict experiment identity checks."""
import json
import os
from pathlib import Path
import time


def replace_file(source,destination):
    """Keep the prior file intact while a Windows reader briefly denies deletion."""
    for attempt in range(10):
        try:
            os.replace(source,destination)
            return
        except PermissionError as exc:
            if os.name!='nt' or getattr(exc,'winerror',None) not in (5,32,33) or attempt==9:
                raise
            time.sleep(min(.02*2**attempt,.25))


def save_json(path,obj):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8'); replace_file(tmp,path)


def pin_manifest(path,identity):
    path=Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=identity:
            raise ValueError('Experiment identity changed; use a new output directory')
    else: save_json(path,identity)


def atomic_torch_save(obj,path):
    import torch
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    torch.save(obj,tmp); replace_file(tmp,path)


def check_case(bundle,cid,models):
    expected={(cid,m,s) for m,s in models}
    rows=bundle['rows']; points=bundle['points']; refs=bundle['references']
    if len(rows)!=len(expected) or {(r['case'],r['model'],r['seed']) for r in rows}!=expected:
        raise ValueError('Incomplete case metrics')
    pointkeys={(r['case'],r['model'],r['seed'],r['point'],r['field']) for r in points}
    if len(points)!=40*len(expected) or len(pointkeys)!=len(points): raise ValueError('Incomplete point records')
    for key in expected:
        sub=[r for r in points if (r['case'],r['model'],r['seed'])==key]
        if len(sub)!=40 or {r['point'] for r in sub}!=set(range(5)): raise ValueError('Incomplete point/model group')
    if len(refs)!=1 or refs[0]['case']!=cid: raise ValueError('Incomplete FEM reference')
    return bundle


def save_case(path,cid,models,rows,points,refs):
    bundle=check_case(dict(rows=rows,points=points,references=refs),cid,models)
    save_json(path,bundle)


def load_case(path,cid,models):
    return check_case(json.loads(Path(path).read_text(encoding='utf-8')),cid,models)
