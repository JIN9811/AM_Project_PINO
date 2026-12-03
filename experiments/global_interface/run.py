"""Train additional correction bases on frozen High operators; no FEM targets."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from datetime import datetime,timezone
import torch
from model import CorrectionBasis, ROOT, VARIANTS
import mixed_thermoelastic_pino as mx
import interface_basis_pino as core
from evidence import pin_manifest, atomic_torch_save


def save_json(path,obj):
    path=Path(path); tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8'); os.replace(tmp,path)


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_bases(device,include_low=False):
    conf=json.loads((ROOT/'configs/gpu_10x.json').read_text())
    nets={}
    for suffix in (['low','high'] if include_low else ['high']):
        for kind,prefix in [('thermal','thermal'),('mech','mech')]:
            net=mx.MixedPINO(kind,conf['grid'],conf[suffix+'_modes'],conf['width'],conf['layers']).to(device)
            net.load_state_dict(torch.load(ROOT/'results/gpu_10x'/f'{prefix}_{suffix}.pt',map_location=device,weights_only=True))
            nets[f'{prefix}_{suffix}']=net.eval().requires_grad_(False)
    if include_low:
        for kind,cls in [('thermal',mx.ThermalBasis),('mech',mx.MechBasis)]:
            net=cls(conf['rank'],conf['basis_width'],0).to(device)
            net.load_state_dict(torch.load(ROOT/'results/gpu_10x'/f'{kind}_basis.pt',map_location=device,weights_only=True))
            nets[kind+'_basis']=net.eval().requires_grad_(False)
    return nets


def make_basis(kind,variant,cfg,device):
    return CorrectionBasis(kind,variant,cfg['local_rank'],cfg['global_rank'],cfg['width']).to(device)


def predictor(a,nets,tb,mb=None):
    return mx.Predictor(a,nets['thermal_high'],nets['mech_high'],tb,mb,'proposed',0)


def objective(a,xf,xq,nets,basis,tb,kind,train,ridge,diversity):
    P=predictor(a,nets,basis if kind=='thermal' else tb,None if kind=='thermal' else basis)
    P.ridge=ridge
    if kind=='thermal':
        c=P.fit_thermal(xf,train=train)
        r,D=P.diag['thermal']; rq,Dq=mx.thermal_system(P.thermal0,basis,a,xq,train=train)
    else:
        P.fit_thermal(xf)
        c=P.fit_mech(xf,train=train)
        r,D=P.diag['mech']
        with torch.no_grad(): T=P.thermal(xq)[...,0]
        rq,Dq=mx.mech_system(P.mech0,basis,a,xq,T,train=train)
    res=rq+torch.einsum('bnr,br->bn',Dq,c)
    raw=res.square().mean()
    norm=torch.nn.functional.normalize(D,dim=1,eps=1e-6)
    gram=norm.transpose(1,2)@norm
    eye=torch.eye(basis.rank,device=a.device)[None]
    div=((gram-eye)*(1-eye)).square().mean()
    return raw+diversity*div,raw


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/global_interface.json')
    p.add_argument('--output',type=Path,default=ROOT/'runs/global_interface')
    p.add_argument('--device',default='cuda'); p.add_argument('--resume',action='store_true')
    p.add_argument('--steps',type=int); p.add_argument('--seeds',type=int,nargs='+'); p.add_argument('--variants',nargs='+',choices=VARIANTS)
    args=p.parse_args(); cfg=json.loads(args.config.read_text(encoding='utf-8'))
    for key in ['steps','seeds','variants']:
        if getattr(args,key) is not None: cfg[key]=getattr(args,key)
    if cfg['steps']<1: raise ValueError('steps must be positive')
    out=args.output.resolve()
    if out.exists() and not args.resume: raise FileExistsError('Use a new directory or --resume with identical config')
    out.mkdir(parents=True,exist_ok=True)
    if (out/'config.json').exists() and json.loads((out/'config.json').read_text())!=cfg:
        raise ValueError('Resume configuration differs')
    save_json(out/'config.json',cfg)
    torch.set_num_threads(2); device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.backends.cuda.matmul.allow_tf32=False
    weights={p.name:digest(p) for p in (ROOT/'results/gpu_10x').glob('*.pt')}
    identity=dict(config=cfg,base_sha256=weights,device=str(device),torch=torch.__version__,
                  model_sha256=digest(Path(__file__).with_name('model.py')),
                  numerical_sources={name:digest(ROOT/'src'/name) for name in ['mixed_thermoelastic_pino.py','interface_basis_pino.py']})
    manifest=out/'training_manifest.json'
    if args.resume and not manifest.exists():
        raise ValueError('Run has no pinned manifest; verify its original provenance before migration')
    pin_manifest(manifest,identity)
    if (out/'training_metadata.json').exists():
        for seed in cfg['seeds']:
            for variant in cfg['variants']:
                for kind in ['thermal','mech']:
                    folder=out/f'{variant}_seed{seed}'
                    if not (folder/f'{kind}_completed.json').exists() or not (folder/f'{kind}_best.pt').exists():
                        raise ValueError('Final metadata exists but trained models are missing')
        print('Training already complete; existing timings and provenance preserved.',flush=True)
        return
    nets=load_bases(device)
    vg=torch.Generator(device=device).manual_seed(cfg['validation_seed'])
    va=mx.sample_cases(cfg['validation_cases'],device,generator=vg)
    vf=core.sample_points(va,cfg['validation_points'],ring=True,generator=vg)
    vq=core.sample_points(va,cfg['validation_points'],ring=True,generator=vg)
    total=len(cfg['seeds'])*len(cfg['variants'])*2*cfg['steps']; completed=0; start=time.perf_counter()
    for seed in cfg['seeds']:
        for variant in cfg['variants']:
            folder=out/f'{variant}_seed{seed}'; folder.mkdir(exist_ok=True); tb=None
            for kind in ['thermal','mech']:
                torch.manual_seed(seed+(22 if kind=='thermal' else 44))
                basis=make_basis(kind,variant,cfg,device)
                done=folder/f'{kind}_completed.json'
                if done.exists():
                    basis.load_state_dict(torch.load(folder/f'{kind}_best.pt',map_location=device,weights_only=True))
                    basis.eval().requires_grad_(False)
                    if kind=='thermal': tb=basis
                    completed+=cfg['steps']; continue
                opt=torch.optim.Adam(basis.parameters(),lr=cfg['lr'])
                sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,cfg['steps'],eta_min=cfg['lr']*.05)
                torch.manual_seed(seed+(1100 if kind=='thermal' else 2200))
                history=[]; validation=[]; best=float('inf'); best_step=0; first=0; previous_seconds=0.
                checkpoint=folder/f'{kind}_resume.pt'
                if checkpoint.exists():
                    state=torch.load(checkpoint,map_location=device,weights_only=False)
                    basis.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); sched.load_state_dict(state['scheduler'])
                    torch.set_rng_state(state['cpu_rng'].cpu())
                    if device.type=='cuda': torch.cuda.set_rng_state(state['cuda_rng'].cpu())
                    history=state['history']; validation=state['validation']; best=state['best']; best_step=state['best_step']
                    first=len(history); previous_seconds=state['seconds']
                stage_start=time.perf_counter()
                for step in range(first,cfg['steps']):
                    a=mx.sample_cases(cfg['batch'],device)
                    xf=core.sample_points(a,cfg['points'],ring=True); xq=core.sample_points(a,cfg['points'],ring=True)
                    loss,raw=objective(a,xf,xq,nets,basis,tb,kind,True,cfg['ridge'],cfg['diversity'])
                    if not torch.isfinite(loss): raise FloatingPointError(f'{variant} {seed} {kind} {step}')
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(basis.parameters(),1.); opt.step(); sched.step()
                    history.append(raw.item())
                    if (step+1)%cfg['checkpoint_every']==0 or step+1==cfg['steps']:
                        _,v=objective(va,vf,vq,nets,basis,tb,kind,False,cfg['ridge'],0.)
                        value=v.item(); validation.append({'step':step+1,'physics_loss':value})
                        if not math.isfinite(value): raise FloatingPointError('Invalid validation')
                        if value<best:
                            best=value; best_step=step+1; atomic_torch_save(basis.state_dict(),folder/f'{kind}_best.pt')
                        atomic_torch_save(basis.state_dict(),folder/f'{kind}_step{step+1:05d}.pt')
                        seconds=previous_seconds+time.perf_counter()-stage_start
                        atomic_torch_save(dict(model=basis.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
                            cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if device.type=='cuda' else None,
                            history=history,validation=validation,best=best,best_step=best_step,seconds=seconds),checkpoint)
                        save_json(folder/f'{kind}_history.json',dict(loss=history,validation=validation))
                    if (step+1)%50==0 or step==0 or step+1==cfg['steps']:
                        elapsed=time.perf_counter()-start; count=completed+step+1
                        save_json(out/'status.json',dict(status='training',variant=variant,seed=seed,physics=kind,step=step+1,
                            stage_steps=cfg['steps'],completed_steps=count,total_steps=total,percent=100*count/total,
                            loss=history[-1],elapsed_seconds=elapsed,updated=datetime.now(timezone.utc).isoformat()))
                        print(f'{variant} seed={seed} {kind} {step+1}/{cfg["steps"]} loss={history[-1]:.6g} total={100*count/total:.1f}%',flush=True)
                save_json(done,dict(steps=cfg['steps'],selected_step=best_step,validation_physics_loss=best,
                    seconds=previous_seconds+time.perf_counter()-stage_start,parameters=mx.nparams(basis)))
                basis.load_state_dict(torch.load(folder/f'{kind}_best.pt',map_location=device,weights_only=True))
                basis.eval().requires_grad_(False)
                if kind=='thermal': tb=basis
                completed+=cfg['steps']
    assert weights=={p.name:digest(p) for p in (ROOT/'results/gpu_10x').glob('*.pt')}
    save_json(out/'training_metadata.json',dict(status='completed',config=cfg,base_sha256=weights,base_weights_unchanged=True,
        torch=torch.__version__,device=str(device),gpu=torch.cuda.get_device_name() if device.type=='cuda' else None,
        seconds_this_invocation=time.perf_counter()-start,checkpoint_selection='minimum fixed validation physics residual; no FEM',
        seed_scope='correction initialization and training samples only; shared frozen seed-7 High base'))
    save_json(out/'status.json',dict(status='training_completed',percent=100,completed_steps=total,total_steps=total))


if __name__=='__main__': main()
