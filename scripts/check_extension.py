"""Evaluate frozen checkpoints on explicit new geometries/materials and point values."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import matplotlib.tri as mtri

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import benchmark_mixed_thermoelastic as b
import mixed_thermoelastic_pino as mx
import interface_basis_pino as core

def write_csv(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)

def analytic(points):
    x=points[:,0]; z=np.zeros_like(x); lam,mu=mx.lame(1.)
    beta=mx.thermal_modulus(1.,'paper2d'); m=lam+2*mu
    return np.column_stack((1-x,z+1,z,beta*x*(1-x)/(2*m),z,z-beta/2,
                            lam*beta*(1-2*x)/(2*m)-beta*(1-x),z))

def fem_at_points(ref,a,points):
    finder=mtri.Triangulation(ref['xy'][:,0],ref['xy'][:,1],ref['tri']).get_trifinder()
    ix=finder(points[:,0],points[:,1]); assert (ix>=0).all()
    tri=ref['tri'][ix]; delta=points-ref['xy'][tri[:,0]]
    gn=np.einsum('eni,enf->efi',ref['grad'][ix],ref['nodal'][tri])
    nod=ref['nodal'][tri[:,0]]+np.einsum('efi,ei->ef',gn,delta)
    out=ref['Y'][ix].copy(); old_temperature=out[:,0].copy()
    out[:,[0,3,4]]=nod
    # Strain is constant in P1 elements; thermal stress varies with P1 T.
    E=np.where(ref['phase'][ix],a[4],1.)
    lam=E*mx.NU/((1+mx.NU)*(1-2*mx.NU)); mu=E/(2*(1+mx.NU))
    out[:,5:7]-=(2*(lam+mu)*(nod[:,0]-old_temperature))[:,None]
    assert np.all(ref['phase'][ix]==(np.linalg.norm(points-a[:2],axis=1)<a[2]))
    return out

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',type=Path,default=ROOT/'configs/extension_cases.json')
    parser.add_argument('--output',type=Path,default=ROOT/'runs/extension_check')
    args=parser.parse_args(); out=args.output.resolve()
    if out.exists(): raise FileExistsError('Choose a new output directory')
    cases=json.loads(args.cases.read_text(encoding='utf-8'))
    for case in cases:
        a=np.array(case['a'],float)
        if a.shape!=(5,) or not np.isfinite(a).all() or min(a[2:])<=0 or a[2]>=min(*a[:2],*(1-a[:2])):
            raise ValueError(f'Invalid strictly interior inclusion: {case}')
    out.mkdir(parents=True); torch.set_num_threads(2)
    config=json.loads((ROOT/'configs/gpu_10x.json').read_text()); weights=ROOT/'results/gpu_10x'
    before={name:hashlib.sha256((weights/(name+'.pt')).read_bytes()).hexdigest() for name in b.NETS}
    nets={}
    for name in b.NETS:
        if name.endswith('basis'):
            cls=mx.ThermalBasis if name.startswith('thermal') else mx.MechBasis
            net=cls(config['rank'],config['basis_width'],config['level'])
        else:
            net=mx.MixedPINO('thermal' if name.startswith('thermal') else 'mech',config['grid'],config['low_modes'] if name.endswith('low') else config['high_modes'],config['width'],config['layers'])
        state=torch.load(weights/(name+'.pt'),map_location='cpu',weights_only=True)
        assert all(torch.isfinite(v).all() for v in state.values())
        net.load_state_dict(state,strict=True); nets[name]=net.eval().requires_grad_(False)
    metrics=[]; points_table=[]; references=[]; start=time.perf_counter()
    for idx,case in enumerate(cases):
        av=np.asarray(case['a'],float); a=torch.tensor(av,dtype=torch.float32)[None]
        ref=b.fem_thermoelastic(av,384,48,96,'paper2d')
        coarse=b.fem_thermoelastic(av,192,24,48,'paper2d')
        references.append(dict(case=case['id'],**b.reference_convergence(coarse,ref,av,.04)))
        d=np.linalg.norm(ref['p']-av[:2],axis=1)-av[2]
        good=(d<0)==ref['phase']; near=np.abs(d)<.04
        # Fixed locations plus points on both sides of the moved interface.
        query=np.array([[.17,.23],[.50,.47],[.83,.77],[av[0]+av[2]-.02,av[1]],[av[0]+av[2]+.02,av[1]]])
        fem=fem_at_points(ref,av,query)
        generator=torch.Generator().manual_seed(20261203+idx)
        xf=core.sample_points(a,2048,ring=True,generator=generator)
        xq=core.sample_points(a,2048,ring=True,generator=generator)
        for name in ['low','high','proposed']:
            key='high' if name=='high' else 'low'
            kw=dict(convention='paper2d',ridge=.0001,source='flux')
            if name=='proposed':
                P=mx.Predictor(a,nets['thermal_low'],nets['mech_low'],nets['thermal_basis'],nets['mech_basis'],'proposed',0,**kw)
                P.fit_thermal(xf); P.fit_mech(xf)
            else: P=mx.Predictor(a,nets['thermal_'+key],nets['mech_'+key],mode='base',**kw)
            y=b.eval_fields(P,ref['p'],16384,True)
            row=dict(case=case['id'],scope=case['scope'],model=name,cx=av[0],cy=av[1],radius=av[2],k_ratio=av[3],E_ratio=av[4],
                **b.field_metrics(y,ref['Y'],ref['area'],good,near,8),**b.bc_metrics(P,True),**b.interface_metrics(P,True),**b.residual_metrics(P,xq,True))
            if case['id']=='homogeneous':
                exact=analytic(ref['p'])
                for group,cols in b.GROUPS.items():
                    row['analytic_'+group]=b.rel_l2(y[:,cols],exact[:,cols],ref['area'])
            assert all(np.isfinite(v) for v in row.values() if isinstance(v,(int,float,np.floating)))
            metrics.append(row)
            predictions=b.eval_fields(P,query,100,True)
            exact=analytic(query) if case['id']=='homogeneous' else None
            for j,p in enumerate(query):
                for c,field in enumerate(mx.ORDER):
                    r=dict(case=case['id'],model=name,point=j,x=p[0],y=p[1],field=field,FEM=float(fem[j,c]),PINO=float(predictions[j,c]),difference=float(predictions[j,c]-fem[j,c]),absolute_difference=float(abs(predictions[j,c]-fem[j,c])))
                    if exact is not None: r.update(analytic=float(exact[j,c]),FEM_minus_analytic=float(fem[j,c]-exact[j,c]),PINO_minus_analytic=float(predictions[j,c]-exact[j,c]))
                    points_table.append(r)
            print(case['id'],name, 'T/q/u/s (%)',*[round(100*row['global_'+k],3) for k in ['T','q','u','s']],flush=True)
        write_csv(out/'per_case.csv',metrics); write_csv(out/'point_values.csv',points_table); write_csv(out/'reference_convergence.csv',references)
    after={name:hashlib.sha256((weights/(name+'.pt')).read_bytes()).hexdigest() for name in b.NETS}
    assert before==after
    (out/'metadata.json').write_text(json.dumps(dict(cases=cases,models=['low','high','proposed'],weights_sha256=before,weights_unchanged=True,training_performed=False,online_coefficients='refitted per input by QR; neural weights frozen',fem=[384,48,96],coarse_fem=[192,24,48],query_points=2048,seed=20261203,seconds=time.perf_counter()-start,torch=torch.__version__,point_fem='P1 interpolation for T,u; constant element q; constant strain minus interpolated thermal stress',status='completed'),indent=2),encoding='utf-8')
    fig,axes=plt.subplots(3,4,figsize=(11,8),layout='constrained')
    for ax,case in zip(axes.flat,cases):
        cx,cy,r,k,e=case['a']; ax.add_patch(Circle((.5,.5),.15,fill=False,ls='--',ec='#b9c2ce'))
        ax.add_patch(Circle((cx,cy),r,facecolor='#087f8c33',edgecolor='#087f8c',lw=2))
        ax.set(xlim=(0,1),ylim=(0,1),aspect='equal',xticks=[0,.5,1],yticks=[0,.5,1])
        ax.set_title(case['id']+f'\nk={k:g}, E={e:g}',fontsize=10)
    axes.flat[-1].axis('off'); fig.savefig(out/'test_geometries.png',dpi=160); plt.close(fig)
    print('Completed explicit-input tests; saved network weights unchanged.',flush=True)

if __name__=='__main__': main()
