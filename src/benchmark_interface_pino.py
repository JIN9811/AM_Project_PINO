"""Compare low/high-mode PINO, interface lifting and learned-basis correction.
Requires interface_basis_pino.py in the same directory. Evaluation-only P1 FEM
reference (not ADINA); no FEM data used in neural training. Dimensionless domain.
"""
import argparse, csv, json, math, time
from pathlib import Path
from copy import copy
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import interface_basis_pino as core

MODELS=('low','high','lift','proposed')
LABELS={'low':'Low-mode PINO','high':'High-mode PINO','lift':'Low + lifting','proposed':'Low + learned basis'}

def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)

def timed(fn,device):
    sync(device); start=time.perf_counter(); out=fn(); sync(device)
    return out,time.perf_counter()-start

def nparams(net):
    return sum(p.numel()*(2 if p.is_complex() else 1) for p in net.parameters())

def csv_write(path,rows):
    if not rows: return
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def fitted_fem(a,nangle=96,ninner=12,nouter=24):
    """Independent conforming P1 FEM, polygonal approximation of circle.
    Rays include all square corners, radial rings align with material interface.
    No heat source; top/bottom natural Neumann; left/right Dirichlet.
    Returns nodal T, element gradients/fluxes and centroid quadrature.
    """
    cx,cy,R,ki=map(float,a); center=np.array([cx,cy]); corners=np.array([[0,0],[1,0],[1,1],[0,1]])
    ca=np.mod(np.arctan2(corners[:,1]-cy,corners[:,0]-cx),2*np.pi)
    angles=np.sort(np.r_[np.linspace(0,2*np.pi,nangle,endpoint=False),ca])
    # Merge nearly identical rays (e.g. a centered inclusion).
    angles=angles[np.r_[True,np.diff(angles)>1e-10]]
    if 2*np.pi-angles[-1]+angles[0]<1e-10: angles=angles[:-1]
    n=len(angles); dirs=np.c_[np.cos(angles),np.sin(angles)]
    with np.errstate(divide='ignore',invalid='ignore'):
        dist=np.where(dirs>0,(1-center)/dirs,-center/dirs)
    dist=np.where(np.abs(dirs)<1e-14,np.inf,dist); wall=dist.min(axis=1)
    if (wall<=R).any(): raise ValueError('inclusion overlaps outer boundary')
    radii=[np.full(n,R*j/ninner) for j in range(1,ninner+1)]
    radii += [R+(wall-R)*j/nouter for j in range(1,nouter+1)]
    xy=np.vstack([center,*[center+rr[:,None]*dirs for rr in radii]])
    xy=np.clip(xy,0,1); tri=[]; phase=[]
    for j in range(n): tri.append((0,1+j,1+(j+1)%n));phase.append(True)
    for ring in range(1,len(radii)):
        p=1+(ring-1)*n; q=1+ring*n
        for j in range(n):
            jn=(j+1)%n
            tri.extend([(p+j,q+j,q+jn),(p+j,q+jn,p+jn)])
            phase.extend([ring<ninner]*2)
    tri=np.asarray(tri); phase=np.asarray(phase); x=xy[tri]
    det=(x[:,1,0]-x[:,0,0])*(x[:,2,1]-x[:,0,1])-(x[:,2,0]-x[:,0,0])*(x[:,1,1]-x[:,0,1])
    if (det<=0).any(): raise RuntimeError('invalid triangle orientation')
    area=det/2
    grad=np.stack([np.stack([x[:,1,1]-x[:,2,1],x[:,2,0]-x[:,1,0]],-1),
                   np.stack([x[:,2,1]-x[:,0,1],x[:,0,0]-x[:,2,0]],-1),
                   np.stack([x[:,0,1]-x[:,1,1],x[:,1,0]-x[:,0,0]],-1)],1)/det[:,None,None]
    k=np.where(phase,ki,1.); ke=(k*area)[:,None,None]*np.einsum('eid,ejd->eij',grad,grad)
    rows=np.broadcast_to(tri[:,:,None],ke.shape).ravel(); cols=np.broadcast_to(tri[:,None,:],ke.shape).ravel()
    K=coo_matrix((ke.ravel(),(rows,cols)),shape=(len(xy),len(xy))).tocsr()
    left=np.isclose(xy[:,0],0,atol=1e-12,rtol=0);right=np.isclose(xy[:,0],1,atol=1e-12,rtol=0)
    fixed=left|right;free=~fixed;T=np.zeros(len(xy));T[left]=1
    T[free]=spsolve(K[free][:,free],-K[free][:,fixed]@T[fixed])
    g=np.einsum('ei,eid->ed',T[tri],grad); q=-k[:,None]*g
    return dict(xy=xy,tri=tri,phase=phase,area=area,T=T,g=g,q=q,p=x.mean(1),Tc=T[tri].mean(1))


def rel_l2(pred,ref,weight):
    pred=np.asarray(pred);ref=np.asarray(ref);weight=np.asarray(weight)
    if pred.ndim==2: weight=weight[:,None]
    den=np.sum(weight*ref**2)
    return float(np.sqrt(np.sum(weight*(pred-ref)**2)/den)) if den>1e-24 else float('nan')


def reference_convergence(coarse,fine,a,band):
    # Evaluate coarse P1 solution at fine triangle centroids, same phase only.
    tr=mtri.Triangulation(coarse['xy'][:,0],coarse['xy'][:,1],coarse['tri'])
    p=fine['p']; ix=tr.get_trifinder()(p[:,0],p[:,1]); safe=np.maximum(ix,0)
    exact=np.linalg.norm(p-np.asarray(a[:2]),axis=1)<a[2]
    good=(ix>=0)&(coarse['phase'][safe]==fine['phase'])&(exact==fine['phase'])
    tri=coarse['tri'][safe]; delta=p-coarse['xy'][tri[:,0]]
    t=coarse['T'][tri[:,0]]+np.sum(coarse['g'][safe]*delta,axis=1)
    near=np.abs(np.linalg.norm(p-np.asarray(a[:2]),axis=1)-a[2])<band
    out={}
    for key,mask in [('global',good),('near',good&near)]:
        out[key+'_T']=rel_l2(t[mask],fine['Tc'][mask],fine['area'][mask]);out[key+'_q']=rel_l2(coarse['q'][safe][mask],fine['q'][mask],fine['area'][mask])
    out['excluded_area_fraction']=float(1-fine['area'][good].sum()/fine['area'].sum())
    return out


def predict(name,coeff,net,a,xy,c=None,phase=None):
    if name in ('low','high'): T,g=core.base_value_grad(coeff,xy)
    else:
        with torch.enable_grad():
            x=xy.detach().clone().requires_grad_(True)
            T=core.admissible_base(coeff,a,x,phase) if name=='lift' else core.corrected(coeff,net,a,x,c,phase)
            g=torch.autograd.grad(T.sum(),x)[0]
    k=core.geometry(a,xy,phase)[4]
    return T.detach(),(-k[...,None]*g).detach()


def fields(name,coeff,net,a,p,c,chunk):
    t=[];q=[]
    for i in range(0,len(p),chunk):
        xy=torch.as_tensor(p[i:i+chunk],device=a.device,dtype=a.dtype)[None]
        ti,qi=predict(name,coeff,net,a,xy,c);t.append(ti.cpu().numpy()[0]);q.append(qi.cpu().numpy()[0])
    return np.concatenate(t),np.concatenate(q)


def trace_metrics(name,coeff,net,a,c):
    ang=torch.arange(128,device=a.device,dtype=a.dtype)*2*math.pi/128
    n=torch.stack((ang.cos(),ang.sin()),-1)[None];p=a[:,None,:2]+a[:,None,2:3]*n
    tm,qm=predict(name,coeff,net,a,p,c,'inside');tp,qp=predict(name,coeff,net,a,p,c,'outside')
    dt=tp-tm;dq=((qp-qm)*n).sum(-1)
    return {'jump_T_max':dt.abs().max().item(),'jump_qn_max':dq.abs().max().item(),'jump_qn_rms':dq.square().mean().sqrt().item()}


def bc_metrics(name,coeff,net,a,c):
    t=torch.linspace(0,1,64,device=a.device)[None];z=torch.zeros_like(t);o=torch.ones_like(t)
    left,_=predict(name,coeff,net,a,torch.stack((z,t),-1),c);right,_=predict(name,coeff,net,a,torch.stack((o,t),-1),c)
    _,qb=predict(name,coeff,net,a,torch.stack((t,z),-1),c);_,qt=predict(name,coeff,net,a,torch.stack((t,o),-1),c)
    return {'bc_T_max':max((left-1).abs().max().item(),right.abs().max().item()),'bc_qy_max':max(qb[...,1].abs().max().item(),qt[...,1].abs().max().item())}


def metrics(T,q,ref,good,near):
    out={}
    for key,mask in [('global',good),('near',good&near)]:
        for f,p,r in [('T',T,ref['Tc']),('qx',q[:,0],ref['q'][:,0]),('qy',q[:,1],ref['q'][:,1]),('q',q,ref['q'])]:
            out[key+'_'+f+'_relL2']=rel_l2(p[mask],r[mask],ref['area'][mask])
    return out


def plot_fields(path,ref,results):
    tri=ref['tri'];xy=ref['xy']; fields_ref=[ref['Tc'],ref['q'][:,0],ref['q'][:,1]]
    fig,axes=plt.subplots(5,3,figsize=(10,13),layout='constrained')
    for j,label in enumerate(['T','qx','qy']):
        vals=[fields_ref[j]]+[results[m][0] if j==0 else results[m][1][:,j-1] for m in MODELS]
        vmin=min(np.nanmin(v) for v in vals);vmax=max(np.nanmax(v) for v in vals)
        if vmax-vmin<1e-12:vmax=vmin+1e-12
        for i,(name,v) in enumerate(zip(['Fitted P1 FEM']+[LABELS[m] for m in MODELS],vals)):
            ax=axes[i,j];im=ax.tripcolor(xy[:,0],xy[:,1],tri,facecolors=v,cmap='coolwarm',vmin=vmin,vmax=vmax)
            ax.set_aspect('equal');ax.set_title(name+' — '+label,fontsize=9);ax.set_xticks([]);ax.set_yticks([])
        fig.colorbar(im,ax=axes[:,j],shrink=.6)
    fig.savefig(path,dpi=160);plt.close(fig)


def plot_summary(path,rows):
    fig,axs=plt.subplots(2,2,figsize=(10,7),layout='constrained')
    for ax,key,label in zip(axs.flat,['global_T_relL2','near_q_relL2','pde_rms','online_seconds'],['Global temperature relative L2','Near-interface flux relative L2','Interior PDE residual RMS','Online time (s)']):
        vals=[[r[key] for r in rows if r['model']==m] for m in MODELS]
        ax.boxplot(vals, tick_labels=['Low','High','Lift','Proposed'],showmeans=True);ax.set_title(label);ax.grid(axis='y',alpha=.2)
    fig.savefig(path,dpi=160);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');p.add_argument('--threads',type=int,default=2);p.add_argument('--seed',type=int,default=7)
    p.add_argument('--grid',type=int,default=32);p.add_argument('--low-modes',type=int,default=6);p.add_argument('--high-modes',type=int,default=12);p.add_argument('--width',type=int,default=24);p.add_argument('--layers',type=int,default=3)
    p.add_argument('--rank',type=int,default=4);p.add_argument('--basis-width',type=int,default=32);p.add_argument('--base-steps',type=int,default=500);p.add_argument('--basis-steps',type=int,default=500);p.add_argument('--batch',type=int,default=4);p.add_argument('--points',type=int,default=256)
    p.add_argument('--high-base-steps',type=int,default=None,help='override high-mode training steps for compute-budget ablations');p.add_argument('--lr',type=float,default=1e-3);p.add_argument('--ridge',type=float,default=1e-4);p.add_argument('--diversity',type=float,default=1e-3)
    p.add_argument('--test-cases',type=int,default=8,help='number per contrast group');p.add_argument('--test-points',type=int,default=1024);p.add_argument('--ood',action='store_true',help='also test k_i/k_m=15 with identical geometries')
    p.add_argument('--near-band',type=float,default=.04);p.add_argument('--fem-angle',type=int,default=96);p.add_argument('--fem-inner',type=int,default=12);p.add_argument('--fem-outer',type=int,default=24);p.add_argument('--check-convergence',action='store_true',help='also solve half-resolution FEM for each test case')
    p.add_argument('--chunk',type=int,default=4096);p.add_argument('--low-checkpoint',type=Path);p.add_argument('--high-checkpoint',type=Path);p.add_argument('--basis-checkpoint',type=Path);p.add_argument('--output',type=Path,default=Path('runs/benchmark'));p.add_argument('--no-plots',action='store_true')
    args=p.parse_args();device=torch.device(args.device);torch.set_num_threads(args.threads);args.output.mkdir(parents=True,exist_ok=True)
    if not (1<=args.low_modes<args.high_modes<args.grid//2):p.error('require 1 <= low < high < grid//2')
    if min(args.test_cases,args.test_points,args.rank,args.fem_inner,args.fem_outer,args.chunk)<1 or args.fem_angle<8 or args.near_band<=0:p.error('invalid count or band')
    times={};models={}
    for name,m,ck in [('low',args.low_modes,args.low_checkpoint),('high',args.high_modes,args.high_checkpoint)]:
        torch.manual_seed(args.seed);net=core.BasePINO(args.grid,m,args.width,args.layers).to(device)
        if ck:
            net.load_state_dict(torch.load(ck,map_location=device,weights_only=True));times[name]=None
        else:
            train_args=copy(args)
            if name=='high' and args.high_base_steps is not None:train_args.base_steps=args.high_base_steps
            if train_args.base_steps<1:p.error('need checkpoint or positive base steps')
            # identical train case/collocation RNG for both architectures
            torch.manual_seed(args.seed+11);_,times[name]=timed(lambda:core.fit_base(net,train_args,device),device)
        net.eval().requires_grad_(False);models[name]=net;torch.save(net.state_dict(),args.output/f'{name}.pt')
    torch.manual_seed(args.seed+22);net=core.BasisNet(args.rank,args.basis_width).to(device)
    if args.basis_checkpoint:
        if not args.low_checkpoint:p.error('basis checkpoint must be paired with its original low checkpoint')
        net.load_state_dict(torch.load(args.basis_checkpoint,map_location=device,weights_only=True));times['basis']=None
    else:
        if args.basis_steps<1:p.error('need basis checkpoint or positive basis steps')
        _,times['basis']=timed(lambda:core.fit_basis(models['low'],net,args,device),device)
    net.eval().requires_grad_(False);torch.save(net.state_dict(),args.output/'basis.pt')
    params={'low':nparams(models['low']),'high':nparams(models['high']),'lift':nparams(models['low']),'proposed':nparams(models['low'])+nparams(net),'basis_only':nparams(net)}
    gen=torch.Generator(device=device).manual_seed(args.seed+100000);cases=core.sample_cases(args.test_cases,device,generator=gen)
    groups=[('ID',cases)]
    if args.ood:
        ood=cases.clone();ood[:,3]=15.;groups.append(('OOD15',ood))
    rows=[];conv=[];refinfo=[]
    # Warm up operators/AD paths outside timing (first case only).
    a=cases[:1];xf=core.sample_points(a,min(args.test_points,128),ring=True,generator=gen)
    with torch.no_grad(): lo=models['low'](a);hi=models['high'](a)
    rr,DD=core.residual_matrix(lo,net,a,xf);cc=core.solve_coeff(rr,DD,args.ridge).detach();predict('proposed',lo,net,a,xf,cc);predict('high',hi,net,a,xf)
    for group,aa in groups:
        for idx,a0 in enumerate(aa):
            a=a0[None]; av=a0.detach().cpu().numpy();cid=f'{group}_{idx:03d}'
            ref,ftime=timed(lambda:fitted_fem(av,args.fem_angle,args.fem_inner,args.fem_outer),torch.device('cpu'))
            d=np.linalg.norm(ref['p']-av[:2],axis=1)-av[2];good=(d<0)==ref['phase'];near=np.abs(d)<args.near_band
            refinfo.append(dict(case=cid,fem_seconds=ftime,nodes=len(ref['xy']),elements=len(ref['tri']),excluded_area_fraction=float(1-ref['area'][good].sum()/ref['area'].sum())))
            if args.check_convergence:
                coarse=fitted_fem(av,max(8,args.fem_angle//2),max(1,args.fem_inner//2),max(1,args.fem_outer//2));conv.append(dict(case=cid,**reference_convergence(coarse,ref,av,args.near_band)))
            # The SAME fit/query collocation points for all models of this geometry.
            # Reset seed per case so ID and OOD use identical point locations.
            cg=torch.Generator(device=device).manual_seed(args.seed+200000+idx)
            xf=core.sample_points(a,args.test_points,ring=True,generator=cg);xq=core.sample_points(a,args.test_points,ring=True,generator=cg)
            results={}
            for name in MODELS:
                def prepare():
                    with torch.no_grad(): cf=models['high' if name=='high' else 'low'](a)
                    if name=='proposed':
                        r,D=core.residual_matrix(cf,net,a,xf);c=core.solve_coeff(r,D,args.ridge).detach()
                    else:c=None
                    return cf,c
                (cf,c),setup=timed(prepare,device)
                (T,q),ft=timed(lambda:fields(name,cf,net,a,ref['p'],c,args.chunk),device)
                r,D=core.residual_matrix(cf,net if name=='proposed' else None,a,xq,lift=name in ('lift','proposed'))
                if name=='proposed':r=r+torch.einsum('bnr,br->bn',D,c)
                row=dict(case=cid,group=group,model=name,cx=float(av[0]),cy=float(av[1]),radius=float(av[2]),contrast=float(av[3]),real_parameters=params[name],setup_seconds=setup,field_seconds=ft,online_seconds=setup+ft,pde_rms=r.square().mean().sqrt().item(),**trace_metrics(name,cf,net,a,c),**bc_metrics(name,cf,net,a,c),**metrics(T,q,ref,good,near))
                rows.append(row);results[name]=(T,q)
                print(f'{cid:9s} {name:9s} near q error={row["near_q_relL2"]:.4g}, PDE RMS={row["pde_rms"]:.4g}, jump={row["jump_qn_max"]:.3g}, online={row["online_seconds"]:.3g}s',flush=True)
            if not args.no_plots and idx==0:plot_fields(args.output/f'fields_{group}.png',ref,results)
    csv_write(args.output/'per_case.csv',rows);csv_write(args.output/'reference_mesh.csv',refinfo);csv_write(args.output/'reference_convergence.csv',conv)
    keys=['global_T_relL2','global_q_relL2','global_qx_relL2','global_qy_relL2','near_T_relL2','near_q_relL2','near_qx_relL2','near_qy_relL2','pde_rms','jump_T_max','jump_qn_max','jump_qn_rms','bc_T_max','bc_qy_max','online_seconds','setup_seconds','field_seconds']
    summary=[]
    for group,_ in groups:
        for name in MODELS:
            subset=[r for r in rows if r['group']==group and r['model']==name];rec={'group':group,'model':name,'n':len(subset),'real_parameters':params[name]}
            for key in keys:
                v=np.array([r[key] for r in subset]);rec[key+'_mean']=float(np.nanmean(v)) if np.isfinite(v).any() else float('nan');rec[key+'_std']=float(np.nanstd(v,ddof=1)) if np.isfinite(v).sum()>1 else float('nan')
            summary.append(rec)
        if not args.no_plots:plot_summary(args.output/f'summary_{group}.png',[r for r in rows if r['group']==group])
    csv_write(args.output/'summary.csv',summary)
    meta=dict(config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},training_seconds=times,real_parameters=params,reference='independent polygon-interface P1 FEM, evaluation only; not ADINA',residual='phasewise k*laplacian(T)/max(k), equal mixture of uniform and ring points; excludes jumps',online_time='operator forward + coefficient fit if applicable + T/q at all FEM centroids; single measured run per case, excludes FEM and evaluation residuals',warning='No validation claim without converged reference and repeated training seeds; high mode changes both spectral encoder and cosine decoder cutoff.')
    (args.output/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('Saved benchmark to',args.output)

if __name__=='__main__':main()
