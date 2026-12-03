"""Geometry-aligned learned-basis PINO, scalar heat conduction prototype.
Domain [0,1]^2; T(0,y)=1, T(1,y)=0; insulated y=0,1.
One circular inclusion, perfect thermal contact, k_matrix=1 (dimensionless).
No FEM data are generated or used. This is NOT the full thermoelastic Mixed PINO.
"""
import argparse
import math
from pathlib import Path
import torch
from torch import nn


class SpectralConv(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.m = modes
        shape = (width, width, modes, modes)
        self.wp = nn.Parameter(torch.randn(*shape, dtype=torch.cfloat) / width)
        self.wn = nn.Parameter(torch.randn(*shape, dtype=torch.cfloat) / width)

    def forward(self, v):
        f = torch.fft.rfft2(v)
        out = torch.zeros_like(f)
        m = self.m
        out[:, :, :m, :m] = torch.einsum('bixy,ioxy->boxy', f[:, :, :m, :m], self.wp)
        out[:, :, -m:, :m] = torch.einsum('bixy,ioxy->boxy', f[:, :, -m:, :m], self.wn)
        return torch.fft.irfft2(out, s=v.shape[-2:])


class BasePINO(nn.Module):
    """FNO encoder + low-mode continuous cosine decoder with exact external BCs."""
    def __init__(self, grid=32, modes=6, width=24, layers=3):
        super().__init__()
        assert 1 <= modes < grid//2
        self.modes = modes
        self.lift = nn.Conv2d(4, width, 1)
        self.spectral = nn.ModuleList([SpectralConv(width, modes) for _ in range(layers)])
        self.local = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.out = nn.Conv2d(width, 1, 1)
        t = (torch.arange(grid, dtype=torch.float32)+0.5)/grid
        xx, yy = torch.meshgrid(t, t, indexing='ij')
        self.register_buffer('gridxy', torch.stack((xx, yy), -1))
        # Orthonormal DCT-II quadrature for continuous cosine coefficients.
        phi = torch.cos(math.pi*t[:, None]*torch.arange(modes)[None, :])
        phi[:, 1:] *= math.sqrt(2)
        self.register_buffer('phi', phi)

    def forward(self, a):
        # a: [batch, 4] = cx, cy, radius, conductivity ratio ki/km
        xy = self.gridxy[None].expand(len(a), -1, -1, -1)
        d = torch.linalg.vector_norm(xy-a[:, None, None, :2], dim=-1)-a[:, None, None, 2]
        k = torch.where(d<0, a[:, None, None, 3], 1.)
        v = torch.cat((xy, d[..., None], k.log()[..., None]), -1).permute(0,3,1,2)
        v = self.lift(v)
        for spec, local in zip(self.spectral, self.local):
            v = torch.nn.functional.gelu(spec(v)+local(v))
        v = self.out(v)[:,0]
        return torch.einsum('im,bij,jn->bmn', self.phi, v, self.phi)/v.shape[-1]**2


def base_value_grad(coeff, xy):
    """Analytic continuous decoder and gradient; also differentiable w.r.t. xy."""
    m = coeff.shape[-1]
    freq = math.pi*torch.arange(m, device=xy.device, dtype=xy.dtype)
    scale = torch.ones_like(freq); scale[1:] = math.sqrt(2)
    x, y = xy.unbind(-1)
    px, py = x[...,None]*freq, y[...,None]*freq
    cx, cy = px.cos()*scale, py.cos()*scale
    dx, dy = -px.sin()*freq*scale, -py.sin()*freq*scale
    def ev(u,v): return torch.einsum('bpm,bmn,bpn->bp',u,coeff,v)
    s = ev(cx,cy); sx=ev(dx,cy); sy=ev(cx,dy)
    b=x*(1-x)
    value=1-x+b*s
    gx=-1+(1-2*x)*s+b*sx; gy=b*sy
    return value, torch.stack((gx,gy),-1)


def geometry(a, xy, phase=None):
    """Signed distance, unit normal, nearest interface point and local band."""
    rel=xy-a[:,None,:2]
    rho=rel.square().sum(-1).clamp_min(1e-16).sqrt()
    n=rel/rho[...,None]
    rad=a[:,None,2]
    d=rho-rad
    gap=torch.minimum(a[:,:2],1-a[:,:2]).min(-1).values-a[:,2]
    ell=torch.minimum(torch.minimum(.45*a[:,2],.8*gap),torch.full_like(gap,.08))[:,None]
    if not bool((ell>0).all()): raise ValueError('Inclusion must lie strictly inside the domain')
    z=d/ell
    w=(1-z.square()).clamp_min(0).pow(3) # C^2 compact support, w(0)=1, w'(0)=0
    inside=d<0 if phase is None else torch.full_like(d,phase=='inside',dtype=torch.bool)
    k=torch.where(inside,a[:,None,3],1.)
    foot=a[:,None,:2]+rad[...,None]*n
    return d,z,w,n,k,foot,ell,inside


def admissible_base(coeff,a,xy,phase=None):
    """Lift base T to common normal flux; preserves outer BCs and T continuity."""
    d,z,w,n,k,foot,ell,inside=geometry(a,xy,phase)
    t,_=base_value_grad(coeff,xy)
    _,g0=base_value_grad(coeff,foot)
    dn=(g0*n).sum(-1)
    ki=a[:,None,3]
    # Common k*dT/dn: harmonic mean conductivity times original derivative.
    flux=2*ki/(1+ki)*dn
    return t+w*d*(flux/k-dn)


class BasisNet(nn.Module):
    """Shared interface-aligned basis in normal/angle coordinates (Option B).
    NN predicts f_j(s), g_j(s), h_j^±(d,s); hard transform imposes jumps.
    The only material dependence here is the analytic 1/k factor.
    """
    def __init__(self, rank=4, width=32):
        super().__init__(); self.rank=rank
        def mlp(inp,out):
            return nn.Sequential(nn.Linear(inp,width),nn.Tanh(),nn.Linear(width,width),nn.Tanh(),nn.Linear(width,out))
        self.trace=mlp(2,2*rank)
        self.interior=mlp(3,2*rank)

    def forward(self,a,xy,phase=None):
        d,z,w,n,k,foot,ell,inside=geometry(a,xy,phase)
        f,g=self.trace(n).chunk(2,-1)
        hm,hp=self.interior(torch.cat((n,z[...,None]),-1)).chunk(2,-1)
        h=torch.where(inside[...,None],hm,hp)
        # z=d/ell. At d=0: value=f; k*dpsi/dn=g/ell on both sides.
        return w[...,None]*(f+z[...,None]*g/k[...,None]+z[...,None].square()*h)


def sample_cases(n,device,contrast=(1.,10.),generator=None):
    u=torch.rand(n,4,device=device,generator=generator)
    cx=.33+.34*u[:,0]; cy=.33+.34*u[:,1]; radius=.10+.10*u[:,2]
    k=torch.exp(math.log(contrast[0])+(math.log(contrast[1])-math.log(contrast[0]))*u[:,3])
    return torch.stack((cx,cy,radius,k),-1)


def sample_points(a,n,ring=False,generator=None):
    b=len(a); dev=a.device
    def rand(*shape): return torch.rand(*shape,device=dev,generator=generator)
    if not ring: return rand(b,n,2)
    # Equal mixture of uniform and interface-band points; intentionally weighted.
    p=n//2
    xy=rand(b,n-p,2)
    _,_,_,_,_,_,ell,_=geometry(a,xy[:,:1])
    ang=2*math.pi*rand(b,p)
    s=2*rand(b,p)-1
    # Do not sample exactly on the material jump.
    s=torch.where(s>=0,.02+.96*s,-.02+.96*s)
    rho=a[:,None,2]+ell*s
    near=a[:,None,:2]+rho[...,None]*torch.stack((ang.cos(),ang.sin()),-1)
    return torch.cat((xy,near),1)


def laplacian_columns(fn,xy,train=False):
    """Autodiff only within each phase, never differentiate through a jump.
    fn must be pointwise in xy. Output shapes [B,N,r] (scalar r=1 allowed).
    """
    with torch.enable_grad():
        x=xy.detach().clone().requires_grad_(True)
        v=fn(x)
        if v.ndim==2: v=v[...,None]
        laps=[]
        for j in range(v.shape[-1]):
            g=torch.autograd.grad(v[...,j].sum(),x,create_graph=True,retain_graph=True)[0]
            dxx=torch.autograd.grad(g[...,0].sum(),x,create_graph=train,retain_graph=True)[0][...,0]
            dyy=torch.autograd.grad(g[...,1].sum(),x,create_graph=train,retain_graph=True)[0][...,1]
            laps.append(dxx+dyy)
        lap=torch.stack(laps,-1)
    return lap if train else lap.detach()


def residual_matrix(base_coeff,net,a,xy,train=False,lift=True):
    # k is piecewise constant; PDE residual is k*Laplacian(T) in each phase.
    # Normalize by max(k) to balance material contrasts across samples.
    *_,k,foot,ell,inside=geometry(a,xy)
    scale=k/torch.maximum(a[:,None,3],torch.ones_like(k))
    f=(lambda x:admissible_base(base_coeff,a,x)) if lift else (lambda x:base_value_grad(base_coeff,x)[0])
    r0=laplacian_columns(f,xy)[...,0]*scale
    D=laplacian_columns(lambda x:net(a,x),xy,train=train)*scale[...,None] if net is not None else None
    return r0,D


def solve_coeff(r0,D,ridge=1e-4):
    """Differentiable, column-scaled regularized reduced least squares.
    Solve augmented system by QR in float64; no explicit pseudoinverse.
    """
    n=D.shape[1]; r=D.shape[-1]
    col=(D.square().mean(1)+1e-10).sqrt()
    S=(D/col[:,None,:]).double()/math.sqrt(n)
    rhs=-r0.double()[...,None]/math.sqrt(n)
    eye=torch.eye(r,dtype=S.dtype,device=S.device)[None].expand(len(D),-1,-1)
    aug=torch.cat((S,math.sqrt(ridge)*eye),1)
    rhs=torch.cat((rhs,torch.zeros(len(D),r,1,dtype=S.dtype,device=S.device)),1)
    Q,R=torch.linalg.qr(aug,mode='reduced')
    v=torch.linalg.solve_triangular(R,Q.transpose(-2,-1)@rhs,upper=True)
    return v[...,0].to(D.dtype)/col


def fit_base(model,args,device):
    opt=torch.optim.Adam(model.parameters(),lr=args.lr)
    for it in range(args.base_steps):
        a=sample_cases(args.batch,device); xy=sample_points(a,args.points)
        coeff=model(a); _,g=base_value_grad(coeff,xy)
        k=geometry(a,xy)[4]
        # Weak/energy PINO objective, no FEM targets. Dirichlet and insulation hard.
        loss=(k*g.square().sum(-1)/a[:,None,3]).mean()
        opt.zero_grad();loss.backward();opt.step()
        if it==0 or (it+1)%max(1,args.base_steps//5)==0:
            print(f'base {it+1:5d}/{args.base_steps}: energy={loss.item():.5g}',flush=True)


def fit_basis(base,net,args,device):
    opt=torch.optim.Adam(net.parameters(),lr=args.lr)
    base.eval();base.requires_grad_(False)
    for it in range(args.basis_steps):
        a=sample_cases(args.batch,device)
        with torch.no_grad(): coeff=base(a)
        xfit=sample_points(a,args.points,ring=True)
        xquery=sample_points(a,args.points,ring=True)
        r0,D=residual_matrix(coeff,net,a,xfit,train=True)
        c=solve_coeff(r0,D,args.ridge)
        rq,Dq=residual_matrix(coeff,net,a,xquery,train=True)
        res=rq+torch.einsum('bnr,br->bn',Dq,c)
        # Outer loss evaluated on independent collocation points, backprop through c*.
        loss=res.square().mean()
        norm=torch.nn.functional.normalize(D,dim=1,eps=1e-6)
        gram=norm.transpose(1,2)@norm
        eye=torch.eye(net.rank,device=device)[None]
        diversity=((gram-eye)*(1-eye)).square().mean()
        objective=loss+args.diversity*diversity
        opt.zero_grad();objective.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.0);opt.step()
        if it==0 or (it+1)%max(1,args.basis_steps//5)==0:
            print(f'basis {it+1:5d}/{args.basis_steps}: query RMS={loss.sqrt().item():.5g} diversity={diversity.item():.4g}',flush=True)


def corrected(coeff,net,a,xy,c,phase=None):
    return admissible_base(coeff,a,xy,phase)+torch.einsum('bnr,br->bn',net(a,xy,phase),c)


def trace_check(coeff,net,a,c):
    ang=torch.arange(96,device=a.device,dtype=a.dtype)*2*math.pi/96
    n=torch.stack((ang.cos(),ang.sin()),-1)[None].expand(len(a),-1,-1)
    xy=a[:,None,:2]+a[:,None,2:3]*n
    def trace(side):
        x=xy.detach().clone().requires_grad_(True)
        t=corrected(coeff,net,a,x,c,phase=side)
        g=torch.autograd.grad(t.sum(),x)[0]
        k=a[:,None,3] if side=='inside' else 1.
        return t.detach(),(-k*(g*n).sum(-1)).detach()
    t1,q1=trace('inside');t2,q2=trace('outside')
    # Exact one-sided traces, not two finite-offset sample points.
    return (t1-t2).abs().max().item(),(q1-q2).abs().max().item()


def boundary_check(coeff,net,a,c):
    t=torch.linspace(0,1,64,device=a.device)[None].expand(len(a),-1)
    z=torch.zeros_like(t);o=torch.ones_like(t)
    def ev(x,y):
        xy=torch.stack((x,y),-1).requires_grad_(True)
        v=corrected(coeff,net,a,xy,c)
        g=torch.autograd.grad(v.sum(),xy)[0]
        return v.detach(),g.detach()
    left,_=ev(z,t); right,_=ev(o,t);_,gb=ev(t,z);_,gt=ev(t,o)
    return max((left-1).abs().max().item(),right.abs().max().item()),max(gb[...,1].abs().max().item(),gt[...,1].abs().max().item())


def evaluate(base,net,args,device):
    base.eval();net.eval()
    a=sample_cases(args.test_cases,device,contrast=(1.,10.))
    # Independent OOD material-contrast case(s), not included in training.
    if args.ood: a[:,3]=15.
    with torch.no_grad(): coeff=base(a)
    xfit=sample_points(a,args.test_points,ring=True)
    r,D=residual_matrix(coeff,net,a,xfit)
    c=solve_coeff(r,D,args.ridge).detach()
    xquery=sample_points(a,args.test_points,ring=True)
    raw,_=residual_matrix(coeff,None,a,xquery,lift=False)
    lifted,Dq=residual_matrix(coeff,net,a,xquery)
    final=lifted+torch.einsum('bnr,br->bn',Dq,c)
    fit= r+torch.einsum('bnr,br->bn',D,c)
    rms=lambda v:v.square().mean().sqrt().item()
    jumpT,jumpQ=trace_check(coeff,net,a,c)
    ang=torch.arange(96,device=device,dtype=a.dtype)*2*math.pi/96
    normal=torch.stack((ang.cos(),ang.sin()),-1)[None].expand(len(a),-1,-1)
    trace_xy=a[:,None,:2]+a[:,None,2:3]*normal
    _,raw_grad=base_value_grad(coeff,trace_xy)
    raw_jumpQ=((a[:,None,3]-1)*(raw_grad*normal).sum(-1)).abs().max().item()
    bcT,bcQ=boundary_check(coeff,net,a,c)
    print(f'fit collocation residual RMS: lifted={rms(r):.6g}, corrected={rms(fit):.6g}')
    print(f'independent query residual RMS: raw={rms(raw):.6g}, lifted={rms(lifted):.6g}, corrected={rms(final):.6g}')
    print(f'max interface jumps: T={jumpT:.3e}, q_n={jumpQ:.3e} (raw q_n jump={raw_jumpQ:.3e})')
    print(f'max outer BC residual: T={bcT:.3e}, dT/dy={bcQ:.3e}')
    assert jumpT<2e-4 and jumpQ<2e-3 and bcT<2e-5 and bcQ<2e-5,'hard-constraint check failed'
    # Save a held-out prediction and the analytic one-sided material flux (dimensionless).
    grid=torch.linspace(0,1,args.plot_grid,device=device)
    xx,yy=torch.meshgrid(grid,grid,indexing='ij')
    xy=torch.stack((xx,yy),-1).reshape(1,-1,2).expand(len(a),-1,-1).clone().requires_grad_(True)
    T=corrected(coeff,net,a,xy,c);g=torch.autograd.grad(T.sum(),xy)[0]
    q=-geometry(a,xy)[4][...,None]*g
    Traw,_=base_value_grad(coeff,xy)
    Tlift=admissible_base(coeff,a,xy)
    torch.save(dict(a=a.cpu(),xy=xy.detach().cpu(),T_raw=Traw.detach().cpu(),T_lifted=Tlift.detach().cpu(),T=T.detach().cpu(),q=q.detach().cpu(),c=c.cpu()),Path(args.output)/'predictions.pt')
    print('No FEM reference supplied: residual and hard-constraint checks only; field error is unverified.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed',type=int,default=7);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--grid',type=int,default=32);p.add_argument('--modes',type=int,default=6)
    p.add_argument('--width',type=int,default=24);p.add_argument('--layers',type=int,default=3)
    p.add_argument('--rank',type=int,default=4);p.add_argument('--basis-width',type=int,default=32)
    p.add_argument('--base-steps',type=int,default=500);p.add_argument('--basis-steps',type=int,default=500)
    p.add_argument('--batch',type=int,default=4);p.add_argument('--points',type=int,default=256)
    p.add_argument('--test-points',type=int,default=1024);p.add_argument('--test-cases',type=int,default=4)
    p.add_argument('--plot-grid',type=int,default=65)
    p.add_argument('--lr',type=float,default=1e-3);p.add_argument('--ridge',type=float,default=1e-4)
    p.add_argument('--diversity',type=float,default=1e-3)
    p.add_argument('--base-checkpoint',type=Path,default=None,help='Checkpoint from this exact BasePINO architecture')
    p.add_argument('--basis-checkpoint',type=Path,default=None,help='Checkpoint from this exact BasisNet architecture, paired with the base')
    p.add_argument('--output',default='runs/interface_basis');p.add_argument('--ood',action='store_true')
    args=p.parse_args();torch.manual_seed(args.seed);torch.set_num_threads(args.threads)
    device=torch.device(args.device);Path(args.output).mkdir(parents=True,exist_ok=True)
    base=BasePINO(args.grid,args.modes,args.width,args.layers).to(device)
    net=BasisNet(args.rank,args.basis_width).to(device)
    if args.base_checkpoint:base.load_state_dict(torch.load(args.base_checkpoint,map_location=device,weights_only=True))
    else:
        if args.base_steps<1:raise ValueError('Need a trained base checkpoint or base_steps >= 1')
        fit_base(base,args,device)
    base.eval();base.requires_grad_(False)
    if args.basis_checkpoint:net.load_state_dict(torch.load(args.basis_checkpoint,map_location=device,weights_only=True))
    else: fit_basis(base,net,args,device)
    torch.save(base.state_dict(),Path(args.output)/'base.pt');torch.save(net.state_dict(),Path(args.output)/'basis.pt')
    # Reset evaluation stream so changing number of training iterations does not change test points.
    torch.manual_seed(args.seed+100000)
    evaluate(base,net,args,device)

if __name__=='__main__': main()
