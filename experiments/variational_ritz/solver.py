"""Chapter 4 Rayleigh-Ritz inference correction; no FEM data or neural retraining.

Essential boundary conditions are exact. Interface normal flux/traction are weak
conditions of the energy principle, not pointwise hard constraints in this space.
"""
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
import mixed_thermoelastic_pino as mx


def band_width(a):
    gap=min(a[0],a[1],1-a[0],1-a[1])-a[2]
    ell=min(.45*a[2],.8*gap,.08)
    if ell<=0 or min(a[2:])<=0: raise ValueError('Positive materials and an interior circle are required')
    return ell


def quadrature(a,n_angle=24,n_radial=16):
    """Gauss integration of the square in polar sectors; split every material kink."""
    a=np.asarray(a,float); ell=band_width(a); cx,cy,R=a[:3]
    corners=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])-a[:2]
    angles=np.mod(np.arctan2(corners[:,1],corners[:,0]),2*np.pi)
    cuts=np.r_[0.,np.sort(angles),2*np.pi]
    zt,wt=np.polynomial.legendre.leggauss(n_angle)
    zr,wr=np.polynomial.legendre.leggauss(n_radial)
    positions=[]; weights=[]
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        theta=(lo+hi)/2+(hi-lo)/2*zt; tw=(hi-lo)/2*wt
        nx,ny=np.cos(theta),np.sin(theta)
        rb=np.minimum(np.where(nx>0,1-cx,-cx)/nx,np.where(ny>0,1-cy,-cy)/ny)
        ends=[np.zeros_like(rb),np.full_like(rb,R-ell),np.full_like(rb,R),np.full_like(rb,R+ell),rb]
        for rlo,rhi in zip(ends[:-1],ends[1:]):
            r=(rlo[:,None]+rhi[:,None])/2+(rhi-rlo)[:,None]/2*zr
            w=tw[:,None]*(rhi-rlo)[:,None]/2*wr*r
            positions.append(np.stack((cx+r*nx[:,None],cy+r*ny[:,None]),-1).reshape(-1,2))
            weights.append(w.ravel())
    return np.concatenate(positions),np.concatenate(weights)


def trial_basis(a,xy,axis,global_modes=8,angular_modes=12,phase=None,global_family='cosine',harmonic_modes=0):
    """Return scalar trials [B,N,r] and analytic gradients [B,N,r,2]."""
    x,y=xy.unbind(-1); freq=math.pi*torch.arange(global_modes,dtype=xy.dtype,device=xy.device)
    cx,cy=torch.cos(x[...,None]*freq),torch.cos(y[...,None]*freq)
    dx,dy=-torch.sin(x[...,None]*freq)*freq,-torch.sin(y[...,None]*freq)*freq
    if global_family=='legendre':
        def polynomials(t):
            s=2*t-1; p=[torch.ones_like(t)]; dp=[torch.zeros_like(t)]
            if global_modes>1: p.append(s); dp.append(torch.full_like(t,2.))
            for j in range(2,global_modes):
                p.append(((2*j-1)*s*p[-1]-(j-1)*p[-2])/j)
                dp.append(((2*j-1)*(2*p[-2]+s*dp[-1])-(j-1)*dp[-2])/j)
            return torch.stack(p,-1),torch.stack(dp,-1)
        cx,dx=polynomials(x); cy,dy=polynomials(y)
    elif global_family!='cosine': raise ValueError(global_family)
    phi=(cx[..., :,None]*cy[...,None,:]).flatten(-2)
    px=(dx[..., :,None]*cy[...,None,:]).flatten(-2)
    py=(cx[..., :,None]*dy[...,None,:]).flatten(-2)
    v=x if axis==0 else y; mask=4*v*(1-v); dm=4*(1-2*v)
    global_value=mask[...,None]*phi
    global_grad=torch.stack((mask[...,None]*px+(dm[...,None]*phi if axis==0 else 0),
                             mask[...,None]*py+(dm[...,None]*phi if axis==1 else 0)),-1)
    if angular_modes<0: return global_value,global_grad
    rel=xy-a[:,None,:2]; rho=rel.square().sum(-1).clamp_min(1e-28).sqrt()
    n=rel/rho[...,None]
    gap=torch.minimum(a[:,:2],1-a[:,:2]).min(-1).values-a[:,2]
    ell=torch.minimum(torch.minimum(.45*a[:,2],.8*gap),torch.full_like(gap,.08))[:,None]
    z=(rho-a[:,None,2])/ell
    h=(1-z*z).clamp_min(0); w=h**3; dw=-6*z*h*h
    sign=torch.where(z<0,-torch.ones_like(z),torch.ones_like(z))
    if phase is not None: sign=torch.full_like(z,-1. if phase=='inside' else 1.)
    # A requested trace is a smooth one-sided extension, including for autograd.
    az=z.abs() if phase is None else z*sign
    radial=torch.stack((torch.ones_like(z),z,az,z*z,z*az),-1)
    dr=torch.stack((torch.zeros_like(z),torch.ones_like(z),sign,2*z,2*az),-1)
    f=w[...,None]*radial; df=(dw[...,None]*radial+w[...,None]*dr)/ell[...,None]
    central=rel.square().sum(-1)<(a[:,None,2]*1e-8).square()
    # Avoid atan2(0,0) even in an inactive branch of forward-mode autodiff.
    angle_rel=torch.where(central[...,None],torch.stack((torch.ones_like(x),torch.zeros_like(x)),-1),rel)
    theta=torch.atan2(angle_rel[...,1],angle_rel[...,0])
    m=torch.arange(1,angular_modes+1,dtype=xy.dtype,device=xy.device)
    cs,sn=torch.cos(theta[...,None]*m),torch.sin(theta[...,None]*m)
    H=torch.cat((torch.ones_like(theta[...,None]),cs,sn),-1)
    Ht=torch.cat((torch.zeros_like(theta[...,None]),-sn*m,cs*m),-1)
    tangent=torch.stack((-n[...,1],n[...,0]),-1)
    local=(f[..., :,None]*H[...,None,:]).flatten(-2)
    gr=(df[..., :,None]*H[...,None,:]).flatten(-2)
    gt=(f[..., :,None]*Ht[...,None,:]).flatten(-2)/rho[...,None]
    grad=gr[...,None]*n[...,None,:]+gt[...,None]*tangent[...,None,:]
    if harmonic_modes:
        orders=torch.arange(1,harmonic_modes+1,dtype=xy.dtype,device=xy.device)
        inside=z<0 if phase is None else torch.full_like(z,phase=='inside',dtype=torch.bool)
        ratio=rho/a[:,None,2]
        radial_h=torch.where(inside[...,None],ratio[...,None]**orders,ratio[...,None]**(-orders))
        radial_d=radial_h*orders/rho[...,None]*torch.where(inside,-1.,1.)[...,None]*(-1.)
        angle=torch.cat((torch.cos(theta[...,None]*orders),torch.sin(theta[...,None]*orders)),-1)
        angle_d=torch.cat((-torch.sin(theta[...,None]*orders)*orders,torch.cos(theta[...,None]*orders)*orders),-1)
        hh=radial_h.repeat(1,1,2)*angle
        hg=radial_d.repeat(1,1,2)[...,None]*angle[...,None]*n[...,None,:]+(radial_h.repeat(1,1,2)*angle_d/rho[...,None])[...,None]*tangent[...,None,:]
        if central.any():
            if phase=='outside': raise ValueError('Exterior harmonic trace is singular at the inclusion center')
            zeta=torch.complex(rel[...,0],rel[...,1])/a[:,None,2]
            power=torch.stack([zeta**j for j in range(1,harmonic_modes+1)],-1)
            derivative=torch.stack([j*zeta**(j-1)/a[:,None,2] for j in range(1,harmonic_modes+1)],-1)
            cart_value=torch.cat((power.real,power.imag),-1)
            cart_grad=torch.stack((torch.cat((derivative.real,derivative.imag),-1),
                torch.cat((-derivative.imag,derivative.real),-1)),-1)
            hh=torch.where(central[...,None],cart_value,hh)
            hg=torch.where(central[...,None,None],cart_grad,hg)
        maskgrad=torch.stack((dm if axis==0 else dm*0,dm if axis==1 else dm*0),-1)
        grad=torch.cat((grad,mask[...,None,None]*hg+hh[...,None]*maskgrad[...,None,:]),-2)
        local=torch.cat((local,mask[...,None]*hh),-1)
    return torch.cat((global_value,local),-1),torch.cat((global_grad,grad),-2)


def scaled_solve(K,rhs,tolerance=1e-11):
    """Symmetric diagonal scaling and explicit spectral cutoff, float64."""
    K=torch.as_tensor(K,dtype=torch.float64); rhs=torch.as_tensor(rhs,dtype=torch.float64)
    scale=K.diag().clamp_min(1e-30).sqrt(); S=K/scale[:,None]/scale[None,:]
    vals,V=torch.linalg.eigh((S+S.T)/2); keep=vals>tolerance*vals[-1]
    if not keep.any() or vals[0]<-1e-8*vals[-1]: raise ValueError('Invalid energy matrix')
    c=(V[:,keep]@((V[:,keep].T@(rhs/scale))/vals[keep]))/scale
    residual=(K@c-rhs).norm()/max(rhs.norm().item(),1.)
    return c.numpy(),dict(retained_rank=int(keep.sum()),dimension=len(rhs),stationarity=residual.item(),
        scaled_condition=float(vals[-1]/vals[keep][0]),spectral_tolerance=tolerance,
        energy_change=float(.5*c@(K@c)-rhs@c))


class AnalyticPrior:
    """No-neural-network control: T=1-x and u=0 before the Ritz solve."""
    def __init__(self,a): self.a=a; self.convention='paper2d'
    def all(self,xy,phase=None):
        x=xy[...,0]; zero=x*0
        return torch.stack((1-x,zero+1,zero,zero,zero,zero,zero,zero),-1)


class RitzPredictor:
    def __init__(self,prior,config):
        self.prior=prior; self.a=prior.a.double(); self.convention='paper2d'; self.config=config
        if len(self.a)!=1: raise ValueError('Online Ritz solve accepts one material/geometry input at a time')
        if self.a.device.type!='cpu': raise ValueError('Reference Ritz implementation uses CPU float64')
        self.cT=self.cu=None; self.diagnostics={}
        self.alphaT=self.alphaU=1.

    def basis(self,xy,axis,phase=None):
        return trial_basis(self.a,xy,axis,self.config['global_modes'],self.config['angular_modes'],phase,
                           self.config.get('global_family','cosine'),self.config.get('harmonic_modes',0))

    def base(self,xy,phase=None):
        def fn(x): return self.prior.all(x.to(self.prior.a.dtype),phase)
        v,gx,gy=mx.value_jac(fn,xy)
        return v.double(),torch.stack((gx.double(),gy.double()),-1)

    def fit(self):
        start=time.perf_counter(); xy,w=quadrature(self.a[0].numpy(),self.config['n_angle'],self.config['n_radial'])
        w=torch.from_numpy(w); p=torch.from_numpy(xy)[None]
        values=[]; grads=[]
        with torch.no_grad():
            for chunk in p.split(1024,dim=1):
                v,g=self.base(chunk); values.append(v); grads.append(g)
            Y=torch.cat(values,1)[0]; G=torch.cat(grads,1)[0]
            phi,grad=self.basis(p,0); phi,grad=phi[0],grad[0]
            psi,gu=self.basis(p,1); psi,gu=psi[0],gu[0]
        inside=torch.linalg.vector_norm(p[0]-self.a[0,:2],dim=-1)<self.a[0,2]
        k=torch.where(inside,self.a[0,3],1.); E=torch.where(inside,self.a[0,4],1.)
        gx,gy=grad.unbind(-1); ux,uy=gu.unbind(-1)
        tx,ty=gx,gy
        if self.config.get('calibrate_neural',False):
            tx=torch.cat((gx,(G[:,0,0]+1)[:,None]),1); ty=torch.cat((gy,G[:,0,1,None]),1)
        K=tx.T@((w*k)[:,None]*tx)+ty.T@((w*k)[:,None]*ty)
        rhs=-(tx.T@(w*k*G[:,0,0])+ty.T@(w*k*G[:,0,1]))
        ct,dt=scaled_solve(K,rhs,self.config.get('spectral_tolerance',1e-11))
        if self.config.get('calibrate_neural',False): self.alphaT=1+ct[-1]; ct=ct[:-1]
        self.cT=torch.from_numpy(ct)
        lift=1-p[0,:,0]; T=lift+self.alphaT*(Y[:,0]-lift)+phi@self.cT
        zero=torch.zeros_like(gx)
        ex=torch.cat((gx,zero),1); ey=torch.cat((zero,uy),1); ga=torch.cat((gy,ux),1)
        if self.config.get('calibrate_neural',False):
            ex=torch.cat((ex,G[:,3,0,None]),1); ey=torch.cat((ey,G[:,4,1,None]),1)
            ga=torch.cat((ga,(G[:,3,1]+G[:,4,0])[:,None]),1)
        lam,mu=mx.lame(E); beta=mx.thermal_modulus(E); M=lam+2*mu
        K=ex.T@((w*M)[:,None]*ex)+ey.T@((w*M)[:,None]*ey)+ga.T@((w*mu)[:,None]*ga)
        coupling=ex.T@((w*lam)[:,None]*ey); K=K+coupling+coupling.T
        ex0,ey0=G[:,3,0],G[:,4,1]; ga0=G[:,3,1]+G[:,4,0]
        sx=M*ex0+lam*ey0-beta*T; sy=lam*ex0+M*ey0-beta*T; ss=mu*ga0
        rhs=-(ex.T@(w*sx)+ey.T@(w*sy)+ga.T@(w*ss))
        cu,du=scaled_solve(K,rhs,self.config.get('spectral_tolerance',1e-11))
        if self.config.get('calibrate_neural',False): self.alphaU=1+cu[-1]; cu=cu[:-1]
        self.cu=torch.from_numpy(cu)
        self.diagnostics=dict(thermal=dt,mech=du,quadrature_points=len(w),quadrature_area=w.sum().item(),
            setup_seconds=time.perf_counter()-start,extra_training_steps=0,
            neural_temperature_amplitude=float(self.alphaT),neural_displacement_amplitude=float(self.alphaU))
        return self

    def all(self,xy,phase=None):
        if self.cT is None: raise RuntimeError('Call fit before evaluation')
        xy=xy.double(); Y,G=self.base(xy,phase); phi,g=self.basis(xy,0,phase); psi,h=self.basis(xy,1,phase)
        n=len(self.cT); cx,cy=self.cu[:n],self.cu[n:]
        lift=1-xy[...,0]; T=lift+self.alphaT*(Y[...,0]-lift)+phi@self.cT
        u=self.alphaU*Y[...,3]+phi@cx; v=self.alphaU*Y[...,4]+psi@cy
        liftgrad=torch.stack((-torch.ones_like(lift),torch.zeros_like(lift)),-1)
        dT=liftgrad+self.alphaT*(G[...,0,:]-liftgrad)+torch.einsum('bnrd,r->bnd',g,self.cT)
        du=self.alphaU*G[...,3,:]+torch.einsum('bnrd,r->bnd',g,cx)
        dv=self.alphaU*G[...,4,:]+torch.einsum('bnrd,r->bnd',h,cy)
        material=mx.geom(self.a,xy,phase); k,E=material['k'],material['E']; lam,mu=mx.lame(E)
        th=mx.thermal_modulus(E)*T; q=-k[...,None]*dT
        sx=(lam+2*mu)*du[...,0]+lam*dv[...,1]-th
        sy=lam*du[...,0]+(lam+2*mu)*dv[...,1]-th
        ss=mu*(du[...,1]+dv[...,0])
        return torch.stack((T,q[...,0],q[...,1],u,v,sx,sy,ss),-1)

    def thermal(self,xy,phase=None): return self.all(xy,phase)[...,:3]
    def mech(self,xy,phase=None): return self.all(xy,phase)[...,3:]
    def thermal_residual(self,xy): return mx.thermal_system(self.thermal,None,self.a,xy)[0].unflatten(1,(-1,3))
    def mech_residual(self,xy):
        with torch.no_grad(): T=self.thermal(xy)[...,0]
        return mx.mech_system(self.mech,None,self.a,xy,T)[0].unflatten(1,(-1,5))
