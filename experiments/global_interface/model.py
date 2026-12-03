"""High-base correction ablations; original R3 modules remain unchanged.

Every column satisfies homogeneous outer BCs and interface transmission laws.
Global columns are smooth; local columns may have tangential flux/stress jumps.
"""
import math
import sys
from pathlib import Path
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
import mixed_thermoelastic_pino as mx

VARIANTS=('high_local','global_local','conditioned')


class CorrectionBasis(nn.Module):
    def __init__(self,kind,variant,local_rank=4,global_rank=4,width=32):
        super().__init__()
        if kind not in ('thermal','mech') or variant not in VARIANTS:
            raise ValueError((kind,variant))
        self.kind,self.variant,self.level=kind,variant,0
        self.local_rank=local_rank
        self.global_rank=0 if variant=='high_local' else global_rank
        self.rank=self.local_rank+self.global_rank
        self.channels=3 if kind=='thermal' else 5
        self.conditioned=variant=='conditioned'
        ncond=5 if self.conditioned else 0
        self.trace=mx.TraceMLP(2+ncond,(4 if kind=='thermal' else 6)*local_rank,width)
        self.interior=mx.TraceMLP(3+ncond,2*self.channels*local_rank,width)
        self.global_net=mx.TraceMLP(2+ncond,self.channels*self.global_rank,width) if self.global_rank else None

    def features(self,a,x):
        if not self.conditioned: return x
        c=torch.stack(((a[:,0]-.5)/.17,(a[:,1]-.5)/.17,(a[:,2]-.15)/.05,
                       2*a[:,3].log()/math.log(10)-1,2*a[:,4].log()/math.log(10)-1),-1)
        return torch.cat((x,c[:,None].expand(-1,x.shape[1],-1)),-1)

    def forward(self,a,xy,phase=None):
        g=mx.geom(a,xy,phase); n,t=g['n'],g['t']; z=g['z'][...,None]; ell=g['ell'][...,None]
        r=self.local_rank
        h=mx._side(self.interior(self.features(a,torch.cat((n,z),-1))).unflatten(-1,(r,self.channels,2)),g['inside'])
        if self.kind=='thermal':
            tr=self.trace(self.features(a,n)).unflatten(-1,(r,4))
            T=ell*(tr[...,0]+z*h[...,0]); qn=tr[...,1]+z*h[...,1]
            qt=torch.where(g['inside'][...,None],tr[...,2],tr[...,3])+z*h[...,2]
            q=qn[...,None]*n[...,None,:]+qt[...,None]*t[...,None,:]
            local=torch.cat((T[...,None],q),-1)
        else:
            tr=self.trace(self.features(a,n)).unflatten(-1,(r,6))
            un=ell*(tr[...,0]+z*h[...,0]); ut=ell*(tr[...,1]+z*h[...,1])
            snn=tr[...,2]+z*h[...,2]; snt=tr[...,3]+z*h[...,3]
            stt=torch.where(g['inside'][...,None],tr[...,4],tr[...,5])+z*h[...,4]
            u=un[...,None]*n[...,None,:]+ut[...,None]*t[...,None,:]
            local=torch.cat((u,mx._stress_xy(snn,snt,stt,n[...,None,:])),-1)
        local=g['w'][...,None,None]*local
        if self.global_net is None: return local
        # Multipliers impose homogeneous BCs but do not localize support.
        x,y=xy.unbind(-1); bx=4*x*(1-x); by=4*y*(1-y)
        one=torch.ones_like(x)
        mask=torch.stack((bx,one,by) if self.kind=='thermal' else (bx,by,one,one,bx*by),-1)
        glob=self.global_net(self.features(a,2*xy-1)).unflatten(-1,(self.global_rank,self.channels))
        return torch.cat((local,glob*mask[...,None,:]),-2)

    def trace_T(self,a,xy):
        return self(a,mx.geom(a,xy)['foot'],'outside')[...,0]
