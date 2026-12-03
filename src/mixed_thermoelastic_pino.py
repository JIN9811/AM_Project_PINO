"""Mixed thermoelastic learned-basis PINO (roadmap R3; scalar prototype is kept untouched).

Extends interface_basis_pino.py (imported, not modified) to the mixed first-order form
    thermal   : y_T = [T, qx, qy]                div q = 0,      q + k grad T = 0
    mechanical: y_M = [ux, uy, sxx, syy, sxy]    div sigma = 0,  sigma - C:(eps(u) - alpha (T-Tref) I) = 0
on [0,1]^2 with one circular inclusion, one-way coupling (T drives the mechanics).
Channel order everywhere: ORDER = (T, qx, qy, ux, uy, sxx, syy, sxy).

Nondimensionalisation: x/L, T in [0,1] (left 1, right 0), k/k_m, E/E_m, q/(k_m dT/L),
u/(alpha dT L), sigma/(E_m alpha dT); hence alpha=1, Tref=0, k_m=E_m=1. nu=0.3 in both phases.
Input a = [cx, cy, R, k_i/k_m, E_i/E_m].

Thermal stress convention (flag `convention`):
  'paper2d': sigma = C_planestrain (eps - alpha T I_2D)   -> beta = 2(lam+mu) alpha   (Harandi et al., Eq. 2-5)
  '3d'     : physical plane strain, eps_zz = 0            -> beta = (3 lam+2 mu) alpha
The two differ only by the factor (1+nu) in beta, i.e. by a rescaling of alpha when nu is uniform.

Boundary conditions (hard in every model): T=1/0 and ux=0 on x=0/1; qy=0 and uy=0 on y=0/1;
zero tangential traction sxy=0 on all four edges.
No FEM data are used for training. This file contains no reference solver.
"""
import argparse
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import interface_basis_pino as core

NU = 0.3
TH = ('T', 'qx', 'qy')
ME = ('ux', 'uy', 'sxx', 'syy', 'sxy')
ORDER = TH + ME
SQ2 = math.sqrt(2.)


# ----------------------------------------------------------------------------- materials
def lame(E, nu=NU):
    return E*nu/((1+nu)*(1-2*nu)), E/(2*(1+nu))


def thermal_modulus(E, convention='paper2d', alpha=1., nu=NU):
    lam, mu = lame(E, nu)
    if convention == 'paper2d': return 2*(lam+mu)*alpha
    if convention == '3d': return (3*lam+2*mu)*alpha
    raise ValueError(convention)


def geom(a, xy, phase=None):
    """core.geometry plus tangent t=(-ny,nx) and the local Young modulus."""
    d, z, w, n, k, foot, ell, inside = core.geometry(a, xy, phase)
    t = torch.stack((-n[..., 1], n[..., 0]), -1)
    E = torch.where(inside, a[:, None, 4], 1.) if a.shape[1] > 4 else torch.ones_like(k)
    return dict(d=d, z=z, w=w, n=n, t=t, k=k, E=E, foot=foot, ell=ell, inside=inside, R=a[:, None, 2])


def sample_cases(n, device, contrast=(1., 10.), generator=None):
    """[cx,cy,R,k ratio] from the scalar sampler (identical random stream), then E ratio log-uniform."""
    a4 = core.sample_cases(n, device, contrast, generator)
    u = torch.rand(n, device=device, generator=generator)
    rE = torch.exp(math.log(contrast[0])+(math.log(contrast[1])-math.log(contrast[0]))*u)
    return torch.cat((a4, rE[:, None]), -1)


# ----------------------------------------------------------------------------- base operator
class MixedPINO(nn.Module):
    """FNO encoder -> per-channel cosine coefficients [B,C,K,K] (decoder is analytic, see *_base)."""
    def __init__(self, kind='thermal', grid=32, modes=6, width=24, layers=3):
        super().__init__()
        assert kind in ('thermal', 'mech') and 1 <= modes < grid//2
        self.kind, self.modes = kind, modes
        self.channels = 3 if kind == 'thermal' else 5
        self.lift = nn.Conv2d(4 if kind == 'thermal' else 5, width, 1)
        self.spectral = nn.ModuleList([core.SpectralConv(width, modes) for _ in range(layers)])
        self.local = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(layers)])
        self.out = nn.Conv2d(width, self.channels, 1)
        t = (torch.arange(grid, dtype=torch.float32)+0.5)/grid
        xx, yy = torch.meshgrid(t, t, indexing='ij')
        self.register_buffer('gridxy', torch.stack((xx, yy), -1))
        phi = torch.cos(math.pi*t[:, None]*torch.arange(modes)[None, :]); phi[:, 1:] *= SQ2
        self.register_buffer('phi', phi)

    def forward(self, a):
        xy = self.gridxy[None].expand(len(a), -1, -1, -1)
        d = torch.linalg.vector_norm(xy-a[:, None, None, :2], dim=-1)-a[:, None, None, 2]
        feats = [xy, d[..., None], torch.where(d < 0, a[:, None, None, 3], 1.).log()[..., None]]
        if self.kind == 'mech': feats.append(torch.where(d < 0, a[:, None, None, 4], 1.).log()[..., None])
        v = self.lift(torch.cat(feats, -1).permute(0, 3, 1, 2))
        for spec, local in zip(self.spectral, self.local):
            v = F.gelu(spec(v)+local(v))
        v = self.out(v)
        return torch.einsum('im,bcij,jn->bcmn', self.phi, v, self.phi)/v.shape[-1]**2


def cosine_series(coeff, xy):
    """S[B,N,C] and analytic gradient [B,N,C,2] of the continuous cosine expansion."""
    m = coeff.shape[-1]
    freq = math.pi*torch.arange(m, device=xy.device, dtype=xy.dtype)
    scale = torch.ones_like(freq); scale[1:] = SQ2
    x, y = xy.unbind(-1)
    px, py = x[..., None]*freq, y[..., None]*freq
    cx, cy = px.cos()*scale, py.cos()*scale
    dx, dy = -px.sin()*freq*scale, -py.sin()*freq*scale
    ev = lambda u, v: torch.einsum('bpm,bcmn,bpn->bpc', u, coeff, v)
    return ev(cx, cy), torch.stack((ev(dx, cy), ev(cx, dy)), -1)


def _masked(S, G, c, m, mx, my, off=0., offx=0.):
    v = off+m*S[..., c]
    return v, torch.stack((offx+mx*S[..., c]+m*G[..., c, 0], my*S[..., c]+m*G[..., c, 1]), -1)


def thermal_base(coeff, xy):
    """[T,qx,qy] values [B,N,3] and gradients [B,N,3,2]; zero coefficients give T=1-x, q=(1,0)."""
    S, G = cosine_series(coeff, xy); x, y = xy.unbind(-1); o = torch.zeros_like(x)
    bx, bxx = 4*x*(1-x), 4*(1-2*x); by, byy = 4*y*(1-y), 4*(1-2*y)
    T = _masked(S, G, 0, bx, bxx, o, 1-x, -1.)
    qx = _masked(S, G, 1, 1+o, o, o, 1.)
    qy = _masked(S, G, 2, by, o, byy)
    return torch.stack((T[0], qx[0], qy[0]), -1), torch.stack((T[1], qx[1], qy[1]), -2)


def mech_base(coeff, xy):
    """[ux,uy,sxx,syy,sxy] values [B,N,5] and gradients [B,N,5,2]; roller BCs and sxy=0 on all edges."""
    S, G = cosine_series(coeff, xy); x, y = xy.unbind(-1); o = torch.zeros_like(x)
    bx, bxx = 4*x*(1-x), 4*(1-2*x); by, byy = 4*y*(1-y), 4*(1-2*y)
    out = [_masked(S, G, 0, bx, bxx, o), _masked(S, G, 1, by, o, byy), _masked(S, G, 2, 1+o, o, o),
           _masked(S, G, 3, 1+o, o, o), _masked(S, G, 4, bx*by, bxx*by, bx*byy)]
    return torch.stack([v for v, _ in out], -1), torch.stack([g for _, g in out], -2)


# ----------------------------------------------------------------------------- interface-consistent lifting
# Interface consistency level (one switch for lifting and basis template):
#   0  shared traces only (handoff 6.2): [T]=[q.n]=0, [u]=[sigma n]=0; no lifting, no tie between channels.
#   1  + constitutive law exact on both sides of the interface (Fourier / Hooke rows vanish at d=0).
#   2  + conservation exact on both sides (div q = 0, div sigma = 0 at d=0): every first-order residual row
#        vanishes on the interface from both phases, for any network weights and any coefficients.
#   3  constitutive law exact at d=0 as in level 1, and the lifting adds NO divergence anywhere: its flux part is
#        the curl of a stream function, q = (dPhi/dy, -dPhi/dx), and its stress part comes from an Airy function,
#        s = (Phi_yy, Phi_xx, -Phi_xy). The thermal basis is also built from a stream function (div-free);
#        the mechanical basis keeps the level-1 template (an Airy basis would need third derivatives).
def value_jac(fn, xy):
    """Forward-mode value and d/dx, d/dy of a pointwise field function (phasewise, never across the jump)."""
    ex = torch.zeros_like(xy); ex[..., 0] = 1; ey = torch.zeros_like(xy); ey[..., 1] = 1
    v, vx = torch.func.jvp(fn, (xy,), (ex,)); _, vy = torch.func.jvp(fn, (xy,), (ey,))
    return v, vx, vy


def dtheta(fn, a, xy):
    """(value, d/dtheta) of a pointwise function, theta = polar angle about the inclusion centre.
    Forward mode along the rotation field (-(y-cy), x-cx); may be nested inside value_jac."""
    rel = xy-a[:, None, :2]
    return torch.func.jvp(fn, (xy,), (torch.stack((-rel[..., 1], rel[..., 0]), -1),))


def thermal_admissible(coeff, a, xy, phase=None, source='flux', level=1):
    """Lift the smooth mixed base to interface consistency `level` (1 or 2).
    The smooth base already has [T]=0 and [q.n]=0, but k dT/dn and q.t cannot follow the jump of k.
    Common normal flux J: 'flux' -> the base's own q.n (primary mixed variable);
                          'gradient' -> -(harmonic mean k) dT0/dn (the scalar prototype's choice).
    At d=0 on each side after lifting: T=T0, q.n=J, k dT/dn=-J, q.t=-k dT0/dt (level>=1) and
    d(q.n)/dn = -J/R - (1/R) d(q.t)/dtheta (level 2, polar form of div q = 0). Outer BCs are kept (compact w).
    """
    def traces(x):
        gg = geom(a, x, phase); n, t = gg['n'], gg['t']
        Yf, Gf = thermal_base(coeff, gg['foot'])
        g0 = (Gf[..., 0, :]*n).sum(-1); tau0 = (Gf[..., 0, :]*t).sum(-1)
        qn0 = (Yf[..., 1:3]*n).sum(-1); qt0 = (Yf[..., 1:3]*t).sum(-1)
        ki = a[:, None, 3]
        J = qn0 if source == 'flux' else -2*ki/(1+ki)*g0
        dqn0 = ((Gf[..., 1:3, :]*n[..., None, :]).sum(-1)*n).sum(-1)
        return torch.stack((g0, tau0, qn0, qt0, J, dqn0), -1)
    g = geom(a, xy, phase); n, t, w, k, d = g['n'], g['t'], g['w'], g['k'], g['d']
    Y, _ = thermal_base(coeff, xy)
    if level == 3:
        assert source == 'flux', 'level 3 keeps the base normal flux'
        def stream(x):                                   # Phi = w d (k dT0/dt + q0.t): q.t jump with zero divergence
            gg = geom(a, x, phase); tr = traces(x)
            return gg['w']*gg['d']*(gg['k']*tr[..., 1]+tr[..., 3])
        _, px, py = value_jac(stream, xy); tr = traces(xy)
        T = Y[..., 0]+w*d*(-tr[..., 4]/k-tr[..., 0])
        return torch.cat((T[..., None], Y[..., 1:3]+torch.stack((py, -px), -1)), -1)
    tr, dtr = dtheta(traces, a, xy) if level == 2 else (traces(xy), None)
    g0, tau0, qn0, qt0, J, dqn0 = tr.unbind(-1)
    T = Y[..., 0]+w*d*(-J/k-g0)
    qn = w*(J-qn0); qt = w*(-k*tau0-qt0)
    if level == 2: qn = qn+w*d*((-J+k*dtr[..., 1])/g['R']-dqn0)
    return torch.cat((T[..., None], Y[..., 1:3]+qn[..., None]*n+qt[..., None]*t), -1)


def _stress_nt(s, n):
    nx, ny = n.unbind(-1); sxx, syy, sxy = s.unbind(-1)
    return (sxx*nx*nx+2*sxy*nx*ny+syy*ny*ny, (syy-sxx)*nx*ny+sxy*(nx*nx-ny*ny), sxx*ny*ny-2*sxy*nx*ny+syy*nx*nx)


def _stress_xy(snn, snt, stt, n):
    nx, ny = n.unbind(-1)
    return torch.stack((snn*nx*nx-2*snt*nx*ny+stt*ny*ny, snn*ny*ny+2*snt*nx*ny+stt*nx*nx,
                        (snn-stt)*nx*ny+snt*(nx*nx-ny*ny)), -1)


def mech_admissible(coeff, a, xy, T_fn, phase=None, convention='paper2d', level=1):
    """Lift the smooth mixed base to interface consistency `level` (1 or 2).
    Shared traces kept from the base: u, (grad u) t, s_nn, s_nt, and the interface temperature T_fn(x).
    Level>=1, phase-specific quantities from Hooke's law with thermal strain:
        eps_nn = (s_nn + beta T - lam eps_tt)/(lam+2mu),  t.(grad u)n = s_nt/mu - n.(grad u)t,
        s_tt   = (lam+2mu) eps_tt + lam eps_nn - beta T.
    Level 2, polar equilibrium at d=0:
        d s_nn/dn = -(1/R) d s_nt/dtheta - (s_nn - s_tt)/R,   d s_nt/dn = -(1/R) d s_tt/dtheta - 2 s_nt/R.
    """
    def traces(x):
        gg = geom(a, x, phase); n, t = gg['n'], gg['t']
        lam, mu = lame(gg['E']); beta = thermal_modulus(gg['E'], convention)
        Yf, Gf = mech_base(coeff, gg['foot']); Tf = T_fn(x)
        un = (Gf[..., 0:2, :]*n[..., None, :]).sum(-1); ut = (Gf[..., 0:2, :]*t[..., None, :]).sum(-1)
        enn0 = (un*n).sum(-1); gam0 = (un*t).sum(-1); ett = (ut*t).sum(-1); ant = (ut*n).sum(-1)
        snn, snt, stt0 = _stress_nt(Yf[..., 2:5], n)
        dsnn0, dsnt0, _ = _stress_nt((Gf[..., 2:5, :]*n[..., None, :]).sum(-1), n)
        enn = (snn+beta*Tf-lam*ett)/(lam+2*mu); gam = snt/mu-ant
        stt = (lam+2*mu)*ett+lam*enn-beta*Tf
        return torch.stack((enn-enn0, gam-gam0, stt-stt0, snn, snt, stt, dsnn0, dsnt0), -1)
    g = geom(a, xy, phase); n, t, w, d, R = g['n'], g['t'], g['w'], g['d'], g['R']
    Y, _ = mech_base(coeff, xy)
    tr, dtr = dtheta(traces, a, xy) if level == 2 else (traces(xy), None)
    u = Y[..., 0:2]+(w*d)[..., None]*(tr[..., 0:1]*n+tr[..., 1:2]*t)
    if level == 3:
        def airy_grad(x):                                # Phi = w d^2/2 [s_tt jump]: C^1 across the interface
            def airy(p):
                gg = geom(a, p, phase); return gg['w']*.5*gg['d']**2*traces(p)[..., 2]
            _, px, py = value_jac(airy, x); return torch.stack((px, py), -1)
        _, hx, hy = value_jac(airy_grad, xy)
        return torch.cat((u, Y[..., 2:5]+torch.stack((hy[..., 1], hx[..., 0], -hx[..., 1]), -1)), -1)
    lnn = lnt = torch.zeros_like(w)
    if level == 2:
        lnn = w*d*(-(dtr[..., 4]+tr[..., 3]-tr[..., 5])/R-tr[..., 6])
        lnt = w*d*(-(dtr[..., 5]+2*tr[..., 4])/R-tr[..., 7])
    return torch.cat((u, Y[..., 2:5]+_stress_xy(lnn, lnt, w*tr[..., 2], n)), -1)


# ----------------------------------------------------------------------------- learned bases
class TraceMLP(nn.Module):
    """tanh MLP that can also return its directional derivative (manual JVP, differentiable)."""
    def __init__(self, inp, out, width):
        super().__init__()
        self.l1, self.l2, self.l3 = nn.Linear(inp, width), nn.Linear(width, width), nn.Linear(width, out)

    def forward(self, x, v=None):
        h1 = torch.tanh(self.l1(x)); h2 = torch.tanh(self.l2(h1)); y = self.l3(h2)
        if v is None: return y
        d1 = F.linear(v, self.l1.weight)*(1-h1*h1); d2 = F.linear(d1, self.l2.weight)*(1-h2*h2)
        return y, F.linear(d2, self.l3.weight)


def _side(h, inside):
    """h [...,r,m,2] -> phase-selected [...,r,m]."""
    return torch.where(inside[..., None, None], h[..., 0], h[..., 1])


class ThermalBasis(nn.Module):
    """Geometry-aligned mixed thermal basis psi_j=[T,qx,qy]; network inputs are (n, z) only (Option B),
    material dependence is analytic. For any weights [T]=0 and [q.n]=0; q.t may jump.
    level 0: T = w ell[F + z h],  q.n = w[F + z h],  q.t = w[F^(+/-) + z h]              (no tie)
    level 1: shared traces f (T) and g (q.n);  T = w[ell f - (d/k) g + ell z^2 h],
             q.t = w[-k ell f'(theta)/R + z h],  q.n = w[g + z h]                        (Fourier exact at d=0)
    level 2: as level 1 with q.n = w[g + d(-g + k ell f''/R)/R + z^2 h]                  (+ div q = 0 at d=0)
    level 3: shared traces f (T) and a (stream function); q = curl Phi is divergence-free everywhere:
             Phi = w[ell a + d k ell f'/R + ell z^2 h],  T = w[ell f - d ell a'/(k R) + ell z^2 h]
             (q.n = ell a'/R and q.t = -k ell f'/R at d=0, so Fourier's law is exact there on both sides)
    """
    def __init__(self, rank=4, width=32, level=0):
        super().__init__()
        assert level in (0, 1, 2, 3)
        self.rank, self.level = rank, level
        self.trace = TraceMLP(2, (2 if level else 4)*rank, width)
        self.interior = TraceMLP(3, (4 if level == 3 else 6)*rank, width)

    def _level3(self, a, xy, phase):
        r = self.rank

        def parts(x):
            g = geom(a, x, phase); z = g['z'][..., None]; ell = g['ell'][..., None]; k = g['k'][..., None]; dd = g['d'][..., None]
            out, dout = self.trace(g['n'], g['t']); f, s_ = out.chunk(2, -1); fp, sp = dout.chunk(2, -1)
            h = _side(self.interior(torch.cat((g['n'], z), -1)).unflatten(-1, (r, 2, 2)), g['inside'])
            w = g['w'][..., None]; R = g['R'][..., None]
            return w*(ell*(f+z*z*h[..., 0])-dd*ell*sp/(k*R)), w*(ell*(s_+z*z*h[..., 1])+dd*k*ell*fp/R)
        _, px, py = value_jac(lambda x: parts(x)[1], xy)
        return torch.stack((parts(xy)[0], py, -px), -1)

    def trace_T(self, a, xy):
        """Interface temperature trace of each basis function at the foot of xy: [B,N,r]."""
        g = geom(a, xy); out = self.trace(g['n'])
        return g['ell'][..., None]*(out[..., :self.rank] if self.level else out.unflatten(-1, (self.rank, 4))[..., 0])

    def forward(self, a, xy, phase=None):
        if self.level == 3: return self._level3(a, xy, phase)
        g = geom(a, xy, phase); n, t, z, k = g['n'], g['t'], g['z'][..., None], g['k'][..., None]
        ell = g['ell'][..., None]; ins = g['inside']; r = self.rank; R = g['R'][..., None]; dd = g['d'][..., None]
        h = _side(self.interior(torch.cat((n, g['z'][..., None]), -1)).unflatten(-1, (r, 3, 2)), ins)
        if self.level == 0:
            tr = self.trace(n).unflatten(-1, (r, 4))
            T = ell*(tr[..., 0]+z*h[..., 0]); qn = tr[..., 1]+z*h[..., 1]
            qt = torch.where(ins[..., None], tr[..., 2], tr[..., 3])+z*h[..., 2]
        else:
            def traces(x):
                gg = geom(a, x, phase); out, dout = self.trace(gg['n'], gg['t'])
                return torch.cat((out, dout[..., :r]), -1)                      # f, g, f'
            tr, dtr = dtheta(traces, a, xy) if self.level >= 2 else (traces(xy), None)
            f, gq, fp = tr.split(r, -1)
            T = ell*(f+z*z*h[..., 0])-dd*gq/k
            qt = -k*ell*fp/R+z*h[..., 2]
            qn = gq+z*h[..., 1] if self.level == 1 else gq+dd*(-gq+k*ell*dtr[..., 2*r:]/R)/R+z*z*h[..., 1]
        q = qn[..., None]*n[..., None, :]+qt[..., None]*t[..., None, :]
        return g['w'][..., None, None]*torch.cat((T[..., None], q), -1)      # [B,N,r,3]


class MechBasis(nn.Module):
    """Geometry-aligned mixed mechanical basis psi_j=[ux,uy,sxx,syy,sxy] (homogeneous part, no T).
    For any weights [u]=0 and [sigma n]=0; s_tt may jump.
    level 0: shared traces for u, s_nn, s_nt; phase-specific trace for s_tt; no tie.
    level 1: shared traces f_n,f_t (displacement) and g_nn,g_nt (traction), Hooke exact at d=0:
               u = w[ell(f_n n+f_t t) + d(A n + B t) + ell z^2 (h n + h t)],
               eps_tt=ell(f_n+f_t')/R, a_nt=ell(f_n'-f_t)/R, A=(g_nn-lam eps_tt)/(lam+2mu), B=g_nt/mu-a_nt,
               s_tt=w[S + z h], S=(lam+2mu) eps_tt+lam A;  s_nn=w[g_nn+z h], s_nt=w[g_nt+z h].
    level 2: s_nn=w[g_nn - d(g_nt' + g_nn - S)/R + z^2 h], s_nt=w[g_nt - d(S' + 2 g_nt)/R + z^2 h]  (+ div sigma=0 at d=0)
    """
    def __init__(self, rank=4, width=32, level=0):
        super().__init__()
        assert level in (0, 1, 2, 3)
        self.rank, self.level = rank, min(level, 2) if level != 3 else 1      # level 3 uses the level-1 template
        self.trace = TraceMLP(2, (4 if level else 6)*rank, width)
        self.interior = TraceMLP(3, 10*rank, width)

    def forward(self, a, xy, phase=None):
        g = geom(a, xy, phase); n, t, z = g['n'], g['t'], g['z'][..., None]
        ell = g['ell'][..., None]; ins = g['inside']; r = self.rank; R = g['R'][..., None]; dd = g['d'][..., None]
        h = _side(self.interior(torch.cat((n, g['z'][..., None]), -1)).unflatten(-1, (r, 5, 2)), ins)
        if self.level == 0:
            tr = self.trace(n).unflatten(-1, (r, 6))
            un = ell*(tr[..., 0]+z*h[..., 0]); ut = ell*(tr[..., 1]+z*h[..., 1])
            snn = tr[..., 2]+z*h[..., 2]; snt = tr[..., 3]+z*h[..., 3]
            stt = torch.where(ins[..., None], tr[..., 4], tr[..., 5])+z*h[..., 4]
        else:
            def traces(x):
                gg = geom(a, x, phase); lam, mu = lame(gg['E'][..., None]); el = gg['ell'][..., None]
                out, dout = self.trace(gg['n'], gg['t'])
                fn_, ft_, gnn, gnt = out.unflatten(-1, (r, 4)).unbind(-1); dfn, dft, _, _ = dout.unflatten(-1, (r, 4)).unbind(-1)
                ett = el*(fn_+dft)/gg['R'][..., None]; ant = el*(dfn-ft_)/gg['R'][..., None]
                A = (gnn-lam*ett)/(lam+2*mu); B = gnt/mu-ant
                return torch.stack((fn_, ft_, gnn, gnt, A, B, (lam+2*mu)*ett+lam*A), -1)
            tr, dtr = dtheta(traces, a, xy) if self.level >= 2 else (traces(xy), None)
            fn_, ft_, gnn, gnt, A, B, S = tr.unbind(-1)
            un = ell*(fn_+z*z*h[..., 0])+dd*A; ut = ell*(ft_+z*z*h[..., 1])+dd*B
            stt = S+z*h[..., 4]
            if self.level == 1: snn = gnn+z*h[..., 2]; snt = gnt+z*h[..., 3]
            else:
                snn = gnn-dd*(dtr[..., 3]+gnn-S)/R+z*z*h[..., 2]
                snt = gnt-dd*(dtr[..., 6]+2*gnt)/R+z*z*h[..., 3]
        u = un[..., None]*n[..., None, :]+ut[..., None]*t[..., None, :]
        s = _stress_xy(snn, snt, stt, n[..., None, :])
        return g['w'][..., None, None]*torch.cat((u, s), -1)                 # [B,N,r,5]


# ----------------------------------------------------------------------------- first-order residuals
def thermal_rows(Y, Yx, Yy, k, forcing=True):
    """Rows [div q, (q+k grad T)/sqrt(k)] (energy-weighted first-order least squares). [...,3 channels]->[...,3 rows]."""
    s = k.sqrt()
    return torch.stack((Yx[..., 1]+Yy[..., 2], (Y[..., 1]+k*Yx[..., 0])/s, (Y[..., 2]+k*Yy[..., 0])/s), -1)


def mech_rows(Y, Yx, Yy, E, T=None, convention='paper2d'):
    """Rows [div sigma (2), (sigma - C:(eps - T I))/sqrt(E) (xx, yy, sqrt2*xy)]. T=None gives the linear part."""
    lam, mu = lame(E); s = E.sqrt()
    exx, eyy, gxy = Yx[..., 0], Yy[..., 1], Yy[..., 0]+Yx[..., 1]
    th = 0. if T is None else thermal_modulus(E, convention)*T
    return torch.stack((Yx[..., 2]+Yy[..., 4], Yx[..., 4]+Yy[..., 3],
                        (Y[..., 2]-(lam+2*mu)*exx-lam*eyy+th)/s, (Y[..., 3]-(lam+2*mu)*eyy-lam*exx+th)/s,
                        SQ2*(Y[..., 4]-mu*gxy)/s), -1)


def _flat(R):      # [B,N,rows] -> [B,N*rows]
    return R.flatten(1)


def _flatD(R):     # [B,N,r,rows] -> [B,N*rows,r]
    return R.permute(0, 1, 3, 2).flatten(1, 2)


def thermal_system(field_fn, basis, a, xy, train=False):
    """r0 [B,3N] of the given thermal field and D [B,3N,r] of the basis (None if basis is None)."""
    k = geom(a, xy)['k']
    with torch.no_grad(): r0 = _flat(thermal_rows(*value_jac(field_fn, xy), k))
    if basis is None: return r0, None
    with torch.set_grad_enabled(train):
        D = _flatD(thermal_rows(*value_jac(lambda x: basis(a, x), xy), k[..., None]))
    return r0, D


def mech_system(field_fn, basis, a, xy, T, train=False, convention='paper2d'):
    """r0 [B,5N] (with thermal forcing T [B,N]) and D [B,5N,r] (linear part only)."""
    E = geom(a, xy)['E']
    with torch.no_grad(): r0 = _flat(mech_rows(*value_jac(field_fn, xy), E, T, convention))
    if basis is None: return r0, None
    with torch.set_grad_enabled(train):
        D = _flatD(mech_rows(*value_jac(lambda x: basis(a, x), xy), E[..., None]))
    return r0, D


solve_coeff = core.solve_coeff      # column-scaled ridge least squares, float64 augmented QR


# ----------------------------------------------------------------------------- assembled models
class Predictor:
    """Frozen 8-output predictor for one batch of inputs a.
    mode: 'base' (raw mixed operator), 'lift' (interface-consistent lifting, level>=1), 'proposed' (basis c*,
    on the raw base for level 0 and on the lifted base for level>=1).
    level: interface consistency of lifting/basis (0 = no lifting; default, see README). Thermal coefficients are solved first;
    the mechanics then uses that temperature (one-way coupling, sequential fixed-rank solves).
    """
    def __init__(self, a, th_net, me_net=None, th_basis=None, me_basis=None, mode='base', level=0,
                 source='flux', convention='paper2d', ridge=1e-4):
        self.a, self.mode, self.source, self.convention, self.ridge = a, mode, source, convention, ridge
        self.level = level if mode != 'base' else 0
        self.th_basis, self.me_basis = th_basis, me_basis
        with torch.no_grad():
            self.cth = th_net(a); self.cme = me_net(a) if me_net is not None else None
        self.c_th = self.c_me = None; self.diag = {}

    # fields without correction
    def thermal0(self, xy, phase=None):
        if self.level: return thermal_admissible(self.cth, self.a, xy, phase, self.source, self.level)
        return thermal_base(self.cth, xy)[0]

    def thermal(self, xy, phase=None):
        y = self.thermal0(xy, phase)
        if self.c_th is not None:
            y = y+torch.einsum('bnrc,br->bnc', self.th_basis(self.a, xy, phase), self.c_th)
        return y

    def interface_temperature(self, xy):
        """Exact temperature at the interface foot of xy (lifting vanishes there, basis reduces to its trace)."""
        T = thermal_base(self.cth, geom(self.a, xy)['foot'])[0][..., 0]
        if self.c_th is not None: T = T+torch.einsum('bnr,br->bn', self.th_basis.trace_T(self.a, xy), self.c_th)
        return T

    def mech0(self, xy, phase=None):
        if self.level: return mech_admissible(self.cme, self.a, xy, self.interface_temperature, phase, self.convention, self.level)
        return mech_base(self.cme, xy)[0]

    def mech(self, xy, phase=None):
        y = self.mech0(xy, phase)
        if self.c_me is not None:
            y = y+torch.einsum('bnrc,br->bnc', self.me_basis(self.a, xy, phase), self.c_me)
        return y

    def all(self, xy, phase=None):
        return torch.cat((self.thermal(xy, phase), self.mech(xy, phase)), -1)

    # online coefficient solves
    def fit_thermal(self, xfit, train=False):
        r0, D = thermal_system(self.thermal0, self.th_basis, self.a, xfit, train)
        self.c_th = solve_coeff(r0, D, self.ridge)
        if not train: self.c_th = self.c_th.detach()
        self.diag['thermal'] = (r0, D)
        return self.c_th

    def fit_mech(self, xfit, train=False):
        with torch.no_grad(): T = self.thermal(xfit)[..., 0]
        r0, D = mech_system(self.mech0, self.me_basis, self.a, xfit, T, train, self.convention)
        self.c_me = solve_coeff(r0, D, self.ridge)
        if not train: self.c_me = self.c_me.detach()
        self.diag['mech'] = (r0, D)
        return self.c_me

    # residuals of the final fields at independent points
    def thermal_residual(self, xy):
        return thermal_system(self.thermal, None, self.a, xy)[0].unflatten(1, (-1, 3))

    def mech_residual(self, xy):
        with torch.no_grad(): T = self.thermal(xy)[..., 0]
        return mech_system(self.mech, None, self.a, xy, T, convention=self.convention)[0].unflatten(1, (-1, 5))


# ----------------------------------------------------------------------------- training
def _log(tag, it, steps, **kv):
    if it == 0 or (it+1) % max(1, steps//5) == 0:
        print(f'{tag} {it+1:5d}/{steps}: '+' '.join(f'{k}={v:.5g}' for k, v in kv.items()), flush=True)


def _sched(opt, steps):
    return torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=opt.param_groups[0]['lr']*0.05)


def fit_thermal_base(net, args, device, steps=None):
    """First-order least-squares (FOSLS) physics loss, uniform collocation, hard outer BCs, no FEM targets."""
    steps = steps or args.base_steps; opt = torch.optim.Adam(net.parameters(), lr=args.lr); sch = _sched(opt, steps)
    hist = []
    for it in range(steps):
        a = sample_cases(args.batch, device); xy = core.sample_points(a, args.points)
        Y, G = thermal_base(net(a), xy)
        R = thermal_rows(Y, G[..., 0], G[..., 1], geom(a, xy)['k'])
        loss = R.square().sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); hist.append(loss.item())
        _log(f'thermal base(K={net.modes})', it, steps, fosls=loss.item())
    return hist


def fit_mech_base(net, th_net, args, device, steps=None, convention='paper2d'):
    """Sequential training: the frozen thermal base supplies T (one-way coupling)."""
    steps = steps or args.base_steps; opt = torch.optim.Adam(net.parameters(), lr=args.lr); sch = _sched(opt, steps)
    hist = []
    for it in range(steps):
        a = sample_cases(args.batch, device); xy = core.sample_points(a, args.points)
        with torch.no_grad(): T = thermal_base(th_net(a), xy)[0][..., 0]
        Y, G = mech_base(net(a), xy)
        R = mech_rows(Y, G[..., 0], G[..., 1], geom(a, xy)['E'], T, convention)
        loss = R.square().sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); hist.append(loss.item())
        _log(f'mech base(K={net.modes})', it, steps, fosls=loss.item())
    return hist


def _bilevel_step(r0, D, rq, Dq, c, net, opt, args):
    res = rq+torch.einsum('bnr,br->bn', Dq, c)
    loss = res.square().mean()
    norm = F.normalize(D, dim=1, eps=1e-6); gram = norm.transpose(1, 2)@norm
    eye = torch.eye(net.rank, device=D.device)[None]
    diversity = ((gram-eye)*(1-eye)).square().mean()
    opt.zero_grad(); (loss+args.diversity*diversity).backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return loss.item(), diversity.item(), rq.square().mean().item()


def fit_thermal_basis(th_net, basis, args, device, source='flux'):
    """Bilevel: inner c* on fit points, outer residual on independent query points, backprop through QR."""
    opt = torch.optim.Adam(basis.parameters(), lr=args.lr); sch = _sched(opt, args.basis_steps); hist = []
    for it in range(args.basis_steps):
        a = sample_cases(args.batch, device)
        P = Predictor(a, th_net, th_basis=basis, mode='proposed', level=basis.level, source=source, ridge=args.ridge)
        xf = core.sample_points(a, args.points, ring=True); xq = core.sample_points(a, args.points, ring=True)
        c = P.fit_thermal(xf, train=True); r0, D = P.diag['thermal']
        rq, Dq = thermal_system(P.thermal0, basis, a, xq, train=True)
        loss, div, before = _bilevel_step(r0, D, rq, Dq, c, basis, opt, args); sch.step(); hist.append(loss)
        _log('thermal basis', it, args.basis_steps, query_ms=loss, uncorrected_ms=before, diversity=div)
    return hist


def fit_mech_basis(th_net, me_net, th_basis, basis, args, device, source='flux', convention='paper2d'):
    """Mechanical bilevel learning with the frozen corrected temperature T*."""
    opt = torch.optim.Adam(basis.parameters(), lr=args.lr); sch = _sched(opt, args.basis_steps); hist = []
    for it in range(args.basis_steps):
        a = sample_cases(args.batch, device)
        P = Predictor(a, th_net, me_net, th_basis, basis, 'proposed', th_basis.level, source, convention, args.ridge)
        xf = core.sample_points(a, args.points, ring=True); xq = core.sample_points(a, args.points, ring=True)
        if th_basis is not None: P.fit_thermal(xf)
        c = P.fit_mech(xf, train=True); r0, D = P.diag['mech']
        with torch.no_grad(): Tq = P.thermal(xq)[..., 0]
        rq, Dq = mech_system(P.mech0, basis, a, xq, Tq, train=True, convention=convention)
        loss, div, before = _bilevel_step(r0, D, rq, Dq, c, basis, opt, args); sch.step(); hist.append(loss)
        _log('mech basis', it, args.basis_steps, query_ms=loss, uncorrected_ms=before, diversity=div)
    return hist


def nparams(net):
    return sum(p.numel()*(2 if p.is_complex() else 1) for p in net.parameters())


def add_model_args(p):
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--threads', type=int, default=2)
    p.add_argument('--seed', type=int, default=7); p.add_argument('--grid', type=int, default=32)
    p.add_argument('--low-modes', type=int, default=6); p.add_argument('--high-modes', type=int, default=12)
    p.add_argument('--width', type=int, default=24); p.add_argument('--layers', type=int, default=3)
    p.add_argument('--rank', type=int, default=4, help='fixed rank per physics (thermal r, mechanical r)')
    p.add_argument('--basis-width', type=int, default=32)
    p.add_argument('--base-steps', type=int, default=500); p.add_argument('--basis-steps', type=int, default=500)
    p.add_argument('--batch', type=int, default=4); p.add_argument('--points', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3); p.add_argument('--ridge', type=float, default=1e-4)
    p.add_argument('--diversity', type=float, default=1e-3)
    p.add_argument('--level', type=int, choices=(0, 1, 2, 3), default=0,
                   help='interface consistency of lifting and basis: 0 shared traces only (no lifting), 1 + constitutive law at the interface, 2 + conservation at the interface, 3 constitutive at the interface + divergence-free lifting via stream/Airy functions')
    p.add_argument('--flux-source', choices=('flux', 'gradient'), default='flux')
    p.add_argument('--convention', choices=('paper2d', '3d'), default='paper2d')
    return p


def main():
    p = add_model_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument('--stage', choices=('thermal', 'full'), default='full'); p.add_argument('--output', default='runs/mixed')
    args = p.parse_args(); torch.set_num_threads(args.threads); device = torch.device(args.device)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); th = MixedPINO('thermal', args.grid, args.low_modes, args.width, args.layers).to(device)
    torch.manual_seed(args.seed+11); fit_thermal_base(th, args, device); th.eval().requires_grad_(False)
    torch.manual_seed(args.seed+22); tb = ThermalBasis(args.rank, args.basis_width, args.level).to(device)
    fit_thermal_basis(th, tb, args, device, args.flux_source); tb.eval().requires_grad_(False)
    torch.save(th.state_dict(), out/'thermal_low.pt'); torch.save(tb.state_dict(), out/'thermal_basis.pt')
    if args.stage == 'full':
        torch.manual_seed(args.seed); me = MixedPINO('mech', args.grid, args.low_modes, args.width, args.layers).to(device)
        torch.manual_seed(args.seed+33); fit_mech_base(me, th, args, device, convention=args.convention); me.eval().requires_grad_(False)
        torch.manual_seed(args.seed+44); mb = MechBasis(args.rank, args.basis_width, args.level).to(device)
        fit_mech_basis(th, me, tb, mb, args, device, args.flux_source, args.convention)
        torch.save(me.state_dict(), out/'mech_low.pt'); torch.save(mb.state_dict(), out/'mech_basis.pt')
    print('Saved weights to', out, '(use benchmark_mixed_thermoelastic.py for FEM comparison)')


if __name__ == '__main__': main()
