"""Verification of mixed_thermoelastic_pino.py without any training (random weights).
Run: python test_mixed_thermoelastic.py     Every check prints its measured value; failures raise.
"""
import math
import torch
import interface_basis_pino as core
import mixed_thermoelastic_pino as mx

torch.manual_seed(0)
dev = torch.device('cpu')
B, N, K, r = 3, 400, 6, 4
a = mx.sample_cases(B, dev)
a1 = a.clone(); a1[:, 3:] = 1.                      # homogeneous material
cth = .3*torch.randn(B, 3, K, K)/K; cme = .3*torch.randn(B, 5, K, K)/K
xy = core.sample_points(a, N, ring=True)
results = []


def check(name, value, tol):
    ok = value < tol; results.append(ok)
    print(f'[{"ok" if ok else "FAIL"}] {name}: {value:.3e} (tol {tol:.0e})')


def autograd_jac(fn, x):
    x = x.clone().requires_grad_(True); v = fn(x); cols = []
    for c in range(v.shape[-1]):
        cols.append(torch.autograd.grad(v[..., c].sum(), x, retain_graph=True)[0])
    return v.detach(), torch.stack(cols, -2)


# 1. analytic decoder gradients and forward-mode jacobians agree with reverse-mode autograd
for name, base, c in [('thermal', mx.thermal_base, cth), ('mech', mx.mech_base, cme)]:
    _, G = base(c, xy); _, Ga = autograd_jac(lambda x: base(c, x)[0], xy)
    check(f'{name} base analytic gradient vs autograd', (G-Ga).abs().max().item(), 2e-4)
th_basis = mx.ThermalBasis(r, 32, 2); me_basis = mx.MechBasis(r, 32, 2)
P = mx.Predictor(a, lambda a_: cth, lambda a_: cme, th_basis, me_basis, mode='proposed', level=2)
P.c_th = torch.randn(B, r); P.c_me = torch.randn(B, r)
for name, fn in [('thermal', P.thermal), ('mech', P.mech)]:
    v, vx, vy = mx.value_jac(fn, xy); _, Ja = autograd_jac(fn, xy)
    scale = Ja.abs().max().item()
    check(f'{name} corrected field forward-mode vs autograd (relative)', (torch.stack((vx, vy), -1)-Ja).abs().max().item()/scale, 2e-4)

# 2. homogeneous analytic solutions give zero first-order residuals
x = xy[..., 0]; o = torch.zeros_like(x); one = torch.ones_like(x)
Y = torch.stack((1-x, one, o), -1); Yx = torch.stack((-one, o, o), -1); Yy = torch.zeros_like(Y)
check('thermal residual of T=1-x, q=(1,0)', mx.thermal_rows(Y, Yx, Yy, one).abs().max().item(), 1e-6)
for conv in ('paper2d', '3d'):
    lam, mu = mx.lame(1.); beta = mx.thermal_modulus(1., conv); m = lam+2*mu
    ux = beta*x*(1-x)/(2*m); uxx = beta*(1-2*x)/(2*m)
    syy = lam*uxx-beta*(1-x)
    Y = torch.stack((ux, o, -beta/2*one, syy, o), -1)
    Yx = torch.stack((uxx, o, o, (-lam*beta/m+beta)*one, o), -1); Yy = torch.zeros_like(Y)
    check(f'mech residual of homogeneous analytic solution ({conv})', mx.mech_rows(Y, Yx, Yy, one, 1-x, conv).abs().max().item(), 1e-6)
z3 = torch.zeros(B, 3, K, K); z5 = torch.zeros(B, 5, K, K)
P0 = mx.Predictor(a1, lambda a_: z3, lambda a_: z5, mode='lift', level=2)
check('zero-coefficient thermal base equals T=1-x, q=(1,0)', (P0.thermal(xy)-torch.stack((1-x, one, o), -1)).abs().max().item(), 1e-6)
check('homogeneous material: thermal lifting is the identity on the exact solution', (P0.thermal(xy)-mx.thermal_base(z3, xy)[0]).abs().max().item(), 1e-6)
check('homogeneous material: thermal residual of lifted exact solution', P0.thermal_residual(xy).abs().max().item(), 1e-4)

# 3. hard interface and boundary constraints, measured at exact paired interface points
ang = torch.arange(180, dtype=torch.float32)*2*math.pi/180
n = torch.stack((ang.cos(), ang.sin()), -1)[None].expand(B, -1, -1); t = torch.stack((-n[..., 1], n[..., 0]), -1)
xg = a[:, None, :2]+a[:, None, 2:3]*n


def traces(P, phase):
    y, yx, yy = mx.value_jac(lambda p: P.all(p, phase), xg)
    return y, torch.stack((yx, yy), -1)


def interface_report(P, tag, level):
    (ym, gm), (yp, gp) = traces(P, 'inside'), traces(P, 'outside')
    nt = lambda s, v: mx._stress_nt(s, v)
    check(f'{tag}: [T]', (yp[..., 0]-ym[..., 0]).abs().max().item(), 5e-6)
    check(f'{tag}: [q.n]', ((yp[..., 1:3]-ym[..., 1:3])*n).sum(-1).abs().max().item(), 5e-5)
    check(f'{tag}: [u]', (yp[..., 3:5]-ym[..., 3:5]).abs().max().item(), 5e-6)
    sp, sm = nt(yp[..., 5:8], n), nt(ym[..., 5:8], n)
    check(f'{tag}: [sigma n]', max((sp[0]-sm[0]).abs().max().item(), (sp[1]-sm[1]).abs().max().item()), 2e-4)
    print(f'      allowed jumps: [q.t] max={((yp[..., 1:3]-ym[..., 1:3])*t).sum(-1).abs().max().item():.3g}, [s_tt] max={(sp[2]-sm[2]).abs().max().item():.3g}')
    for y, g, side, k, E in [(ym, gm, 'inside', a[:, None, 3], a[:, None, 4]), (yp, gp, 'outside', 1., torch.ones(B, 1))]:
        one_ = torch.ones_like(y[..., 0])
        th = mx.thermal_rows(y[..., :3], g[..., :3, 0], g[..., :3, 1], k*one_)
        me = mx.mech_rows(y[..., 3:], g[..., 3:, 0], g[..., 3:, 1], E*one_, y[..., 0])
        qs, ss = y[..., 1:3].abs().max().item(), y[..., 5:8].abs().max().item()
        vals = dict(fourier=th[..., 1:].abs().max().item()/qs, hooke=me[..., 2:].abs().max().item()/ss,
                    divq=th[..., 0].abs().max().item()/qs, divs=me[..., :2].abs().max().item()/ss)
        if level >= 1:
            check(f'{tag}: Fourier rows at interface, {side} (relative)', vals['fourier'], 1e-3)
            check(f'{tag}: Hooke rows at interface, {side} (relative)', vals['hooke'], 1e-3)
        if level >= 2:
            check(f'{tag}: div q at interface, {side} (relative)', vals['divq'], 2e-3)
            check(f'{tag}: div sigma at interface, {side} (relative)', vals['divs'], 2e-3)
        if level < 2: print(f'      not constrained at this level ({side}): '+', '.join(f'{k_}={v:.3g}' for k_, v in vals.items() if not ((k_ in ('fourier', 'hooke')) and level >= 1)))


def make(level, source='flux'):
    tb, mb = mx.ThermalBasis(r, 32, level), mx.MechBasis(r, 32, level)
    Q = mx.Predictor(a, lambda a_: cth, lambda a_: cme, tb, mb, mode='proposed', level=level, source=source)
    Q.c_th = P.c_th; Q.c_me = P.c_me
    return Q


interface_report(P, 'level 2', 2)
interface_report(make(1), 'level 1', 1)
interface_report(make(0), 'level 0 (no lift)', 0)
interface_report(make(2, 'gradient'), 'level 2 (gradient flux source)', 2)
P3 = mx.Predictor(a, lambda a_: cth, None, mx.ThermalBasis(r, 32, 3), mode='proposed', level=3); P3.c_th = P.c_th
y3m, y3mx, y3my = mx.value_jac(lambda p: P3.thermal(p, 'inside'), xg); y3p, y3px, y3py = mx.value_jac(lambda p: P3.thermal(p, 'outside'), xg)
check('level 3 (stream function): [T]', (y3p[..., 0]-y3m[..., 0]).abs().max().item(), 5e-6)
check('level 3: [q.n]', ((y3p[..., 1:]-y3m[..., 1:])*n).sum(-1).abs().max().item(), 5e-5)
for y_, yx_, yy_, k_, side in ((y3m, y3mx, y3my, a[:, None, 3], 'inside'), (y3p, y3px, y3py, torch.ones(B, 1), 'outside')):
    check(f'level 3: Fourier rows at interface, {side} (relative)', (mx.thermal_rows(y_, yx_, yy_, k_*torch.ones_like(y_[..., 0]))[..., 1:].abs().max()/y_[..., 1:].abs().max()).item(), 1e-3)
P3.cme = cme; P3.me_basis = mx.MechBasis(r, 32, 3); P3.c_me = P.c_me
interface_report(P3, 'level 3 (8 outputs)', 1)
m3 = P3.mech_residual(xy); P3.c_me = None; l3 = P3.mech_residual(xy); P3.c_me = P.c_me
mb0 = mx.mech_system(lambda p: mx.mech_base(cme, p)[0], None, a, xy, P3.thermal(xy)[..., 0].detach())[0].unflatten(1, (-1, 5))
check('level 3: div sigma of the Airy-lifted field equals div sigma of the smooth base everywhere', (l3[..., :2]-mb0[..., :2]).abs().max().item()/mb0[..., :2].abs().max().item(), 2e-3)
r3 = P3.thermal_residual(xy); rb = mx.thermal_system(lambda p: mx.thermal_base(cth, p)[0], None, a, xy)[0].unflatten(1, (-1, 3))
check('level 3: div q of corrected field equals div q of the smooth base everywhere', (r3[..., 0]-rb[..., 0]).abs().max().item()/rb[..., 0].abs().max().item(), 1e-3)
check('interface temperature shortcut equals full thermal field at the interface', (P.interface_temperature(xg)-P.thermal(xg, 'outside')[..., 0]).abs().max().item(), 5e-6)
Ph = mx.Predictor(a1, lambda a_: cth, lambda a_: cme, th_basis, me_basis, mode='proposed', level=2); Ph.c_th = P.c_th; Ph.c_me = P.c_me
yh_m, yh_p = Ph.all(xg, 'inside'), Ph.all(xg, 'outside')
check('homogeneous material: no jump in any of the 8 fields (allowed jumps vanish too)', (yh_m-yh_p).abs().max().item(), 5e-5)

s = torch.linspace(0, 1, 65)[None].expand(B, -1); zz = torch.zeros_like(s); oo = torch.ones_like(s)
edge = lambda u, v: P.all(torch.stack((u, v), -1))
L, Rr, Bo, To = edge(zz, s), edge(oo, s), edge(s, zz), edge(s, oo)
check('outer BC T(0,y)=1, T(1,y)=0', max((L[..., 0]-1).abs().max().item(), Rr[..., 0].abs().max().item()), 1e-6)
check('outer BC qy=0 at y=0,1', max(Bo[..., 2].abs().max().item(), To[..., 2].abs().max().item()), 1e-6)
check('outer BC ux=0 at x=0,1', max(L[..., 3].abs().max().item(), Rr[..., 3].abs().max().item()), 1e-6)
check('outer BC uy=0 at y=0,1', max(Bo[..., 4].abs().max().item(), To[..., 4].abs().max().item()), 1e-6)
check('outer BC sxy=0 on four edges', max(v[..., 7].abs().max().item() for v in (L, Rr, Bo, To)), 1e-6)

# 4. affine structure: residual(adm + Psi c) = r0 + D c, and the online solve reduces the fit residual
r0, D = mx.thermal_system(P.thermal0, th_basis, a, xy)
check('thermal residual is affine in c', (mx._flat(P.thermal_residual(xy))-(r0+torch.einsum('bnr,br->bn', D, P.c_th))).abs().max().item()/r0.abs().max().item(), 1e-4)
T = P.thermal(xy)[..., 0].detach()
m0, Dm = mx.mech_system(P.mech0, me_basis, a, xy, T)
check('mech residual is affine in c', (mx._flat(P.mech_residual(xy))-(m0+torch.einsum('bnr,br->bn', Dm, P.c_me))).abs().max().item()/m0.abs().max().item(), 1e-4)
c = mx.solve_coeff(r0, D); after = (r0+torch.einsum('bnr,br->bn', D, c)).square().mean().item(); before = r0.square().mean().item()
check('thermal least squares does not increase fit residual (after/before - 1)', after/before-1, 1e-6)
print(f'      thermal fit residual ms {before:.4g} -> {after:.4g}; cond(D scaled) = {torch.linalg.cond((D/D.square().mean(1, keepdim=True).sqrt()).double()).max().item():.3g}')

# 5. bilevel gradients are finite and non-zero for both bases
class A: batch, points, ridge, diversity, lr, basis_steps = 2, 96, 1e-4, 1e-3, 1e-3, 1
th_net = mx.MixedPINO('thermal'); me_net = mx.MixedPINO('mech')
for name, net, run in [('thermal', th_basis, lambda: mx.fit_thermal_basis(th_net, th_basis, A, dev)),
                       ('mech', me_basis, lambda: mx.fit_mech_basis(th_net, me_net, th_basis, me_basis, A, dev))]:
    run(); gr = torch.cat([p.grad.flatten() for p in net.parameters()])
    check(f'{name} basis bilevel gradient finite', float(not torch.isfinite(gr).all()), .5)
    check(f'{name} basis bilevel gradient non-zero (1/norm)', 1/(gr.norm().item()+1e-30), 1e8)
print('\nALL CHECKS PASSED' if all(results) else f'\n{results.count(False)} CHECK(S) FAILED')
raise SystemExit(0 if all(results) else 1)
