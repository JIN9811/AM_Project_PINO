"""Benchmark of the mixed thermoelastic learned-basis PINO against an independent FEM reference.
Models on identical held-out inputs: Low (mixed base, K low), High (K high), Lift (Low + interface-consistent
lifting), Proposed (Lift + learned basis, online coefficient solve; thermal first, then mechanics).
Requires interface_basis_pino.py, benchmark_interface_pino.py (unchanged scalar code; mesh and thermal FEM
are reused from it) and mixed_thermoelastic_pino.py in the same directory.
The FEM (conforming P1 triangles, polygonal interface, plane strain) is evaluation-only and is not ADINA.
"""
import argparse, csv, json, math, time
from pathlib import Path
import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LinearSegmentedColormap
import interface_basis_pino as core
import benchmark_interface_pino as sb
import mixed_thermoelastic_pino as mx

MODELS = ('low', 'high', 'lift', 'proposed')
LABELS = {'low': 'Low-mode mixed PINO', 'high': 'High-mode mixed PINO', 'lift': 'Low + lifting', 'proposed': 'Low + learned basis'}
SHORT = {'low': 'Low', 'high': 'High', 'lift': 'Lift', 'proposed': 'Proposed'}
COLORS = {'low': '#257de0', 'high': '#f47230', 'lift': '#00b894', 'proposed': '#f2a600'}   # fixed categorical order
INK, INK2 = '#191919', '#666666'
SEQ = LinearSegmentedColormap.from_list('seq_blue', ['#eef5fe', '#b6d5f8', '#6aabf1', '#257de0', '#0f4a96', '#0e3d7e'])
DIV = LinearSegmentedColormap.from_list('div_blue_red', ['#0f4a96', '#6aabf1', '#efefef', '#f08e8e', '#b3262a'])
NETS = ('thermal_low', 'thermal_high', 'thermal_basis', 'mech_low', 'mech_high', 'mech_basis')


# ----------------------------------------------------------------------------- reference FEM
def fem_thermoelastic(a, nangle, ninner, nouter, convention='paper2d', nu=mx.NU):
    """Sequential P1 FEM: thermal problem from the scalar benchmark (same mesh), then plane-strain
    thermoelasticity with the nodal temperature as load. ux=0 on x=0,1; uy=0 on y=0,1; other tractions zero.
    Returns element-centroid values Y[ne,8] in mx.ORDER plus mesh data."""
    a = np.asarray(a, dtype=float); ref = sb.fitted_fem(a[:4], nangle, ninner, nouter)
    xy, tri, phase, area, T = ref['xy'], ref['tri'], ref['phase'], ref['area'], ref['T']
    x = xy[tri]; det = 2*area
    grad = np.stack([np.stack([x[:, 1, 1]-x[:, 2, 1], x[:, 2, 0]-x[:, 1, 0]], -1),
                     np.stack([x[:, 2, 1]-x[:, 0, 1], x[:, 0, 0]-x[:, 2, 0]], -1),
                     np.stack([x[:, 0, 1]-x[:, 1, 1], x[:, 1, 0]-x[:, 0, 0]], -1)], 1)/det[:, None, None]
    E = np.where(phase, a[4], 1.); lam = E*nu/((1+nu)*(1-2*nu)); mu = E/(2*(1+nu))
    beta = (2*(lam+mu) if convention == 'paper2d' else 3*lam+2*mu)
    ne = len(tri); Bm = np.zeros((ne, 3, 6))
    Bm[:, 0, 0::2] = grad[:, :, 0]; Bm[:, 1, 1::2] = grad[:, :, 1]; Bm[:, 2, 0::2] = grad[:, :, 1]; Bm[:, 2, 1::2] = grad[:, :, 0]
    D = np.zeros((ne, 3, 3)); D[:, 0, 0] = D[:, 1, 1] = lam+2*mu; D[:, 0, 1] = D[:, 1, 0] = lam; D[:, 2, 2] = mu
    ke = area[:, None, None]*np.einsum('eai,eab,ebj->eij', Bm, D, Bm)
    dof = np.stack((2*tri, 2*tri+1), -1).reshape(ne, 6)
    rows = np.broadcast_to(dof[:, :, None], ke.shape).ravel(); cols = np.broadcast_to(dof[:, None, :], ke.shape).ravel()
    nd = 2*len(xy); K = coo_matrix((ke.ravel(), (rows, cols)), shape=(nd, nd)).tocsr()
    Tbar = T[tri].mean(1)                                   # exact element integral of the P1 temperature
    fe = (area*beta*Tbar)[:, None]*(Bm[:, 0, :]+Bm[:, 1, :])
    Fv = np.bincount(dof.ravel(), fe.ravel(), minlength=nd)
    fixed = np.zeros(nd, bool)
    fixed[0::2] = np.isclose(xy[:, 0], 0, atol=1e-12, rtol=0) | np.isclose(xy[:, 0], 1, atol=1e-12, rtol=0)
    fixed[1::2] = np.isclose(xy[:, 1], 0, atol=1e-12, rtol=0) | np.isclose(xy[:, 1], 1, atol=1e-12, rtol=0)
    free = ~fixed; u = np.zeros(nd); u[free] = spsolve(K[free][:, free].tocsc(), Fv[free])
    eps = np.einsum('eai,ei->ea', Bm, u[dof]); sig = np.einsum('eab,eb->ea', D, eps); sig[:, :2] -= (beta*Tbar)[:, None]
    U = u.reshape(-1, 2)
    Y = np.column_stack((ref['Tc'], ref['q'], U[tri].mean(1), sig))
    nodal = np.column_stack((T, U))                           # continuous nodal fields T, ux, uy
    return dict(xy=xy, tri=tri, phase=phase, area=area, p=ref['p'], Y=Y, nodal=nodal, grad=grad)


def rel_l2(pred, ref, weight, den_ref=None):
    weight = weight[:, None] if np.ndim(pred) == 2 else weight
    den = np.sum((weight if den_ref is None or np.ndim(den_ref) == np.ndim(pred) else weight.reshape(-1, 1))*(ref if den_ref is None else den_ref)**2)
    return float(np.sqrt(np.sum(weight*(pred-ref)**2)/den)) if den > 1e-24 else float('nan')


GROUPS = {'T': [0], 'q': [1, 2], 'u': [3, 4], 's': [5, 6, 7]}


def field_metrics(Y, Yref, area, good, near, channels):
    """Relative area-weighted L2 per physical group; components are scaled by their group's norm
    (safe for near-zero components such as qy, uy, sxy)."""
    out = {}
    for key, mask in (('global', good), ('near', good & near)):
        w = area[mask]
        for g, idx in GROUPS.items():
            if idx[-1] >= channels: continue
            out[f'{key}_{g}'] = rel_l2(Y[mask][:, idx], Yref[mask][:, idx], w)
            if len(idx) > 1:
                for c in idx: out[f'{key}_{mx.ORDER[c]}_sc'] = rel_l2(Y[mask][:, c], Yref[mask][:, c], w, Yref[mask][:, idx])
    return out


def reference_convergence(coarse, fine, a, band):
    """Coarse solution evaluated at fine centroids (same phase only): nodal fields interpolated, fluxes/stresses elementwise."""
    tr = mtri.Triangulation(coarse['xy'][:, 0], coarse['xy'][:, 1], coarse['tri'])
    p = fine['p']; ix = tr.get_trifinder()(p[:, 0], p[:, 1]); safe = np.maximum(ix, 0)
    rho = np.linalg.norm(p-np.asarray(a[:2]), axis=1); exact = rho < a[2]
    good = (ix >= 0) & (coarse['phase'][safe] == fine['phase']) & (exact == fine['phase'])
    tri = coarse['tri'][safe]; delta = p-coarse['xy'][tri[:, 0]]
    gn = np.einsum('eni,enf->efi', coarse['grad'][safe], coarse['nodal'][tri])     # gradient of each nodal field
    nod = coarse['nodal'][tri[:, 0]]+np.einsum('efi,ei->ef', gn, delta)
    Yc = coarse['Y'][safe].copy(); Yc[:, [0, 3, 4]] = nod
    out = {k: v for k, v in field_metrics(Yc, fine['Y'], fine['area'], good, np.abs(rho-a[2]) < band, 8).items() if not k.endswith('_sc')}
    out['excluded_area_fraction'] = float(1-fine['area'][good].sum()/fine['area'].sum())
    return out


def verify_fem(convention='paper2d'):
    """Homogeneous analytic solution: T=1-x, q=(1,0), ux=beta x(1-x)/(2(lam+2mu)), sxx=-beta/2."""
    lam, mu = mx.lame(1.); beta = mx.thermal_modulus(1., convention); m = lam+2*mu; rows = []
    for na, ni, no in ((48, 6, 12), (96, 12, 24), (192, 24, 48), (384, 48, 96)):
        r = fem_thermoelastic([.45, .55, .15, 1., 1.], na, ni, no, convention); x = r['p'][:, 0]; o = np.zeros_like(x)
        ex = np.column_stack((1-x, o+1, o, beta*x*(1-x)/(2*m), o, o-beta/2, lam*beta*(1-2*x)/(2*m)-beta*(1-x), o))
        rows.append(dict(nangle=na, elements=len(x), **{g: rel_l2(r['Y'][:, i], ex[:, i], r['area']) for g, i in GROUPS.items()}))
    return rows


# ----------------------------------------------------------------------------- model evaluation helpers
def eval_fields(P, p, chunk, full):
    out = []
    with torch.no_grad():
        for i in range(0, len(p), chunk):
            xy = torch.as_tensor(p[i:i+chunk], device=P.a.device, dtype=P.a.dtype)[None]
            out.append((P.all(xy) if full else P.thermal(xy))[0].cpu().numpy())
    return np.concatenate(out)


def interface_metrics(P, full):
    a = P.a; ang = torch.arange(128, device=a.device, dtype=a.dtype)*2*math.pi/128
    n = torch.stack((ang.cos(), ang.sin()), -1)[None]; p = a[:, None, :2]+a[:, None, 2:3]*n
    fn = (lambda ph: (lambda x: P.all(x, ph))) if full else (lambda ph: (lambda x: P.thermal(x, ph)))
    with torch.no_grad(): (ym, mx_, my_), (yp, px_, py_) = mx.value_jac(fn('inside'), p), mx.value_jac(fn('outside'), p)
    out = {'jump_T': (yp[..., 0]-ym[..., 0]).abs().max().item(), 'jump_qn': ((yp[..., 1:3]-ym[..., 1:3])*n).sum(-1).abs().max().item()}
    one = torch.ones_like(ym[..., 0]); sides = ((ym, mx_, my_, a[:, None, 3]*one, a[:, None, 4]*one), (yp, px_, py_, one, one))
    out['if_fourier'] = max(mx.thermal_rows(y[..., :3], yx[..., :3], yy[..., :3], k)[..., 1:].abs().max().item() for y, yx, yy, k, _ in sides)
    if full:
        sp, sm = mx._stress_nt(yp[..., 5:8], n), mx._stress_nt(ym[..., 5:8], n)
        out['jump_u'] = (yp[..., 3:5]-ym[..., 3:5]).abs().max().item()
        out['jump_tn'] = max((sp[0]-sm[0]).abs().max().item(), (sp[1]-sm[1]).abs().max().item())
        out['if_hooke'] = max(mx.mech_rows(y[..., 3:], yx[..., 3:], yy[..., 3:], E, y[..., 0], P.convention)[..., 2:].abs().max().item() for y, yx, yy, _, E in sides)
    return out


def bc_metrics(P, full):
    a = P.a; t = torch.linspace(0, 1, 64, device=a.device)[None]; z = torch.zeros_like(t); o = torch.ones_like(t)
    with torch.no_grad():
        ev = lambda u, v: (P.all if full else P.thermal)(torch.stack((u, v), -1))
        L, R, Bt, Tp = ev(z, t), ev(o, t), ev(t, z), ev(t, o)
    out = {'bc_T': max((L[..., 0]-1).abs().max().item(), R[..., 0].abs().max().item()), 'bc_qy': max(Bt[..., 2].abs().max().item(), Tp[..., 2].abs().max().item())}
    if full:
        out.update(bc_ux=max(L[..., 3].abs().max().item(), R[..., 3].abs().max().item()), bc_uy=max(Bt[..., 4].abs().max().item(), Tp[..., 4].abs().max().item()),
                   bc_sxy=max(v[..., 7].abs().max().item() for v in (L, R, Bt, Tp)))
    return out


def residual_metrics(P, xq, full):
    rms = lambda v: v.square().mean().sqrt().item()
    r = P.thermal_residual(xq); out = {'res_th_div': rms(r[..., 0]), 'res_th_con': rms(r[..., 1:]), 'res_th': r.square().sum(-1).mean().sqrt().item()}
    if full:
        r = P.mech_residual(xq); out.update(res_me_div=rms(r[..., :2]), res_me_con=rms(r[..., 2:]), res_me=r.square().sum(-1).mean().sqrt().item())
    return out


# ----------------------------------------------------------------------------- plots
def _style(ax):
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'): ax.spines[s].set_color('#c8c8c8')
    ax.tick_params(colors=INK2, labelsize=8); ax.grid(axis='y', color='#e6e6e6', lw=.6); ax.set_axisbelow(True)


def plot_fields(path, ref, results, chans, error):
    """Rows: reference then models (or model-minus-reference errors). Sequential single hue for fields with the
    reference colour range; diverging blue-grey-red, symmetric about zero and shared per column, for errors."""
    tri, xy = ref['tri'], ref['xy']; names = ([] if error else ['FEM reference'])+[LABELS[m] for m in MODELS]
    fig, axes = plt.subplots(len(names), len(chans), figsize=(2.5*len(chans)+.6, 2.45*len(names)), layout='constrained', squeeze=False)
    for j, c in enumerate(chans):
        r = ref['Y'][:, c]
        if error:
            vals = [results[m][:, c]-r for m in MODELS]; v = max(np.percentile(np.abs(e), 99) for e in vals); kw = dict(cmap=DIV, vmin=-v, vmax=v)
        else:
            vals = [r]+[results[m][:, c] for m in MODELS]; lo, hi = r.min(), r.max(); pad = max(1e-9, .02*(hi-lo)); kw = dict(cmap=SEQ, vmin=lo-pad, vmax=hi+pad)
        for i, (name, v_) in enumerate(zip(names, vals)):
            ax = axes[i, j]; im = ax.tripcolor(xy[:, 0], xy[:, 1], tri, facecolors=v_, rasterized=True, **kw)
            ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_color('#c8c8c8')
            ax.set_title(f'{name}: {mx.ORDER[c]}'+(' error' if error else ''), fontsize=8, color=INK)
        cb = fig.colorbar(im, ax=axes[:, j], shrink=.5, extend='both', location='bottom', pad=.01); cb.ax.tick_params(labelsize=7, colors=INK2); cb.outline.set_visible(False)
    fig.savefig(path, dpi=130); plt.close(fig)


def plot_summary(path, rows, full, group):
    keys = [('near_q', 'Near-interface heat flux, relative L2'), ('global_q', 'Global heat flux, relative L2'), ('global_T', 'Global temperature, relative L2'), ('res_th', 'Thermal first-order residual RMS')]
    if full: keys += [('near_s', 'Near-interface stress, relative L2'), ('global_s', 'Global stress, relative L2'), ('global_u', 'Global displacement, relative L2'), ('res_me', 'Mechanical first-order residual RMS')]
    fig, axs = plt.subplots(len(keys)//4, 4, figsize=(13, 3.3*(len(keys)//4)), layout='constrained', squeeze=False)
    for ax, (key, label) in zip(axs.flat, keys):
        for i, m in enumerate(MODELS):
            v = np.array([r[key] for r in rows if r['model'] == m]); jit = (np.arange(len(v))-(len(v)-1)/2)*.5/max(len(v), 1)
            ax.scatter(i+jit, v, s=26, color=COLORS[m], edgecolor='white', linewidth=.8, zorder=3, label=LABELS[m] if key == keys[0][0] else None)
            ax.hlines(v.mean(), i-.32, i+.32, color=INK, lw=2, zorder=4)
            ax.annotate(f'{v.mean():.3g}', (i, 1.0), xycoords=ax.get_xaxis_transform(), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=8, color=INK)
        ax.set_yscale('log'); ax.set_xticks(range(len(MODELS)), [SHORT[m] for m in MODELS]); ax.set_title(label, fontsize=9, color=INK, loc='left', pad=16); _style(ax)
    fig.legend(loc='outside lower center', ncols=4, frameon=False, fontsize=8)
    fig.suptitle(f'{group}: one dot per held-out case; black bar and the number above each column = mean over cases (log scale)', fontsize=10, color=INK, x=.01, ha='left')
    fig.savefig(path, dpi=140); plt.close(fig)


def plot_history(path, hist):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4), layout='constrained')
    for ax, kind, title in ((axs[0], 'base', 'Base operators: FOSLS training loss'), (axs[1], 'basis', 'Bases: corrected query residual (mean square)')):
        sel = [k for k in hist if hist[k] and (('basis' in k) == (kind == 'basis'))]
        for k, col in zip(sel, ('#257de0', '#f47230', '#00b894', '#f2a600')):
            v = np.asarray(hist[k]); w = max(1, len(v)//100); sm = np.convolve(v, np.ones(w)/w, mode='valid')
            ax.plot(np.arange(len(sm))+w, sm, color=col, lw=2, label=k)
        ax.set_yscale('log'); ax.set_xlabel('training step', fontsize=8, color=INK2); ax.set_title(title+' (running mean)', fontsize=9, loc='left', color=INK); _style(ax)
        if sel: ax.legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=140); plt.close(fig)


def csv_write(path, rows):
    if not rows: return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


# ----------------------------------------------------------------------------- main
def main():
    p = mx.add_model_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument('--stage', choices=('thermal', 'full'), default='full', help="'thermal' = 3-output mixed heat only")
    p.add_argument('--high-base-steps', type=int, default=None)
    p.add_argument('--test-cases', type=int, default=8, help='number per contrast group'); p.add_argument('--test-points', type=int, default=2048)
    p.add_argument('--ood', action='store_true', help='also test k and E ratios = 15 on the same geometries')
    p.add_argument('--near-band', type=float, default=.04)
    p.add_argument('--fem-angle', type=int, default=384); p.add_argument('--fem-inner', type=int, default=48); p.add_argument('--fem-outer', type=int, default=96)
    p.add_argument('--check-convergence', action='store_true', help='also solve half-resolution FEM for each test case')
    p.add_argument('--chunk', type=int, default=16384); p.add_argument('--output', type=Path, default=Path('runs/mixed_benchmark'))
    p.add_argument('--load', type=Path, default=None, help='directory with compatible weights; missing networks are trained')
    p.add_argument('--train-only', default=None, help='comma list of networks to train in this call, then exit (staged runs)')
    p.add_argument('--no-plots', action='store_true'); p.add_argument('--verify-fem', action='store_true')
    args = p.parse_args(); device = torch.device(args.device); torch.set_num_threads(args.threads); out = args.output; out.mkdir(parents=True, exist_ok=True)
    full = args.stage == 'full'; load = args.load or out
    if args.verify_fem:
        rows = verify_fem(args.convention); csv_write(out/'fem_analytic_check.csv', rows)
        for r in rows: print(r)
    hist_path = out/'training_history.json'; hist = json.loads(hist_path.read_text()) if hist_path.exists() else {}
    tinfo_path = out/'training_seconds.json'; tinfo = json.loads(tinfo_path.read_text()) if tinfo_path.exists() else {}
    only = set(args.train_only.split(',')) if args.train_only else None; nets = {}; pending = False

    def obtain(name, build, train, seed):
        nonlocal pending
        torch.manual_seed(args.seed); net = build().to(device); f = load/f'{name}.pt'
        if f.exists(): net.load_state_dict(torch.load(f, map_location=device, weights_only=True))
        elif pending or (only is not None and name not in only): pending = True; return None
        else:
            torch.manual_seed(args.seed+seed); t0 = time.perf_counter(); hist[name] = train(net); tinfo[name] = time.perf_counter()-t0
            hist_path.write_text(json.dumps(hist)); tinfo_path.write_text(json.dumps(tinfo))
        net.eval().requires_grad_(False); torch.save(net.state_dict(), out/f'{name}.pt'); nets[name] = net; return net

    base = lambda kind, K: (lambda: mx.MixedPINO(kind, args.grid, K, args.width, args.layers))
    hs = args.high_base_steps or args.base_steps
    obtain('thermal_low', base('thermal', args.low_modes), lambda n: mx.fit_thermal_base(n, args, device), 11)
    obtain('thermal_high', base('thermal', args.high_modes), lambda n: mx.fit_thermal_base(n, args, device, hs), 11)
    obtain('thermal_basis', lambda: mx.ThermalBasis(args.rank, args.basis_width, args.level),
           lambda n: mx.fit_thermal_basis(nets['thermal_low'], n, args, device, args.flux_source), 22)
    if full:
        obtain('mech_low', base('mech', args.low_modes), lambda n: mx.fit_mech_base(n, nets['thermal_low'], args, device, convention=args.convention), 33)
        obtain('mech_high', base('mech', args.high_modes), lambda n: mx.fit_mech_base(n, nets['thermal_high'], args, device, hs, args.convention), 33)
        obtain('mech_basis', lambda: mx.MechBasis(args.rank, args.basis_width, args.level),
               lambda n: mx.fit_mech_basis(nets['thermal_low'], nets['mech_low'], nets['thermal_basis'], n, args, device, args.flux_source, args.convention), 44)
    if not args.no_plots and hist: plot_history(out/'training_history.png', hist)
    if pending or only is not None:
        print('Trained/loaded:', sorted(nets), '- evaluation skipped (staged run).'); return
    g = nets.get; me = lambda k: g(k) if full else None
    params = {'low': mx.nparams(g('thermal_low'))+(mx.nparams(g('mech_low')) if full else 0), 'high': mx.nparams(g('thermal_high'))+(mx.nparams(g('mech_high')) if full else 0)}
    params['basis_only'] = mx.nparams(g('thermal_basis'))+(mx.nparams(g('mech_basis')) if full else 0)
    params.update(lift=params['low'], proposed=params['low']+params['basis_only'])

    def build(name, a, xf):
        kw = dict(convention=args.convention, ridge=args.ridge, source=args.flux_source)
        if name == 'high': return mx.Predictor(a, g('thermal_high'), me('mech_high'), mode='base', **kw)
        if name == 'low': return mx.Predictor(a, g('thermal_low'), me('mech_low'), mode='base', **kw)
        if name == 'lift': return mx.Predictor(a, g('thermal_low'), me('mech_low'), mode='lift', level=max(1, args.level), **kw)
        P = mx.Predictor(a, g('thermal_low'), me('mech_low'), g('thermal_basis'), me('mech_basis'), 'proposed', args.level, **kw)
        P.fit_thermal(xf)
        if full: P.fit_mech(xf)
        return P

    gen = torch.Generator(device=device).manual_seed(args.seed+100000); cases = mx.sample_cases(args.test_cases, device, generator=gen)
    groups = [('ID', cases)]
    if args.ood:
        ood = cases.clone(); ood[:, 3:] = 15.; groups.append(('OOD15', ood))
    rows, conv, refinfo = [], [], []; chans = 8 if full else 3
    build('proposed', cases[:1], core.sample_points(cases[:1], 128, ring=True, generator=gen))      # warm-up outside timing
    for group, aa in groups:
        for idx, a0 in enumerate(aa):
            a = a0[None]; av = a0.detach().cpu().numpy().astype(float); cid = f'{group}_{idx:03d}'
            t0 = time.perf_counter(); ref = fem_thermoelastic(av, args.fem_angle, args.fem_inner, args.fem_outer, args.convention); ftime = time.perf_counter()-t0
            d = np.linalg.norm(ref['p']-av[:2], axis=1)-av[2]; good = (d < 0) == ref['phase']; near = np.abs(d) < args.near_band
            refinfo.append(dict(case=cid, fem_seconds=ftime, nodes=len(ref['xy']), elements=len(ref['tri']), excluded_area_fraction=float(1-ref['area'][good].sum()/ref['area'].sum())))
            if args.check_convergence:
                coarse = fem_thermoelastic(av, max(8, args.fem_angle//2), max(1, args.fem_inner//2), max(1, args.fem_outer//2), args.convention)
                conv.append(dict(case=cid, **reference_convergence(coarse, ref, av, args.near_band)))
            cg = torch.Generator(device=device).manual_seed(args.seed+200000+idx)       # same points for all models, ID and OOD
            xf = core.sample_points(a, args.test_points, ring=True, generator=cg); xq = core.sample_points(a, args.test_points, ring=True, generator=cg)
            results = {}
            for name in MODELS:
                t0 = time.perf_counter(); P = build(name, a, xf); setup = time.perf_counter()-t0
                t0 = time.perf_counter(); Y = eval_fields(P, ref['p'], args.chunk, full); ft = time.perf_counter()-t0
                row = dict(case=cid, group=group, model=name, cx=av[0], cy=av[1], radius=av[2], k_ratio=av[3], E_ratio=av[4], real_parameters=params[name],
                           setup_seconds=setup, field_seconds=ft, online_seconds=setup+ft, **field_metrics(Y, ref['Y'][:, :chans], ref['area'], good, near, chans),
                           **residual_metrics(P, xq, full), **interface_metrics(P, full), **bc_metrics(P, full))
                if name == 'proposed':
                    for j, c in enumerate(P.c_th[0].tolist()): row[f'c_th{j}'] = c
                    if full:
                        for j, c in enumerate(P.c_me[0].tolist()): row[f'c_me{j}'] = c
                rows.append(row); results[name] = Y
                print(f'{cid:9s} {name:9s} T={row["global_T"]:.4f} q={row["global_q"]:.4f} near q={row["near_q"]:.4f}'
                      + (f' | u={row["global_u"]:.4f} s={row["global_s"]:.4f} near s={row["near_s"]:.4f}' if full else '')
                      + f' | res_th={row["res_th"]:.3g}'+(f' res_me={row["res_me"]:.3g}' if full else ''), flush=True)
            if not args.no_plots and idx == 0:
                for tag, ch in (('thermal', [0, 1, 2]), ('mech', [3, 4, 5, 6, 7]))[:2 if full else 1]:
                    plot_fields(out/f'fields_{group}_{tag}.png', ref, results, ch, False); plot_fields(out/f'error_{group}_{tag}.png', ref, results, ch, True)
    csv_write(out/'per_case.csv', rows); csv_write(out/'reference_mesh.csv', refinfo); csv_write(out/'reference_convergence.csv', conv)
    skip = {'case', 'group', 'model', 'cx', 'cy', 'radius', 'k_ratio', 'E_ratio', 'real_parameters'}; summary = []
    for group, _ in groups:
        for name in MODELS:
            sub = [r for r in rows if r['group'] == group and r['model'] == name]; rec = dict(group=group, model=name, n=len(sub), real_parameters=params[name])
            for key in [k for k in sub[0] if k not in skip and not k.startswith('c_')]:
                v = np.array([r[key] for r in sub], float); rec[key+'_mean'] = float(np.nanmean(v)); rec[key+'_std'] = float(np.nanstd(v, ddof=1)) if len(v) > 1 else float('nan')
            summary.append(rec)
        if not args.no_plots: plot_summary(out/f'summary_{group}.png', [r for r in rows if r['group'] == group], full, group)
    csv_write(out/'summary.csv', summary)
    meta = dict(config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, channel_order=mx.ORDER, training_seconds=tinfo, real_parameters=params,
                reference='independent polygon-interface P1 FEM (thermal, then plane-strain thermoelastic), evaluation only; not ADINA',
                residual='first-order least squares rows: thermal [div q, (q+k grad T)/sqrt(k)], mechanical [div sigma, (sigma-C:(eps-T I))/sqrt(E)]; equal mixture of uniform and interface-band points; phasewise, jumps reported separately',
                errors='area-weighted relative L2 at FEM element centroids; *_sc components are scaled by the norm of their vector/tensor group; near = |d| < near_band',
                rank='fixed rank per physics, sequential solves (thermal coefficients first, mechanics with the corrected temperature)',
                warning='Single training seed. No validation claim without repeated seeds and a converged reference. Online times are single unoptimised measurements.')
    (out/'metadata.json').write_text(json.dumps(meta, indent=2), encoding='utf-8'); print('Saved benchmark to', out)


if __name__ == '__main__': main()
