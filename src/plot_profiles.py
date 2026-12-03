"""Line profiles across the interface: FEM reference vs Low / High / Proposed, from saved weights.
python plot_profiles.py RUN_DIR CASE_INDEX [ID|OOD15] [out.png]
Row 1: full line, row 2: zoom on one interface crossing.
(a) dT/dx on the horizontal line through the inclusion centre  (normal gradient: jumps)
(b) q_x  on the vertical line through the centre               (tangential flux: jumps)
(c) s_yy on the horizontal line                                (tangential stress: jumps)
"""
import sys, json, glob
from pathlib import Path
import numpy as np, torch, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.tri as mtri
from matplotlib import font_manager as fm
import interface_basis_pino as core, mixed_thermoelastic_pino as mx, benchmark_mixed_thermoelastic as bm
for f in glob.glob('/usr/share/fonts/**/NotoSansCJK-*.ttc', recursive=True): fm.fontManager.addfont(f)
plt.rcParams.update({'font.family': ['Noto Sans CJK KR', 'Malgun Gothic', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9})
run = Path(sys.argv[1]); idx = int(sys.argv[2]); group = sys.argv[3] if len(sys.argv) > 3 else 'ID'; out = sys.argv[4] if len(sys.argv) > 4 else f'profiles_{group}_{idx:03d}.png'
cfg = json.load(open(run/'metadata.json'))['config']; dev = torch.device('cpu'); torch.set_num_threads(2)
def load(name, net): net.load_state_dict(torch.load(run/f'{name}.pt', map_location=dev, weights_only=True)); return net.eval().requires_grad_(False)
B = lambda kind, K: mx.MixedPINO(kind, cfg['grid'], K, cfg['width'], cfg['layers'])
tl, th, ml, mh = load('thermal_low', B('thermal', cfg['low_modes'])), load('thermal_high', B('thermal', cfg['high_modes'])), load('mech_low', B('mech', cfg['low_modes'])), load('mech_high', B('mech', cfg['high_modes']))
tb, mb = load('thermal_basis', mx.ThermalBasis(cfg['rank'], cfg['basis_width'], cfg['level'])), load('mech_basis', mx.MechBasis(cfg['rank'], cfg['basis_width'], cfg['level']))
# identical test case and collocation points as the benchmark
gen = torch.Generator(device=dev).manual_seed(cfg['seed']+100000); cases = mx.sample_cases(cfg['test_cases'], dev, generator=gen)
if group == 'OOD15': cases[:, 3:] = 15.
a = cases[idx:idx+1]; av = a[0].numpy().astype(float); cx, cy, R = av[:3]
cg = torch.Generator(device=dev).manual_seed(cfg['seed']+200000+idx); xf = core.sample_points(a, cfg['test_points'], ring=True, generator=cg)
kw = dict(convention=cfg['convention'], ridge=cfg['ridge'], source=cfg['flux_source'])
P = {'Low': mx.Predictor(a, tl, ml, mode='base', **kw), 'High': mx.Predictor(a, th, mh, mode='base', **kw), 'Proposed': mx.Predictor(a, tl, ml, tb, mb, 'proposed', cfg['level'], **kw)}
P['Proposed'].fit_thermal(xf); P['Proposed'].fit_mech(xf)
ref = bm.fem_thermoelastic(av, cfg['fem_angle'], cfg['fem_inner'], cfg['fem_outer'], cfg['convention'])
finder = mtri.Triangulation(ref['xy'][:, 0], ref['xy'][:, 1], ref['tri']).get_trifinder()
s = np.linspace(.002, .998, 1601); eps = 1e-4
lines = {'h': np.column_stack((s, np.full_like(s, cy+eps))), 'v': np.column_stack((np.full_like(s, cx+eps), s))}
def fem(pts):
    e = finder(pts[:, 0], pts[:, 1]); Y = ref['Y'][e]; k = np.where(ref['phase'][e], av[3], 1.)
    return dict(dTdx=-Y[:, 1]/k, qx=Y[:, 1], syy=Y[:, 6])
def model(Pm, pts):
    xy = torch.as_tensor(pts, dtype=torch.float32)[None]
    with torch.no_grad(): y, yx, _ = mx.value_jac(Pm.all, xy)
    return dict(dTdx=yx[0, :, 0].numpy(), qx=y[0, :, 1].numpy(), syy=y[0, :, 6].numpy())
COL = {'Low': '#257de0', 'High': '#f47230', 'Proposed': '#f2a600'}
panels = [('h', 'dTdx', '(a) 수평선 위의 온도 기울기 ∂T/∂x', cx, 'x'), ('v', 'qx', '(b) 수직선 위의 열유속 q_x', cy, 'y'), ('h', 'syy', '(c) 수평선 위의 응력 σ_yy', cx, 'x')]
fig, axs = plt.subplots(2, 3, figsize=(11.5, 6.0), layout='constrained')
for j, (ln, key, title, c0, lab) in enumerate(panels):
    F = fem(lines[ln])[key]; M = {m: model(Pm, lines[ln])[key] for m, Pm in P.items()}
    for i in (0, 1):
        ax = axs[i, j]; sel = np.ones_like(s, bool) if i == 0 else np.abs(s-(c0+R)) < .09
        ax.plot(s[sel], F[sel], color='#191919', lw=2.2, label='FEM (기준)', zorder=5)
        for m in P: ax.plot(s[sel], M[m][sel], color=COL[m], lw=1.6, label=m, zorder=6 if m == 'Proposed' else 4)
        for xi in (c0-R, c0+R):
            if s[sel].min() < xi < s[sel].max(): ax.axvline(xi, color='#888888', lw=.8, ls=':')
        lo, hi = F[sel].min(), F[sel].max(); pad = .35*(hi-lo)+1e-6; ax.set_ylim(lo-pad, hi+pad)
        ax.set_title(title if i == 0 else '계면 하나를 확대', fontsize=9, loc='left', color='#191919'); ax.set_xlabel(f'위치 {lab}', fontsize=8, color='#666666')
        for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
        ax.tick_params(colors='#666666', labelsize=8); ax.grid(color='#e6e6e6', lw=.6); ax.set_axisbelow(True)
axs[0, 0].legend(frameon=False, fontsize=8)
fig.suptitle(f'{group} 사례 {idx}: 중심 ({cx:.3f}, {cy:.3f}), 반지름 {R:.3f}, k비 {av[3]:.2f}, E비 {av[4]:.2f}   (점선은 계면의 위치)', fontsize=9.5, x=.01, ha='left', color='#191919')
fig.savefig(out, dpi=170); print('saved', out, '| proposed coefficients (thermal):', [round(v, 4) for v in P['Proposed'].c_th[0].tolist()])
