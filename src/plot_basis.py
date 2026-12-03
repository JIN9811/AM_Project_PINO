"""Show what the learned thermal basis functions look like (from saved weights).
python plot_basis.py RUN_DIR CASE_INDEX [out.png]
Top: temperature component of each basis function around the inclusion. Bottom: cut along the normal at theta=0."""
import sys, json, glob
from pathlib import Path
import numpy as np, torch, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
import interface_basis_pino as core, mixed_thermoelastic_pino as mx
for f in glob.glob('/usr/share/fonts/**/NotoSansCJK-*.ttc', recursive=True): fm.fontManager.addfont(f)
plt.rcParams.update({'font.family': ['Noto Sans CJK KR', 'Malgun Gothic', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9})
run = Path(sys.argv[1]); idx = int(sys.argv[2]); out = sys.argv[3] if len(sys.argv) > 3 else f'basis_{idx:03d}.png'
cfg = json.load(open(run/'metadata.json'))['config']; dev = torch.device('cpu')
tb = mx.ThermalBasis(cfg['rank'], cfg['basis_width'], cfg['level']); tb.load_state_dict(torch.load(run/'thermal_basis.pt', map_location=dev, weights_only=True)); tb.eval()
gen = torch.Generator(device=dev).manual_seed(cfg['seed']+100000); a = mx.sample_cases(cfg['test_cases'], dev, generator=gen)[idx:idx+1]
cx, cy, R = a[0, :3].tolist(); ell = float(core.geometry(a, a[:, None, :2]+torch.tensor([[[R, 0.]]]))[6][0, 0])
DIV = LinearSegmentedColormap.from_list('d', ['#0f4a96', '#6aabf1', '#efefef', '#f08e8e', '#b3262a'])
half = R+2.2*ell; g = torch.linspace(-half, half, 361); X, Y = torch.meshgrid(cx+g, cy+g, indexing='xy')
with torch.no_grad(): Psi = tb(a, torch.stack((X, Y), -1).reshape(1, -1, 2))[0].reshape(361, 361, cfg['rank'], 3).numpy()
r = cfg['rank']; fig, axs = plt.subplots(2, 4, figsize=(12, 6.2), layout='constrained'); th = np.linspace(0, 2*np.pi, 300)
for j in range(4):
    ax = axs[0, j]; v = Psi[:, :, j, 0]; m = np.abs(v).max()
    ax.pcolormesh(X.numpy(), Y.numpy(), v, cmap=DIV, vmin=-m, vmax=m, shading='auto', rasterized=True)
    ax.plot(cx+R*np.cos(th), cy+R*np.sin(th), color='#191919', lw=1.3)
    for rr in (R-ell, R+ell): ax.plot(cx+rr*np.cos(th), cy+rr*np.sin(th), color='#666666', lw=.8, ls='--')
    ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f'basis {j+1}의 온도 성분', fontsize=9, loc='left')
axs[0, 0].text(cx, cy, '개재물', ha='center', va='center', fontsize=8, color='#444444')
# cut along the normal at theta = 0
d = torch.linspace(-1.25*ell, 1.25*ell, 801); pts = torch.stack((cx+R+d, torch.full_like(d, cy)), -1)[None]
with torch.no_grad(): P = tb(a, pts)[0].numpy()        # [n, r, 3]; at theta=0: q_n = q_x, q_t = q_y
z = (d/ell).numpy(); w = np.clip(1-z**2, 0, None)**3; COL = ['#257de0', '#f47230', '#00b894', '#f2a600']
def style(ax, title):
    ax.axvline(0, color='#191919', lw=1); ax.axvspan(-1, 1, color='#fbe3b3', alpha=.35, lw=0); ax.set_title(title, fontsize=9, loc='left'); ax.set_xlabel('계면까지의 거리 d / ℓ   (음수는 개재물 안쪽)', fontsize=8, color='#666666')
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    ax.tick_params(colors='#666666', labelsize=8); ax.grid(color='#e6e6e6', lw=.6); ax.set_axisbelow(True)
axs[1, 0].plot(z, w, color='#191919', lw=2); style(axs[1, 0], '띠를 정하는 함수 w')
for k, (c, title) in enumerate(((0, '온도 성분: 이어지고 꺾임'), (1, '법선 열유속 성분: 이어짐'), (2, '접선 열유속 성분: 끊어짐'))):
    ax = axs[1, k+1]
    for j in range(4):
        v = P[:, j, c].copy()
        if c == 2: v[np.argmin(np.abs(z))] = np.nan      # do not draw a connecting segment across the jump
        ax.plot(z, v, color=COL[j], lw=1.7, label=f'basis {j+1}')
    style(ax, title)
axs[1, 1].legend(frameon=False, fontsize=8)
fig.suptitle(f'학습된 열 basis 4개 (level {cfg["level"]}).  위: 개재물 주변의 지도, 실선은 계면이고 점선 사이가 띠.  아래: 계면을 수직으로 가로지르는 단면, 색칠한 구간이 띠.', fontsize=9.5, x=.01, ha='left')
fig.savefig(out, dpi=170); print('saved', out, 'ell =', round(ell, 4), 'R =', round(R, 4))
