"""Figures of the progress report: fig1 (1D illustration, not model output), fig2 (1D SVD), fig3 (schematic), fig4 (results from results/full_L0/per_case.csv). Run from the mixed_thermoelastic_R3 folder."""
import csv, json, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, Rectangle
import glob
for f in glob.glob('/usr/share/fonts/**/NotoSansCJK-*.ttc', recursive=True): fm.fontManager.addfont(f)
plt.rcParams.update({'font.family': ['Noto Sans CJK KR', 'Malgun Gothic', 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9})
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
def style(ax):
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'): ax.spines[s].set_color('#c8c8c8')
    ax.tick_params(colors=INK2, labelsize=8); ax.grid(color=GRID, lw=.6); ax.set_axisbelow(True)

# ---------------- Fig 1: 1D rod, kink and cosine approximation of the gradient
s, k1, k2 = .4, 1., 10.; x = np.linspace(0, 1, 4001); J = 1/(s/k1+(1-s)/k2)
u = np.where(x < s, 1-J*x/k1, 1-J*s/k1-J*(x-s)/k2); du = np.where(x < s, -J/k1, -J/k2)
def cosproj(K):
    out = np.zeros_like(x)
    for n in range(K):
        phi = np.ones_like(x) if n == 0 else np.sqrt(2)*np.cos(n*np.pi*x)
        out += np.trapezoid(du*phi, x)*phi
    return out
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.0), layout='constrained')
ax[0].axvspan(0, s, color='#eef5fe'); ax[0].axvspan(s, 1, color='#fdf1e7')
ax[0].plot(x, u, color=INK, lw=2); ax[0].axvline(s, color=INK2, lw=.8, ls=':')
ax[0].text(.2, .12, '재료 1 (k = 1)', ha='center', color=INK2, fontsize=8); ax[0].text(.7, .12, '재료 2 (k = 10)', ha='center', color=INK2, fontsize=8)
ax[0].annotate('계면에서 꺾입니다', (s, u[np.argmin(abs(x-s))]), xytext=(.52, .55), fontsize=8, color=INK, arrowprops=dict(arrowstyle='-', color=INK2, lw=.8))
ax[0].set_title('(a) 온도: 이어져 있지만 꺾입니다', loc='left', fontsize=9, color=INK); ax[0].set_xlabel('위치 x', fontsize=8, color=INK2); ax[0].set_ylabel('온도', fontsize=8, color=INK2); style(ax[0])
ax[1].plot(x, du, color=INK, lw=2, label='정확한 기울기'); ax[1].plot(x, cosproj(6), color=BLUE, lw=1.6, label='cosine 6개의 합'); ax[1].plot(x, cosproj(12), color=ORANGE, lw=1.6, label='cosine 12개의 합')
ax[1].axvline(s, color=INK2, lw=.8, ls=':'); ax[1].set_title('(b) 기울기: 계면에서 끊어집니다', loc='left', fontsize=9, color=INK)
ax[1].set_xlabel('위치 x', fontsize=8, color=INK2); ax[1].set_ylabel('온도의 기울기', fontsize=8, color=INK2); ax[1].legend(frameon=False, fontsize=8, loc='lower right'); style(ax[1])
fig.savefig('fig1_rod.png', dpi=200); plt.close(fig)

# ---------------- Fig 2: SVD of the 1D interface family
N, M = 4096, 2400; y = (np.arange(N)+.5)/N
def sol(sv, pts):
    C = (sv*sv/(2*k1)+(1-sv*sv)/(2*k2))/(sv/k1+(1-sv)/k2)
    uu = np.where(pts < sv, (C*pts-pts**2/2)/k1, (C*sv-sv*sv/2)/k1+(C*(pts-sv)-(pts**2-sv*sv)/2)/k2)
    return uu, (C-pts)/np.where(pts < sv, k1, k2)
U, DU, DUr = [], [], []
for sv in np.linspace(.25, .75, M):
    a, b = sol(sv, y); U.append(a); DU.append(b)
    yy = np.where(y < .5, 2*sv*y, sv+(1-sv)*(2*y-1)); DUr.append(sol(sv, yy)[1])
def tail(A):
    sg = np.linalg.svd(np.array(A).T, compute_uv=False); return np.sqrt(np.cumsum(sg[::-1]**2)[::-1])/np.sqrt((sg**2).sum())
tu, tdu, tr = tail(U), tail(DU), tail(DUr)
nums = dict(u6=float(tu[6]), u12=float(tu[12]), u100=float(tu[100]), r2=float(tr[2]), r3=float(tr[3]), u_p1=int(np.argmax(tu < .01)), du6=float(tdu[6]), du12=float(tdu[12]), du100=float(tdu[100]), dur_p1=int(np.argmax(tr < .01)), snapshots=M)
p = np.arange(1, 400)
fig, ax = plt.subplots(figsize=(5.6, 3.3), layout='constrained')
ax.loglog(p, 100*tdu[p], color=ORANGE, lw=2, label='기울기 (고정 좌표)'); ax.loglog(p, 100*tu[p], color=BLUE, lw=2, label='온도 (고정 좌표)')
pr = np.arange(1, 4); ax.loglog(pr, 100*np.maximum(tr[pr], 1e-9), color=AQUA, lw=2, marker='o', ms=5, label='기울기 (계면을 고정한 좌표)')
ax.axhline(1, color=INK2, lw=.8, ls=':'); ax.text(260, 1.12, '1% 기준', fontsize=8, color=INK2, ha='right')
for q, off in ((6, (-6, 8)), (12, (6, 8))): ax.plot(q, 100*tdu[q], 'o', color=ORANGE, ms=5, mec='white'); ax.annotate(f'{q}개: {100*tdu[q]:.1f}%', (q, 100*tdu[q]), xytext=off, textcoords='offset points', fontsize=8, color=INK, ha='right' if off[0] < 0 else 'left')
ax.set_ylim(1e-3, 150); ax.set_xlabel('사용한 basis의 수', fontsize=8, color=INK2); ax.set_ylabel('상대 오차 (%)', fontsize=8, color=INK2); ax.legend(frameon=False, fontsize=8, loc='lower left'); style(ax)
fig.savefig('fig2_svd.png', dpi=200); plt.close(fig)

# ---------------- Fig 3: schematic of base + interface band
fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.5), layout='constrained')
for a_, title in zip(ax, ('(a) base: 영역 전체의 매끄러운 해', '(b) 보정: 계면 주변 띠 안에서만 작용')):
    a_.add_patch(Rectangle((0, 0), 1, 1, fc='#f7f7f7', ec='#999999', lw=1)); a_.set_xlim(-.14, 1.14); a_.set_ylim(-.12, 1.1); a_.set_aspect('equal'); a_.axis('off')
    a_.set_title(title, fontsize=9, color=INK, loc='left')
    a_.text(-.03, .5, 'T = 1', rotation=90, va='center', ha='right', fontsize=8, color=INK2); a_.text(1.03, .5, 'T = 0', rotation=90, va='center', ha='left', fontsize=8, color=INK2)
    a_.text(.5, -.04, '단열', ha='center', va='top', fontsize=8, color=INK2); a_.text(.5, 1.03, '단열', ha='center', va='bottom', fontsize=8, color=INK2)
c, R, ell = (.55, .45), .2, .08
xx, yy = np.meshgrid(np.linspace(0, 1, 200), np.linspace(0, 1, 200)); ax[0].contourf(xx, yy, 1-xx, levels=20, cmap=matplotlib.colors.LinearSegmentedColormap.from_list('s', ['#eef5fe', '#6aabf1']), alpha=.9)
ax[0].add_patch(Circle(c, R, fc='none', ec=INK, lw=1.2, ls='--')); ax[0].text(c[0], c[1], '개재물', ha='center', va='center', fontsize=8, color=INK)
ax[0].text(.14, .86, '기지', fontsize=8, color=INK)
ax[1].add_patch(Circle(c, R+ell, fc='#fbe3b3', ec='none')); ax[1].add_patch(Circle(c, R-ell, fc='#f7f7f7', ec='none')); ax[1].add_patch(Circle(c, R, fc='none', ec=INK, lw=1.4))
th = np.deg2rad(40); n = np.array([np.cos(th), np.sin(th)]); foot = np.array(c)+R*n; pt = foot+.055*n
ax[1].plot([c[0], pt[0]], [c[1], pt[1]], color=INK2, lw=.8); ax[1].plot(*pt, 'o', color=INK, ms=4)
ax[1].annotate('점 x', pt, xytext=(pt[0]+.05, pt[1]+.07), fontsize=8, color=INK, arrowprops=dict(arrowstyle='-', color=INK2, lw=.6))
ax[1].annotate('d: 계면까지의 거리', (foot+.028*n), xytext=(.5, .93), fontsize=8, color=INK, arrowprops=dict(arrowstyle='-', color=INK2, lw=.6))
arc = np.linspace(0, th, 30); ax[1].plot(c[0]+.07*np.cos(arc), c[1]+.07*np.sin(arc), color=INK2, lw=.8); ax[1].plot([c[0], c[0]+.12], [c[1], c[1]], color=INK2, lw=.6); ax[1].text(c[0]+.085, c[1]+.022, 'θ', fontsize=9, color=INK)
ax[1].annotate('띠의 폭은 ℓ이고,\n띠 밖에서 보정은 0입니다', (c[0]-(R+ell*.6), c[1]-.02), xytext=(.02, .1), fontsize=8, color=INK, arrowprops=dict(arrowstyle='-', color=INK2, lw=.6))
fig.savefig('fig3_method.png', dpi=200); plt.close(fig)

# ---------------- Fig 4: key results (level 0 run)
rows = list(csv.DictReader(open('results/full_L0/per_case.csv')))
models = [('low', 'Low', BLUE), ('high', 'High', ORANGE), ('proposed', 'Proposed', YELLOW)]
panels = [('ID', 'near_q', 'ID: 계면 근방 열유속 오차'), ('ID', 'near_s', 'ID: 계면 근방 응력 오차'), ('OOD15', 'near_q', 'OOD15: 계면 근방 열유속 오차'), ('OOD15', 'near_s', 'OOD15: 계면 근방 응력 오차')]
fig, axs = plt.subplots(1, 4, figsize=(9.6, 3.1), layout='constrained')
for ax, (g, key, title) in zip(axs, panels):
    for i, (m, lab, col) in enumerate(models):
        v = 100*np.array([float(r[key]) for r in rows if r['group'] == g and r['model'] == m]); jit = (np.arange(len(v))-(len(v)-1)/2)*.06
        ax.scatter(i+jit, v, s=22, color=col, edgecolor='white', linewidth=.7, zorder=3); ax.hlines(v.mean(), i-.3, i+.3, color=INK, lw=2, zorder=4)
        ax.annotate(f'{v.mean():.1f}', (i, 1.0), xycoords=ax.get_xaxis_transform(), xytext=(0, 2), textcoords='offset points', ha='center', fontsize=8, color=INK)
    ax.set_xticks(range(3), [m[1] for m in models]); ax.set_xlim(-.6, 2.6); ax.set_ylim(0, None); ax.set_title(title, fontsize=8.5, color=INK, loc='left', pad=14); style(ax); ax.grid(axis='x', visible=False)
axs[0].set_ylabel('FEM 대비 상대 오차 (%)', fontsize=8, color=INK2)
fig.savefig('fig4_results.png', dpi=200); plt.close(fig)
json.dump(nums, open('nums.json', 'w')); print(nums)
