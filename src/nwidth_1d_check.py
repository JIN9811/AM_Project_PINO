"""Independent re-computation of the 1D interface n-width claim.
-(k u')' = 1 on (0,1), u(0)=u(1)=0, k=1 on [0,s), k=10 on (s,1], s in [0.25,0.75].
Snapshots over s -> SVD -> number of modes needed for 1% relative L2 error (over the whole family)."""
import numpy as np
k1, k2, M, N = 1., 10., 1200, 4096
y = (np.arange(N)+.5)/N
S = np.linspace(.25, .75, M)

def sol(s, pts):
    C = (s*s/(2*k1)+(1-s*s)/(2*k2))/(s/k1+(1-s)/k2)          # flux k u' = C - y
    left = (C*pts-pts**2/2)/k1
    right = (C*s-s*s/2)/k1+(C*(pts-s)-(pts**2-s*s)/2)/k2
    u = np.where(pts < s, left, right); du = (C-pts)/np.where(pts < s, k1, k2)
    return u, du, C-pts

def modes(A, tol=.01):
    sv = np.linalg.svd(A, compute_uv=False); tail = np.sqrt(np.cumsum(sv[::-1]**2)[::-1])/np.sqrt((sv**2).sum())
    p = int(np.argmax(np.r_[tail[1:], 0] < tol))+1               # smallest p with relative tail error < tol
    idx = np.arange(5, 200); slope = np.polyfit(np.log(idx+1), np.log(sv[idx]), 1)[0]
    return p, slope

U, DU, Q, Ur, DUr = [], [], [], [], []
xi = y
for s in S:
    u, du, q = sol(s, y); U.append(u); DU.append(du); Q.append(q)
    yy = np.where(xi < .5, 2*s*xi, s+(1-s)*(2*xi-1))            # piecewise-linear map: interface fixed at xi=1/2
    ur, dur, _ = sol(s, yy); Ur.append(ur); DUr.append(dur)
# sanity: residual of the analytic solution by finite differences away from the interface
s = S[400]; u, du, q = sol(s, y); h = 1/N
kk = np.where(y < s, k1, k2); lap = kk[1:-1]*(u[2:]-2*u[1:-1]+u[:-2])/h**2; ok = np.abs(y[1:-1]-s) > 3*h
print('check -(k u\'\')=1 away from interface: max |res-1| =', np.abs(-lap[ok]-1).max(), '| u(0),u(1) ~', sol(s, np.array([0., 1.]))[0])
for name, A in [('u (kink)', U), ("u' (jump)", DU), ("flux k u'", Q), ('u, registered', Ur), ("u', registered", DUr)]:
    p, sl = modes(np.array(A).T); print(f'{name:16s} modes for 1%: {p:5d}   singular-value slope (p=6..200): {sl:6.2f}')
