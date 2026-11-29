"""P6: storage-seepage partition during the decade switches of scenario A (reference model)."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np, pickle, canal as C
from scenarios import forcing
d = dict(np.load('data/twin_A.npz'))
x, H, Q, ts = d['x'], d['H'], d['Q'], d['ts']
b, m = C.geom(x)[:2]
V = np.array([np.trapezoid(C.area(h, b, m), x) for h in H])
Wtop = np.array([np.trapezoid(C.top(h, b, m), x) for h in H])
S = d['seep_true']
T, Q0f, outs, pumps, gate = forcing('A')
W = sum(f(ts) for f in outs.values()) + pumps(ts)
QL = Q[:, -1]
dV = np.gradient(V, ts)
res = Q0f(ts) - W - QL - S - dV
print('storage %.1f-%.1f Mm3, water-surface area %.2f-%.2f km2' % (V.min()/1e6, V.max()/1e6, Wtop.min()/1e6, Wtop.max()/1e6))
print('balance residual max %.3f m3/s' % np.abs(res).max())
h = ts / 3600
def window(a, b):
    s = (h >= a) & (h <= b)
    return s
for name, a, bnd in (('drop 110->70', 6, 36), ('rise 70->130', 36, 72)):
    s = window(a, bnd)
    dVt = V[s][-1] - V[s][0]
    Sc = np.trapezoid(S[s], ts[s]); inflow = np.trapezoid(Q0f(ts[s]), ts[s])
    print(name, 'dV %.2f Mm3, cumulative seepage %.2f Mm3, inflow %.2f Mm3, seepage %.2f->%.2f' % (dVt/1e6, Sc/1e6, inflow/1e6, S[s][0], S[s][-1]))
# elasticity of seepage to head discharge between the quasi-steady ends of each phase
i6, i36, i72 = [np.argmin(abs(h - t)) for t in (6, 36, 72)]
for a, bb in ((i6, i36), (i36, i72)):
    e = (np.log(S[bb]) - np.log(S[a])) / (np.log(Q0f(ts[bb])) - np.log(Q0f(ts[a])))
    print('elasticity dlnS/dlnQ0 = %.3f  (S %.2f -> %.2f, Q0 %.0f -> %.0f)' % (e, S[a], S[bb], Q0f(ts[a]), Q0f(ts[bb])))
# response time: 63% of the seepage change after the switch
for t0, a, bb in ((6, i6, i36), (36, i36, i72)):
    Sx = S[a:bb + 1]; tt = h[a:bb + 1]; tgt = Sx[0] + 0.63 * (Sx[-1] - Sx[0])
    k = np.argmax((Sx - tgt) * np.sign(Sx[-1] - Sx[0]) >= 0)
    print('switch at %d h: 63%% seepage response after %.1f h' % (t0, tt[k] - t0))
pickle.dump(dict(ts=ts, V=V, S=S, W=W, QL=QL, Q0=Q0f(ts), A_ws=Wtop), open('data/transient.pkl', 'wb'))
