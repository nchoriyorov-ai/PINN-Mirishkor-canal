"""Twin data for the designed drawdown test C (Q0 90 -> 30 m3/s, check level lowered ~2.5 m)."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import sys; sys.argv = ['x', '2.5', '30']
import numpy as np, canal as C
import design_test as D
TRUE = dict(n1=0.025, n2=0.030, k=0.25/86400, beta=0.8)
rng = np.random.default_rng(2027)
p = D.PoolC(dx=250.0)
ts, H, Q = p.run(D.FC, tuple(TRUE.values()), dt=150.0)
T, Q0, outs, pumps, gate = D.FC
G = D.GAUGES
hg = np.array([np.interp(G, p.x, h) for h in H]); qL = Q[:, -1]
rec = dict(ts=ts, x=p.x, H=H, Q=Q, gauges=G, h_obs=hg + rng.normal(0, 0.01, hg.shape),
           Q0_obs=Q0(ts) * (1 + rng.normal(0, 0.02, ts.size)), QL_obs=qL + np.maximum(qL, 10) * rng.normal(0, 0.02, ts.size),
           pumps_obs=pumps(ts) * (1 + rng.normal(0, 0.05, ts.size)), Q0_true=Q0(ts), QL_true=qL, pumps_true=pumps(ts))
for k, f in outs.items():
    rec['out_true_' + k] = f(ts); rec['out_obs_' + k] = f(ts) * (1 + rng.normal(0, 0.05, ts.size))
rec['seep_true'] = np.array([np.sum(C.seepage(0.5*(h[1:]+h[:-1]), p.bm, p.mm, TRUE['k'], TRUE['beta']))*p.dx for h in H])
np.savez('data/twin_C.npz', **rec)
print('gauge depth range', hg.min(0).round(2), hg.max(0).round(2), 'seep', rec['seep_true'].min().round(2), rec['seep_true'].max().round(2))
