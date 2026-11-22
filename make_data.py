"""Twin experiment: 'true' canal (dx=250 m) -> synthetic sensor records with noise."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np, canal as C
from simulator import Pool
from scenarios import forcing
TRUE = dict(n1=0.025, n2=0.030, k=0.25/86400, beta=0.8)
GAUGES = np.array([0.0, 20000.0, 40000.0, 60000.0, C.L])
rng = np.random.default_rng(2026)
p = Pool(dx=250.0)
for scen in ('A', 'B'):
    ts, H, Q = p.run(scen, tuple(TRUE.values()), dt=150.0)
    T, Q0, outs, pumps, gate = forcing(scen)
    hg = np.array([np.interp(GAUGES, p.x, h) for h in H])
    qL = Q[:, -1]
    rec = dict(ts=ts, x=p.x, H=H, Q=Q, gauges=GAUGES,
               h_obs=hg + rng.normal(0, 0.01, hg.shape),
               Q0_obs=Q0(ts) * (1 + rng.normal(0, 0.02, ts.size)),
               QL_obs=qL * (1 + rng.normal(0, 0.02, ts.size)),
               pumps_obs=pumps(ts) * (1 + rng.normal(0, 0.05, ts.size)),
               Q0_true=Q0(ts), QL_true=qL, pumps_true=pumps(ts))
    for k, f in outs.items():
        rec['out_true_' + k] = f(ts); rec['out_obs_' + k] = f(ts) * (1 + rng.normal(0, 0.05, ts.size))
    seep = np.array([np.sum(C.seepage(0.5*(h[1:]+h[:-1]), p.bm, p.mm, TRUE['k'], TRUE['beta']))*p.dx for h in H])
    rec['seep_true'] = seep
    np.savez(f'data/twin_{scen}.npz', **rec)
    print(scen, 'h range at gauges', hg.min(0).round(2), hg.max(0).round(2), 'seep', seep.min().round(2), seep.max().round(2))
