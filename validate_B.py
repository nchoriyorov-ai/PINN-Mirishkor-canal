import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np, pickle, sys, canal as C
from simulator import Pool
B = dict(np.load('data/twin_B.npz'))
p = Pool(dx=500.0)
def predictB(par):  # par = (n1,n2,k m/day,beta)
    ts, H, Q = p.run('B', (par[0], par[1], par[2] / 86400, par[3]), dt=300.0)
    Ht = np.array([np.interp(p.x, B['x'], h) for h in B['H']])
    err = H - Ht
    nse = 1 - np.sum(err ** 2) / np.sum((Ht - Ht.mean()) ** 2)
    hg = np.array([np.interp(B['gauges'], p.x, h) for h in H]); hgt = np.array([np.interp(B['gauges'], B['x'], h) for h in B['H']])
    return dict(rmse=np.sqrt(np.mean(err ** 2)), maxabs=np.abs(err).max(), nse=nse, rmseQL=np.sqrt(np.mean((Q[:, -1] - B['QL_true']) ** 2)),
                hg=hg, hgt=hgt, QL=Q[:, -1], ts=ts, gauge_rmse=np.sqrt(np.mean((hg - hgt) ** 2, 0)))
if __name__ == '__main__':
    out = {}
    cases = {'truth (coarse grid)': (0.025, 0.030, 0.25, 0.8), 'design n, no seepage': (0.0225, 0.0225, 0.0, 0.0),
             'design n, Kostyakov k': (0.0225, 0.0225, 0.5, 0.0)}
    for name in sys.argv[1:]:
        r = pickle.load(open(f'data/run_{name}.pkl', 'rb'))['params']
        cases['PINN-' + name] = (r['n1'], r['n2'], r['k'], r['beta'])
    for k, par in cases.items():
        out[k] = predictB(par); out[k]['par'] = par
        print(f"{k:28s} rmse {out[k]['rmse']*100:.2f} cm  max {out[k]['maxabs']*100:.1f} cm  NSE {out[k]['nse']:.4f}  rmseQL {out[k]['rmseQL']:.2f}", flush=True)
    pickle.dump(out, open('data/validB_' + '_'.join(sys.argv[1:]) + '.pkl', 'wb'))
