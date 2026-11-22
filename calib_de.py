"""Classical inverse calibration: Differential Evolution around the Preissmann model
(dx = 500 m, different from the 250 m 'truth' grid to avoid the inverse crime)."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np, time, pickle, sys
from scipy.optimize import differential_evolution
from scipy.signal import savgol_filter
import canal as C
from simulator import Pool
d = dict(np.load('data/twin_A.npz')); ts = d['ts']
sm = lambda y: savgol_filter(y, 13, 2)
def series(y): yy = sm(y); return lambda t: np.interp(t, ts, yy)
gate_true = None
# gate opening is an operator log (known); use the scenario schedule
from scenarios import forcing
_, _, _, _, gate = forcing('A')
F = (ts[-1], series(d['Q0_obs']), {k: series(d['out_obs_' + k]) for k in C.OUTLETS}, series(d['pumps_obs']), gate)
p = Pool(dx=500.0); neval = [0]; t0 = time.time()
def obj(th, dt=600.0):
    n1, n2, k, beta = th
    try:
        tt, H, Q = p.run(F, (n1, n2, k / 86400, beta), dt=dt, save_every=600.0)
    except Exception:
        return 1e6
    hg = np.array([np.interp(d['gauges'], p.x, h) for h in H])
    J = np.mean(((hg - d['h_obs']) / 0.01) ** 2) + np.mean(((Q[:, -1] - d['QL_obs']) / 1.2) ** 2)
    neval[0] += 1
    return J
if __name__ == '__main__':
    bounds = [(0.015, 0.040), (0.015, 0.040), (0.0, 1.0), (-1.0, 3.0)]
    hist = []
    def cb(xk, convergence=None):
        hist.append((neval[0], time.time() - t0, *xk, obj(xk))); print(hist[-1], flush=True)
    r = differential_evolution(obj, bounds, popsize=10, maxiter=25, tol=1e-8, seed=1, polish=False, callback=cb, init='sobol')
    print('DE result', r.x, r.fun, 'evals', neval[0], 'time', time.time() - t0)
    pickle.dump(dict(x=r.x, fun=r.fun, nev=neval[0], time=time.time() - t0, hist=hist), open('data/de_A.pkl', 'wb'))
