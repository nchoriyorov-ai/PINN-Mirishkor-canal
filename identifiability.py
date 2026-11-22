"""Local identifiability: sensitivity Jacobian, Fisher information, Cramer-Rao bounds."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np, pickle
import canal as C
from simulator import Pool
d = dict(np.load('data/twin_A.npz'))
from scenarios import forcing
p = Pool(dx=500.0)
th0 = np.array([0.025, 0.030, 0.25, 0.8])         # k in m/day
def obs(th):
    ts, H, Q = p.run('A', (th[0], th[1], th[2] / 86400, th[3]), dt=300.0)
    hg = np.array([np.interp(d['gauges'], p.x, h) for h in H])
    return hg.ravel(), Q[:, -1]
rel = np.array([0.02, 0.02, 0.05, 0.1])            # perturbation (abs for beta)
step = np.array([th0[0]*rel[0], th0[1]*rel[1], th0[2]*rel[2], rel[3]])
Jh, JQ = [], []
for i in range(4):
    tp, tm = th0.copy(), th0.copy(); tp[i] += step[i]; tm[i] -= step[i]
    hp, qp = obs(tp); hm, qm = obs(tm)
    Jh.append((hp - hm) / (2 * step[i])); JQ.append((qp - qm) / (2 * step[i]))
Jh, JQ = np.array(Jh).T, np.array(JQ).T
out = {}
for name, (Js, sig) in {'h+Q': (np.vstack([Jh / 0.01, JQ / 1.2]), None), 'h only': (Jh / 0.01, None)}.items():
    F = Js.T @ Js
    cov = np.linalg.inv(F); sd = np.sqrt(np.diag(cov)); corr = cov / np.outer(sd, sd)
    ev = np.linalg.eigvalsh(F)
    out[name] = dict(F=F, sd=sd, corr=corr, cond=ev.max() / ev.min())
    print(name, 'CRLB sd', sd, 'rel', sd / th0, 'cond', ev.max() / ev.min()); print(np.round(corr, 3))
# scaled sensitivity (dimensionless): d(obs)/d(ln theta) RMS in cm and m3/s
sc = np.array([th0[0], th0[1], th0[2], 1.0])
print('RMS dh per 10% change (cm):', np.sqrt(np.mean((Jh * sc * 0.1) ** 2, 0)) * 100)
print('RMS dQL per 10% change (m3/s):', np.sqrt(np.mean((JQ * sc * 0.1) ** 2, 0)))
out['Jh'] = Jh; out['JQ'] = JQ
pickle.dump(out, open('data/identifiability.pkl', 'wb'))
