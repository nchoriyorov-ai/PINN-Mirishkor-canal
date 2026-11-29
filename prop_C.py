import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np, pickle, canal as C
from multiprocessing import Pool as MP
import process as PR, process_annual as PA
sets = {}
for nm in ('C_s0', 'C_s1'):
    p = pickle.load(open('data/run_%s.pkl' % nm, 'rb'))['params']
    sets[nm] = (float(p['n1']), float(p['n2']), float(p['k']), float(p['beta']))
print(sets)
jobs = [(m, Q, p, 5.0 if m == 'level' else None) for p in sets.values() for Q in PA.QG for m in ('level', 'free')]
with MP(2) as pool: res = pool.map(PR.job, jobs, chunksize=4)
PA.P['grid'] += res
base = {m: PA.monthly(m, (0.025, 0.03, 0.25, 0.8), 5.0 if m == 'level' else None)[:, 4].sum() / 6 for m in ('level', 'free')}
out = {}
for nm, p in sets.items():
    for m in ('level', 'free'):
        v = PA.monthly(m, p, 5.0 if m == 'level' else None)[:, 4].sum() / 6; out[(nm, m)] = v
        print(nm, m, '%.1f  %+.1f%%' % (v, 100 * (v / base[m] - 1)))
# seepage error over test C3 (true depths)
d = np.load('data/twin_C.npz'); x = d['x']; dx = x[1] - x[0]
b, mm = C.geom(0.5 * (x[1:] + x[:-1]))[:2]
for nm, p in sets.items():
    S = np.array([np.sum(C.seepage(0.5 * (h[1:] + h[:-1]), b, mm, p[2] / 86400, p[3])) * dx for h in d['H']])
    print(nm, 'mean abs seepage error over C3 %.2f%%' % (100 * np.mean(np.abs(S / d['seep_true'] - 1))))
pickle.dump(dict(sets=sets, prop=out), open('data/prop_C.pkl', 'wb'))
