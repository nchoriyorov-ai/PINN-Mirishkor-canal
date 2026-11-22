import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np, sys, pickle, time
from pinn import PINN
name, wf, iters = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
extra = dict(arg.split('=') for arg in sys.argv[4:])
d = dict(np.load('data/' + extra.get('data', 'twin_A') + '.npz'))
kw = {}
if 'seep' in extra: kw['seepage'] = extra['seep'] == '1'
if 'gauges' in extra: kw['gauges_used'] = [int(c) for c in extra['gauges']]
if 'seed' in extra: kw['seed'] = int(extra['seed'])
if 'beta' in extra: kw['fixed_beta'] = float(extra['beta'])
m = PINN(d, n_col=int(extra.get('ncol', 4000)), **kw)
m.wf1 = m.wf2 = wf
m.adam(iters, lr=float(extra.get('lr', 1e-3)), lr_phys=float(extra.get('lrp', 5e-3)), decay=float(extra.get('decay', 0.9998)))
if extra.get('lbfgs', '0') != '0':
    r = m.lbfgs(maxiter=int(extra['lbfgs'])); print('lbfgs done', r.message)
print('FINAL', m.params(), m.loss(m.get_vec(), parts=True))
pickle.dump(dict(vec=m.get_vec(), hist=m.hist, params=m.params(), cfg=sys.argv), open(f'data/run_{name}.pkl', 'wb'))
