import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import pickle, numpy as np
from validate_B import predictB
de = pickle.load(open('data/de_A.pkl', 'rb'))['x']
g3 = pickle.load(open('data/run_g3.pkl', 'rb'))['params']
out = {}
for k, par in {'DE': tuple(de), 'PINN-g3': (g3['n1'], g3['n2'], g3['k'], g3['beta']),
               'PINN, beta fixed 0 (k only)': None}.items():
    if par is None: continue
    out[k] = predictB(par); out[k]['par'] = par
    print(f"{k:28s} rmse {out[k]['rmse']*100:.2f} cm  max {out[k]['maxabs']*100:.2f} cm  NSE {out[k]['nse']:.4f}  rmseQL {out[k]['rmseQL']:.2f}", flush=True)
pickle.dump(out, open('data/validB_more.pkl', 'wb'))
