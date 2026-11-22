import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np, pickle, sys
import canal as C
from pinn import PINN
def evaluate(name, data='twin_A', **kw):
    r = pickle.load(open(f'data/run_{name}.pkl', 'rb'))
    d = dict(np.load(f'data/{data}.npz'))
    m = PINN(d, n_col=100, **kw); m.set_vec(r['vec'])
    x = d['x']; ts = d['ts']
    hp, Qp = m.predict(x, ts)
    H, Q = d['H'], d['Q']
    rmse_h = np.sqrt(np.mean((hp - H) ** 2)); rmse_Q = np.sqrt(np.mean((Qp - Q) ** 2))
    nse_h = 1 - np.sum((hp - H) ** 2) / np.sum((H - H.mean()) ** 2)
    # interior error away from gauges
    mask = np.ones_like(x, bool)
    for gx in d['gauges']: mask &= np.abs(x - gx) > 5000
    rmse_h_int = np.sqrt(np.mean((hp[:, mask] - H[:, mask]) ** 2))
    p = r['params']
    b, mm = C.geom(0.5 * (x[1:] + x[:-1]))[:2]; dx = x[1] - x[0]
    seep_true = d['seep_true']
    seep_id = np.array([np.sum(C.seepage(0.5 * (h[1:] + h[:-1]), b, mm, p['k'] / 86400, p['beta'])) * dx for h in H]) if p['k'] > 0 else np.zeros_like(seep_true)
    return dict(p=p, rmse_h=rmse_h, rmse_Q=rmse_Q, nse_h=nse_h, rmse_h_int=rmse_h_int, seep_true=seep_true, seep_id=seep_id,
                hp=hp, Qp=Qp, hist=r['hist'],
                seep_err=np.mean(np.abs(seep_id - seep_true) / seep_true))
if __name__ == '__main__':
    e = evaluate(sys.argv[1], **({'seepage': False} if sys.argv[1] == 'noseep' else {}))
    print({k: (v if not isinstance(v, np.ndarray) else None) for k, v in e.items() if k not in ('hist',)})
    print('seep true range', e['seep_true'].min(), e['seep_true'].max(), 'id range', e['seep_id'].min(), e['seep_id'].max())
