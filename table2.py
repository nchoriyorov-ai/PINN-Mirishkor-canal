import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np, pickle, sys, os
from eval_run import evaluate
runs = [('main','twin_A',{}),('seed1','twin_A',{}),('seed2','twin_A',{}),('g3','twin_A',{'gauges_used':[0,2,4]}),
        ('exactF','twin_A_exactforcing',{}),('noisy','twin_A_noisy',{}),('noseep','twin_A',{'seepage':False})]
res = {}
for name, data, kw in runs:
    if not os.path.exists(f'data/run_{name}.pkl'): continue
    e = evaluate(name, data=data, **kw)
    p = e['p']
    res[name] = dict(n1=p['n1'], n2=p['n2'], k=p['k'], beta=p['beta'], rmse_h=e['rmse_h'], nse=e['nse_h'], rmse_Q=e['rmse_Q'],
                     seep_err=e['seep_err'], seep_mean_true=e['seep_true'].mean(), seep_mean_id=e['seep_id'].mean())
    r = res[name]
    print(f"{name:7s} n1 {r['n1']:.5f} ({(r['n1']/0.025-1)*100:+.2f}%) n2 {r['n2']:.5f} ({(r['n2']/0.03-1)*100:+.2f}%) k {r['k']:.4f} ({(r['k']/0.25-1)*100:+.1f}%) beta {r['beta']:.2f} | rmse_h {r['rmse_h']*100:.2f} cm NSE {r['nse']:.5f} rmseQ {r['rmse_Q']:.2f} | seep err {r['seep_err']*100:.1f}% mean {r['seep_mean_id']:.2f} vs {r['seep_mean_true']:.2f}")
pickle.dump(res, open('data/table2.pkl', 'wb'))
