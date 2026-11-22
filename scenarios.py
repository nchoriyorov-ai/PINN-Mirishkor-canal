"""Operational scenarios (decade switch) for pool 1. Time in seconds."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np
H = 3600.0
def ramp(t, pts):
    tp, vp = zip(*pts); return np.interp(t, np.array(tp) * H, vp)

SCEN = {
 # calibration scenario A: decade switch 110 -> 70 -> 130 m3/s
 'A': dict(T=72*H,
   Q0=[(0,110),(6,110),(8,70),(36,70),(39,130),(72,130)],
   out={'Toyintiruvchi':[(0,15),(7,15),(9,9),(37,9),(40,17),(72,17)],
        'UR-10':[(0,12),(9,12),(11,6),(40,6),(42,14),(72,14)],
        'UR-1':[(0,1.2),(9,1.2),(11,0.8),(40,0.8),(42,1.5),(72,1.5)],
        'UR-2':[(0,3.5),(9,3.5),(11,2.0),(40,2.0),(42,4.0),(72,4.0)]},
   pumps=[(0,4.0),(10,4.0),(12,3.0),(41,3.0),(43,4.5),(72,4.5)],
   gate=[(0,2.53),(12,2.53),(12.5,1.55),(42,1.55),(42.5,3.11),(72,3.11)]),
 # validation scenario B: gradual drawdown 125 -> 90 -> 115 m3/s
 'B': dict(T=72*H,
   Q0=[(0,125),(10,125),(22,90),(48,90),(52,115),(72,115)],
   out={'Toyintiruvchi':[(0,16),(14,16),(24,11),(50,11),(54,14),(72,14)],
        'UR-10':[(0,14),(16,14),(26,8),(52,8),(56,11),(72,11)],
        'UR-1':[(0,1.5),(16,1.5),(26,1.0),(72,1.0)],
        'UR-2':[(0,4.0),(16,4.0),(26,2.5),(52,2.5),(56,3.5),(72,3.5)]},
   pumps=[(0,4.5),(18,4.5),(26,3.5),(54,3.5),(58,4.0),(72,4.0)],
   gate=[(0,2.95),(20,2.95),(27,2.0),(53,2.0),(56,2.6),(72,2.6)]),
}
def forcing(name):
    s = SCEN[name]
    Q0 = lambda t: ramp(t, s['Q0'])
    outs = {k: (lambda t, p=p: ramp(t, p)) for k, p in s['out'].items()}
    pumps = lambda t: ramp(t, s['pumps'])
    gate = lambda t: ramp(t, s['gate'])
    return s['T'], Q0, outs, pumps, gate
