"""Process analyses added in the revision (Hydrological Processes, HYP-26-01362):
P1  seepage and loss fraction versus head discharge under three hydraulic controls
P2  spatial distribution of seepage along the pool
P3  equifinal seepage laws (k_f, beta) and their extrapolation
P4  seasonal and annual seepage under the recorded 2017-2022 operation
P5  propagation of the identified parameter sets to annual seepage
Results -> ../data/process.pkl"""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np, pickle, calendar
from multiprocessing import Pool as MP
import canal as C
from steady import solve_level, profile, W_OUT

DAY = 86400.0
TRUE = (0.025, 0.030, 0.25, 0.8)              # n1, n2, k (m/day), beta
H_SET = 5.0                                    # reference check level (depth at PK 793+35), m


def normal_depth(Q, x=C.L, n=0.030):
    b, m = C.geom(np.array([x]))[:2]; b, m = b[0], m[0]
    h = 3.0
    for _ in range(60):
        A = C.area(h, b, m); P = C.perim(h, b, m)
        f = A * (A / P) ** (2 / 3) * np.sqrt(C.J) / n - Q
        h2 = h + 1e-4; A2 = C.area(h2, b, m); P2 = C.perim(h2, b, m)
        f2 = A2 * (A2 / P2) ** (2 / 3) * np.sqrt(C.J) / n - Q
        h -= f / ((f2 - f) / 1e-4); h = max(h, 0.05)
    return h


def solve_free(Q0, par, dx=250.0):
    """no check structure: normal depth at x = L for the outflow QL"""
    QL = 0.55 * Q0
    for _ in range(40):
        x, H, QQ, qf = profile(QL, normal_depth(QL, n=par[1]), Q0, par, dx)
        r = QQ[0] - Q0
        if abs(r) < 1e-6: break
        x2, H2, QQ2, _ = profile(QL + 1e-3, normal_depth(QL + 1e-3, n=par[1]), Q0, par, dx)
        QL -= r / ((QQ2[0] - QQ[0]) / 1e-3); QL = max(QL, 0.05)
    return dict(x=x, h=H, Q=QQ, qf=qf, QL=QL, S=np.trapezoid(qf, x), h0=H[0], hL=H[-1])


def solve_level_closed(Q0, h_set, par, dx=250.0):
    """level control; if the inflow cannot sustain h_set the gate closes (QL = 0) and the
    pool level settles where withdrawals + seepage balance the inflow"""
    s = solve_level(Q0, h_set, par, dx)
    if s['QL'] >= 0: s['closed'] = False; return s
    lo, hi = 0.3, h_set
    for _ in range(50):
        hm = 0.5 * (lo + hi)
        x, H, QQ, qf = profile(0.0, hm, Q0, par, dx)
        if QQ[0] > Q0: hi = hm
        else: lo = hm
    x, H, QQ, qf = profile(0.0, 0.5 * (lo + hi), Q0, par, dx)
    return dict(x=x, h=H, Q=QQ, qf=qf, QL=0.0, S=np.trapezoid(qf, x), h0=H[0], hL=H[-1], closed=True)


def kpar(p):  # parameters with k in m/s for the solver
    return (p[0], p[1], p[2] / DAY, p[3])


def job(args):
    mode, Q0, p, hs = args
    pk = kpar(p)
    if mode == 'level': s = solve_level_closed(Q0, hs, pk)
    else: s = solve_free(Q0, pk)
    return (mode, Q0, tuple(p), hs, s['S'], s['h0'], s['hL'], s['QL'],
            float(np.trapezoid(C.top(s['h'], *C.geom(s['x'])[:2]), s['x'])),
            s['qf'] if Q0 in (40.0, 110.0) else None, s['h'] if Q0 in (40.0, 110.0) else None, s['x'])


# ---------- equifinal seepage laws: same pool seepage at the reference state ----------
def k_for_beta(beta, S_target, hs=H_SET):
    lo, hi = 0.01, 2.0
    for _ in range(40):
        km = np.sqrt(lo * hi)
        S = solve_level(110.0, hs, kpar((0.025, 0.030, km, beta)))['S']
        lo, hi = (km, hi) if S < S_target else (lo, km)
    return np.sqrt(lo * hi)


if __name__ == '__main__':
    out = {}
    QGRID = np.array([10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140], float)
    S_ref = solve_level(110.0, H_SET, kpar(TRUE))['S']
    out['S_ref'] = S_ref
    print('reference seepage at Q0 = 110, h_set = 5.0 m:', S_ref)
    betas = [0.0, 0.4, 0.8, 1.2]
    fam = {b: (0.025, 0.030, (0.25 if b == 0.8 else k_for_beta(b, S_ref)), b) for b in betas}
    print('equifinal family:', {b: round(v[2], 4) for b, v in fam.items()})
    out['family'] = fam
    # identified parameter sets (Table 2 of the original submission)
    ident = {'PINN seed 0': (0.02506, 0.03000, 0.240, 0.27), 'PINN seed 1': (0.02506, 0.02995, 0.238, 0.18),
             'PINN seed 2': (0.02503, 0.02996, 0.240, 0.45), 'PINN 3 gauges': (0.02503, 0.03000, 0.244, 0.63),
             'PINN exact withdrawals': (0.02504, 0.03000, 0.243, 0.40), 'PINN noise 3 cm': (0.02502, 0.03000, 0.246, 0.65),
             'Differential evolution': (0.02505, 0.03011, 0.220, -0.87)}
    out['ident'] = ident
    jobs = []
    for b, p in fam.items():
        for Q0 in QGRID:
            for hs in (4.5, 5.0, 5.5): jobs.append(('level', Q0, p, hs))
            jobs.append(('free', Q0, p, None))
    for nm, p in ident.items():
        for Q0 in QGRID:
            jobs.append(('level', Q0, p, 5.0)); jobs.append(('free', Q0, p, None))
    with MP(2) as pool:
        res = pool.map(job, jobs, chunksize=4)
    out['grid'] = res; out['QGRID'] = QGRID
    pickle.dump(out, open('data/process.pkl', 'wb'))
    print('done', len(res))
