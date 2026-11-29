"""P4-P5: seepage of pool 1 under the recorded monthly operation of the Mirishkor main canal,
2017-2022 (head-regulator volumes, Mirishkor ISA records), for three operating assumptions,
the equifinal seepage laws and the identified parameter sets.  -> ../data/annual.pkl"""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np, pickle, calendar
import canal as C
from steady import W_OUT, OUT_REF, PUMP_REF, Q_REF

P = pickle.load(open('data/process.pkl', 'rb'))
QG = P['QGRID']
MONTHLY = {  # head-regulator volumes of the Mirishkor main canal, million m3 (Jan..Dec); '-' -> 0
    2017: [0, 8.6, 208.33, 208.01, 128.48, 151.76, 176.77, 127.18, 7.48, 81.02, 78.17, 0],
    2018: [0, 0, 130.91, 160.19, 92.64, 96.32, 209.77, 127.02, 37.78, 44.79, 72.59, 7.09],
    2019: [0, 0, 155.92, 81.61, 145.89, 140.9, 220.31, 159.26, 22.81, 41.58, 82.56, 26.97],
    2020: [0, 0, 148.83, 159.65, 61.17, 137.92, 228.33, 129.24, 7.34, 65.45, 111.43, 0],
    2021: [0, 68.1, 131.13, 121.6, 41.47, 97.91, 171.42, 114.05, 0, 62.13, 63.79, 0],
    2022: [0, 7.95, 151.4, 91.5, 41.4, 112.91, 203.73, 73.7, 0, 66.87, 0, 0]}
TOTALS = {2017: 1175.8, 2018: 979.1, 2019: 1077.79, 2020: 1049.36, 2021: 871.6, 2022: 749.46}
for y, v in MONTHLY.items():
    assert abs(sum(v) - TOTALS[y]) < 0.02, (y, sum(v))


def curve(mode, p, hs):
    S = np.array([r[4] for r in P['grid'] if r[0] == mode and r[2] == tuple(p) and r[3] == hs])
    Q = np.array([r[1] for r in P['grid'] if r[0] == mode and r[2] == tuple(p) and r[3] == hs])
    o = np.argsort(Q); return Q[o], S[o]


def S_of_Q(Q0, mode, p, hs):
    Qc, Sc = curve(mode, p, hs)
    Q0 = np.asarray(Q0, float)
    if mode == 'level':
        # below the grid the gate is closed and S = (1 - W_OUT) Q0 exactly (checked at Q0 = 10)
        return np.where(Q0 < Qc[0], (1 - W_OUT) * Q0, np.interp(Q0, Qc, Sc))
    return np.where(Q0 < Qc[0], Sc[0] * Q0 / Qc[0], np.interp(Q0, Qc, Sc))


def kostyakov_S(Q0, A=1.9, m=0.4, dx=250.0):
    """Kostyakov loss sigma = A Q^-m (% per km) applied along the pool with the outlet pattern"""
    x = np.arange(0, C.L + dx, dx); Q = Q0; S = 0.0
    for xi in x[:-1]:
        ql = Q0 / Q_REF * (sum(v * C.kernel(xi + dx / 2, C.OUTLETS[k]) for k, v in OUT_REF.items())
                          + PUMP_REF * C.pump_density(np.array([xi + dx / 2]))[0])
        qf = A * max(Q, 1e-3) ** (-m) / 100 * Q / 1000.0
        Q -= (ql + qf) * dx; S += qf * dx
        if Q <= 0: break
    return S


def monthly(mode, p, hs, pulsed=False, Q_op=70.0):
    rows = []
    for y, vols in MONTHLY.items():
        for mth, V in enumerate(vols, 1):
            days = calendar.monthrange(y, mth)[1]; sec = days * 86400.0
            Qbar = V * 1e6 / sec
            if Qbar <= 0: rows.append((y, mth, 0.0, 0.0, 0.0)); continue
            if pulsed and Qbar < Q_op:
                f = Qbar / Q_op; Vs = f * float(S_of_Q(Q_op, mode, p, hs)) * sec
            else:
                Vs = float(S_of_Q(Qbar, mode, p, hs)) * sec
            rows.append((y, mth, Qbar, V, Vs / 1e6))
    return np.array(rows)


if __name__ == '__main__':
    TRUE = (0.025, 0.030, 0.25, 0.8)
    out = {'monthly_input': MONTHLY}
    cases = {'level 5.0': ('level', TRUE, 5.0, False), 'level 4.5': ('level', TRUE, 4.5, False),
             'level 5.5': ('level', TRUE, 5.5, False), 'free flow': ('free', TRUE, None, False),
             'pulsed 70, level 5.0': ('level', TRUE, 5.0, True)}
    res = {}
    for nm, (mode, p, hs, pul) in cases.items():
        r = monthly(mode, p, hs, pul); res[nm] = r
    out['cases'] = res
    # Kostyakov monthly
    kq = np.array([0, 2, 5, 10, 20, 30, 40, 60, 80, 100, 120, 140.]); ks = np.array([kostyakov_S(q) if q > 0 else 0 for q in kq])
    out['kost_curve'] = (kq, ks)
    rK = res['level 5.0'].copy(); rK[:, 4] = [np.interp(q, kq, ks) * calendar.monthrange(int(y), int(m))[1] * 86400 / 1e6
                                           for y, m, q in rK[:, :3]]
    res['Kostyakov'] = rK
    print('Annual pool-1 seepage (million m3) and percent of head intake')
    print('%-24s' % 'case' + ''.join('%14d' % y for y in MONTHLY))
    for nm, r in res.items():
        s = ''
        for y in MONTHLY:
            sel = r[:, 0] == y; Vs = r[sel, 4].sum(); Vin = r[sel, 3].sum()
            s += '%8.1f (%3.0f%%)' % (Vs, 100 * Vs / Vin)
        print('%-24s' % nm + s)
    # equifinal family and identified sets: annual totals 2017-2022, level and free modes
    prop = {}
    for lab, p in list({'beta=%.1f' % b: v for b, v in P['family'].items()}.items()) + list(P['ident'].items()):
        for mode in ('level', 'free'):
            r = monthly(mode, p, 5.0 if mode == 'level' else None)
            prop[(lab, mode)] = r[:, 4].sum() / 6
    out['prop'] = prop
    base = {m: prop[('beta=0.8', m)] for m in ('level', 'free')}
    print('\nmean annual seepage 2017-2022 (Mm3/yr) and deviation from truth')
    for (lab, mode), v in prop.items():
        print('%-26s %-6s %7.1f  %+6.1f%%' % (lab, mode, v, 100 * (v / base[mode] - 1)))
    pickle.dump(out, open('data/annual.pkl', 'wb'))
