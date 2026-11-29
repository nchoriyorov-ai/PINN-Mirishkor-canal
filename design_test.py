"""P7: can a designed drawdown test identify the depth exponent of the seepage law?
Scenario C: steady 90 m3/s; the downstream pool and the check level are lowered by ~2 m
over 12 h, held for 18 h and restored over 12 h (60 h in total). Fisher information and
Cramer-Rao bounds for C alone and for A + C, compared with A alone."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np, pickle, sys
import canal as C
from simulator import Pool
from scenarios import ramp

H = 3600.0
sc = 90.0 / 110.0
OUTA = {'Toyintiruvchi': 15, 'UR-10': 12, 'UR-1': 1.2, 'UR-2': 3.5}
DROP = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
QLOW = float(sys.argv[2]) if len(sys.argv) > 2 else 90.0
q_pts = [(0, 90.0), (6, 90.0), (18, QLOW), (36, QLOW), (48, 90.0), (60, 90.0)]
etad_pts = [(0, 4.6), (6, 4.6), (18, 4.6 - DROP), (36, 4.6 - DROP), (48, 4.6), (60, 4.6)]
gate_pts = [(0, 2.05), (6, 2.05), (18, 3.2), (36, 3.2), (48, 2.05), (60, 2.05)]
FC = (60 * H, (lambda t: ramp(t, q_pts)),
      {k: (lambda t, v=v: v / 110.0 * ramp(t, q_pts)) for k, v in OUTA.items()},
      (lambda t: 4.0 / 110.0 * ramp(t, q_pts)), (lambda t: ramp(t, gate_pts)))


class PoolC(Pool):
    def residual(self, U, Uo, t, to, F, par):
        self.eta_dn = C.Z_END + ramp(t, etad_pts)
        return super().residual(U, Uo, t, to, F, par)

    def run(self, scen, par, dt=300.0, eta_dn=None, spinup=20 * 86400.0, save_every=600.0):
        return super().run(scen, par, dt, eta_dn=C.Z_END + 4.6, spinup=spinup, save_every=save_every)


GAUGES = np.array([0.0, 20000.0, 40000.0, 60000.0, C.L])
p = PoolC(dx=500.0)
th0 = np.array([0.025, 0.030, 0.25, 0.8])


def obs(th):
    ts, Hh, Q = p.run(FC, (th[0], th[1], th[2] / 86400, th[3]), dt=300.0)
    hg = np.array([np.interp(GAUGES, p.x, h) for h in Hh])
    return hg, Q[:, -1], ts, Hh


if __name__ == '__main__':
    hg, QL, ts, Hh = obs(th0)
    print('depth range at gauges:', hg.min(0).round(2), hg.max(0).round(2), ' QL range', QL.min().round(1), QL.max().round(1))
    step = np.array([th0[0] * 0.02, th0[1] * 0.02, th0[2] * 0.05, 0.1])
    Jh, JQ = [], []
    for i in range(4):
        tp, tm = th0.copy(), th0.copy(); tp[i] += step[i]; tm[i] -= step[i]
        hp, qp, _, _ = obs(tp); hm, qm, _, _ = obs(tm)
        Jh.append(((hp - hm) / (2 * step[i])).ravel()); JQ.append((qp - qm) / (2 * step[i]))
    Jh, JQ = np.array(Jh).T, np.array(JQ).T
    A = pickle.load(open('data/identifiability.pkl', 'rb'))
    out = dict(ts=ts, hg=hg, QL=QL, H=Hh, x=p.x, Jh=Jh, JQ=JQ, drop=DROP)
    for name, Js in {'A': np.vstack([A['Jh'] / 0.01, A['JQ'] / 1.2]), 'C': np.vstack([Jh / 0.01, JQ / 1.2]),
                     'A+C': np.vstack([A['Jh'] / 0.01, A['JQ'] / 1.2, Jh / 0.01, JQ / 1.2])}.items():
        F = Js.T @ Js; cov = np.linalg.inv(F); sd = np.sqrt(np.diag(cov)); corr = cov / np.outer(sd, sd)
        Fs = F * np.outer([th0[0], th0[1], th0[2], 1], [th0[0], th0[1], th0[2], 1])
        ev = np.linalg.eigvalsh(Fs)
        out[name] = dict(sd=sd, corr=corr, cond=ev.max() / ev.min())
        print('%-4s CRLB sd: n1 %.2e n2 %.2e k %.2e (%.2f%%) beta %.4f | corr(k,beta) %.3f | cond %.2e' % (
            name, sd[0], sd[1], sd[2], 100 * sd[2] / th0[2], sd[3], corr[2, 3], ev.max() / ev.min()))
    # beta sensitivity of levels: RMS change for d beta = 0.1
    print('RMS level change for dbeta=0.1: A %.2f mm, C %.2f mm' % (np.sqrt(np.mean((A['Jh'][:, 3] * 0.1) ** 2)) * 1000,
                                                                   np.sqrt(np.mean((Jh[:, 3] * 0.1) ** 2)) * 1000))
    pickle.dump(out, open('data/design_C_%.1f_%.0f.pkl' % (DROP, QLOW), 'wb'))
