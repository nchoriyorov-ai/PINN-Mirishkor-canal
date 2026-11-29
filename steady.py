"""Steady gradually-varied flow in pool 1 with distributed seepage and lateral outlets.
Integrates the steady form of the model equations (1)-(4) upstream from the check structure
and solves for the gate discharge by shooting, so that Q(0) = Q0.
Two downstream conditions: (i) level control, h(L) = h_set (the operator adjusts the gate);
(ii) fixed gate opening a with downstream pool level eta_d (Equation 6)."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np
import canal as C

# withdrawal pattern at the reference state (scenario A, t = 0, Q0 = 110 m3/s)
OUT_REF = {'Toyintiruvchi': 15.0, 'UR-10': 12.0, 'UR-1': 1.2, 'UR-2': 3.5}
PUMP_REF = 4.0
Q_REF = 110.0
W_OUT = (sum(OUT_REF.values()) + PUMP_REF) / Q_REF          # 0.3245 of the head discharge


def _rhs(x, h, Q, par, scale):
    n1, n2, k, beta = par
    b, m, z, bx, mx, zx = C.geom(np.array([x]))
    b, m, bx, mx = b[0], m[0], bx[0], mx[0]
    A = C.area(h, b, m); T = C.top(h, b, m); P = C.perim(h, b, m); R = A / P
    n = C.roughness(np.array([x]), n1, n2)[0]
    Sf = n * n * Q * abs(Q) / (A * A * R ** (4 / 3))
    ql = scale * (sum(v * C.kernel(x, C.OUTLETS[kk]) for kk, v in OUT_REF.items())
                  + PUMP_REF * C.pump_density(np.array([x]))[0])
    qf = C.seepage(h, b, m, k, beta)
    dQ = -(ql + qf)
    Ax = (bx + mx * h) * h                                   # dA/dx at constant depth
    dh = (C.g * A * (C.J - Sf) - 2 * Q / A * dQ + Q * Q / A ** 2 * Ax) / (C.g * A - Q * Q * T / A ** 2)
    return dh, dQ, qf


def profile(QL, hL, Q0, par, dx=250.0):
    """integrate from x = L to x = 0; returns x, h, Q, qf (per unit length)"""
    scale = Q0 / Q_REF
    N = int(round(C.L / dx)); xs = np.linspace(C.L, 0.0, N + 1); d = -C.L / N
    h, Q = hL, QL; H, QQ, QF = [h], [Q], []
    for i in range(N):
        x = xs[i]
        k1 = _rhs(x, h, Q, par, scale)
        k2 = _rhs(x + d / 2, h + d / 2 * k1[0], Q + d / 2 * k1[1], par, scale)
        k3 = _rhs(x + d / 2, h + d / 2 * k2[0], Q + d / 2 * k2[1], par, scale)
        k4 = _rhs(x + d, h + d * k3[0], Q + d * k3[1], par, scale)
        h += d / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        Q += d / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        H.append(h); QQ.append(Q)
    H, QQ = np.array(H)[::-1], np.array(QQ)[::-1]; x = xs[::-1]
    b, m = C.geom(x)[:2]
    qf = C.seepage(H, b, m, par[2], par[3])
    return x, H, QQ, qf


def solve_level(Q0, h_set, par, dx=250.0):
    """level control at the check structure: h(L) = h_set"""
    QL = Q0 * (1 - W_OUT) - 0.1 * Q0                         # first guess
    for _ in range(30):
        x, H, QQ, qf = profile(QL, h_set, Q0, par, dx)
        r = QQ[0] - Q0
        if abs(r) < 1e-7: break
        x2, H2, QQ2, _ = profile(QL + 1e-3, h_set, Q0, par, dx)
        QL -= r / ((QQ2[0] - QQ[0]) / 1e-3)
    S = np.trapezoid(qf, x)
    return dict(x=x, h=H, Q=QQ, qf=qf, QL=QL, S=S, h0=H[0], hL=H[-1])


def solve_gate(Q0, a, eta_d, par, dx=250.0):
    """fixed gate opening a with downstream pool level eta_d (Equation 6)"""
    QL = 0.55 * Q0
    def resid(QL):
        dH = (QL / (C.MU * C.GATE_W * a)) ** 2 / (2 * C.g)
        hL = eta_d + dH - C.Z_END
        x, H, QQ, qf = profile(QL, hL, Q0, par, dx)
        return QQ[0] - Q0, (x, H, QQ, qf)
    for _ in range(40):
        r, sol = resid(QL)
        if abs(r) < 1e-7: break
        r2, _ = resid(QL + 1e-3)
        QL -= r / ((r2 - r) / 1e-3)
        QL = max(QL, 0.05)
    x, H, QQ, qf = sol
    return dict(x=x, h=H, Q=QQ, qf=qf, QL=QL, S=np.trapezoid(qf, x), h0=H[0], hL=H[-1])


if __name__ == '__main__':
    TRUE = (0.025, 0.030, 0.25 / 86400, 0.8)
    d = np.load('data/twin_A.npz')
    # check against the Preissmann steady state at t = 0 of scenario A (gate a = 2.53 m)
    s = solve_gate(110.0, 2.53, C.Z_END + 4.6, TRUE)
    hp = d['H'][0]; xp = d['x']
    print('gate mode: hL %.4f (Preissmann %.4f) h0 %.4f (%.4f) QL %.3f (%.3f) S %.3f (%.3f)' % (
        s['hL'], hp[-1], s['h0'], hp[0], s['QL'], d['Q'][0, -1], s['S'], d['seep_true'][0]))
    print('max |dh| along pool (m):', np.max(np.abs(np.interp(xp, s['x'], s['h']) - hp)))
    s2 = solve_level(110.0, s['hL'], TRUE)
    print('level mode same hL: QL %.3f S %.3f' % (s2['QL'], s2['S']))
