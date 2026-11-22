"""1D Saint-Venant equations with dynamic seepage, solved by the 4-point implicit
Preissmann scheme (theta-weighted) with Newton iterations and a colored
finite-difference Jacobian. Reference ('true') model of the twin experiment."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import canal as C
from scenarios import forcing

class Pool:
    def __init__(self, dx=500.0, theta=0.6):
        self.N = int(round(C.L / dx)) + 1
        self.x = np.linspace(0, C.L, self.N); self.dx = self.x[1] - self.x[0]
        self.theta = theta
        self.b, self.m, self.z = C.geom(self.x)[:3]
        xm = 0.5 * (self.x[1:] + self.x[:-1])
        self.bm, self.mm = C.geom(xm)[:2]
        self.xm = xm
        # exact cell integrals of the smoothed outlet kernels and pump density
        self.wout = {k: (C.step_fn(self.x[1:], xk) - C.step_fn(self.x[:-1], xk)) / self.dx
                     for k, xk in C.OUTLETS.items()}
        a, e = C.PUMP_RANGE
        F = lambda s: (C.SIG_OUT * np.log(np.cosh((s - a) / C.SIG_OUT)) - C.SIG_OUT * np.log(np.cosh((s - e) / C.SIG_OUT))) / 2 / (e - a)
        self.wpump = (F(self.x[1:]) - F(self.x[:-1])) / self.dx + 0.0  # integral of pump_density / dx
        # F above is integral of 0.5*(tanh(.)) parts; add the linear term contribution (cancels for difference) -> fine

    def lateral(self, t, Qout, pumps):
        q = np.zeros(self.N - 1)
        for k, f in Qout.items(): q += f(t) * self.wout[k]
        q += pumps(t) * self.wpump
        return q

    def cell_terms(self, h, Q, n1, n2, k, beta):
        b, m = self.b, self.m
        A = C.area(h, b, m); P = C.perim(h, b, m); R = A / P
        n = C.roughness(self.x, n1, n2)
        ASf = n * n * Q * np.abs(Q) / (A * R ** (4 / 3))
        hm = 0.5 * (h[1:] + h[:-1])
        qf = C.seepage(hm, self.bm, self.mm, k, beta)
        return A, ASf, qf

    def residual(self, U, Uo, t, to, F, par):
        th, dt, dx = self.theta, t - to, self.dx
        T, Q0, Qout, pumps, gate = F
        h, Q = U[0::2], U[1::2]; ho, Qo = Uo[0::2], Uo[1::2]
        A, ASf, qf = self.cell_terms(h, Q, *par)
        Ao, ASfo, qfo = self.cell_terms(ho, Qo, *par)
        ql, qlo = self.lateral(t, Qout, pumps), self.lateral(to, Qout, pumps)
        eta, etao = self.z + h, self.z + ho
        R = np.empty_like(U)
        R[0] = Q[0] - Q0(t)
        cont = (A[1:] + A[:-1] - Ao[1:] - Ao[:-1]) / (2 * dt) \
             + (th * (Q[1:] - Q[:-1]) + (1 - th) * (Qo[1:] - Qo[:-1])) / dx \
             + th * (ql + qf) + (1 - th) * (qlo + qfo)
        M, Mo = Q * Q / A, Qo * Qo / Ao
        Abar = 0.5 * (th * (A[1:] + A[:-1]) + (1 - th) * (Ao[1:] + Ao[:-1]))
        mom = (Q[1:] + Q[:-1] - Qo[1:] - Qo[:-1]) / (2 * dt) \
            + (th * (M[1:] - M[:-1]) + (1 - th) * (Mo[1:] - Mo[:-1])) / dx \
            + C.g * Abar * (th * (eta[1:] - eta[:-1]) + (1 - th) * (etao[1:] - etao[:-1])) / dx \
            + C.g * 0.5 * (th * (ASf[1:] + ASf[:-1]) + (1 - th) * (ASfo[1:] + ASfo[:-1]))
        R[1:-1:2] = cont; R[2:-1:2] = mom
        R[-1] = Q[-1] - C.gate_flow(eta[-1], self.eta_dn, gate(t))
        return R

    def jacobian(self, U, Uo, t, to, F, par, R0):
        n = U.size; rows, cols, vals = [], [], []
        eps = 1e-6
        for var in (0, 1):
            for col in range(3):
                idx = np.arange(var + 2 * col, n, 6)
                dU = np.zeros(n); d = eps * np.maximum(1, np.abs(U[idx])); dU[idx] = d
                dR = (self.residual(U + dU, Uo, t, to, F, par) - R0)
                for j, dj in zip(idx, d):
                    node = j // 2; r = np.arange(max(0, 2 * node - 2), min(n, 2 * node + 3))
                    rows.append(r); cols.append(np.full(r.size, j)); vals.append(dR[r] / dj)
        return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))

    def step(self, U, t, to, F, par, tol=1e-9, maxit=12):
        Uo = U.copy(); Un = U.copy()
        for it in range(maxit):
            R = self.residual(Un, Uo, t, to, F, par)
            if np.max(np.abs(R)) < tol: break
            Jm = self.jacobian(Un, Uo, t, to, F, par, R)
            Un = Un - spla.spsolve(Jm, R)
        return Un, it

    def run(self, scen, par, dt=300.0, eta_dn=None, spinup=20 * 86400.0, save_every=600.0):
        F = forcing(scen) if isinstance(scen, str) else scen
        T = F[0]
        self.eta_dn = C.Z_END + 4.6 if eta_dn is None else eta_dn
        U = np.empty(2 * self.N); U[0::2] = (C.Z_END + 5.0) - self.z; U[1::2] = F[1](0.0)
        # spin-up with forcing frozen at t=0
        frozen = (T, (lambda t: F[1](0.0)), {k: (lambda t, f=f: f(0.0)) for k, f in F[2].items()},
                  (lambda t: F[3](0.0)), (lambda t: F[4](0.0)))
        t = 0.0
        for _ in range(int(spinup / 3600)):          # march to steady state (max 'spinup' s)
            Un, _ = self.step(U, t + 3600, t, frozen, par); t += 3600
            dmax = np.max(np.abs(Un[0::2] - U[0::2])); U = Un
            if dmax < 1e-6: break
        self.spin_hours = t / 3600
        ts, H, Qs = [0.0], [U[0::2].copy()], [U[1::2].copy()]
        t = 0.0; nsave = int(round(save_every / dt)); kstep = 0
        while t < T - 1e-6:
            U, it = self.step(U, t + dt, t, F, par); t += dt; kstep += 1
            if kstep % nsave == 0:
                ts.append(t); H.append(U[0::2].copy()); Qs.append(U[1::2].copy())
        return np.array(ts), np.array(H), np.array(Qs)
