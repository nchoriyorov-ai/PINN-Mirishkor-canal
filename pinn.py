"""Physics-informed neural network for the inverse problem of pool 1:
identify (n1, n2, k_f, beta) and reconstruct h(x,t), Q(x,t) from sparse noisy gauges."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np, time
from scipy.signal import savgol_filter
from scipy.optimize import minimize
import canal as C
from autodiff import T, tanh, exp, sqrt, absv

H_C, H_S = 4.8, 0.6          # output scaling of depth
Q_C, Q_S = 90.0, 40.0        # output scaling of the smooth discharge component N

class Series:
    """smoothed measured series f(t) and derivative f'(t) (Savitzky-Golay, 2 h window)"""
    def __init__(self, ts, y, win=13, smooth=True):
        self.ts = ts
        self.y = savgol_filter(y, win, 2) if smooth else y
        self.dy = savgol_filter(y, win, 2, deriv=1, delta=ts[1] - ts[0]) if smooth else np.gradient(y, ts)
    def __call__(self, t): return np.interp(t, self.ts, self.y)
    def d(self, t): return np.interp(t, self.ts, self.dy)

class PINN:
    def __init__(self, data, layers=(2, 50, 50, 50, 50, 2), seed=0, seepage=True,
                 n_col=6000, gauges_used=None, init=None, fixed_beta=None):
        rng = np.random.default_rng(seed); self.rng = rng
        self.d = data; self.ts = data['ts']; self.Tend = self.ts[-1]
        self.seepage = seepage; self.fixed_beta = fixed_beta
        # network parameters (Glorot initialisation)
        self.W, self.b = [], []
        for i, o in zip(layers[:-1], layers[1:]):
            self.W.append(rng.normal(0, np.sqrt(2 / (i + o)), (i, o))); self.b.append(np.zeros((1, o)))
        init = init or dict(n1=0.0225, n2=0.0225, k=0.5, beta=0.0)   # k in m/day
        self.phys = np.array([np.log(init['n1']), np.log(init['n2']), np.log(init['k']), init['beta']])
        # measured forcing (smoothed)
        self.outs = {k: Series(self.ts, data['out_obs_' + k]) for k in C.OUTLETS}
        self.pumps = Series(self.ts, data['pumps_obs'])
        # data points
        g = data['gauges']; idx = np.arange(len(g)) if gauges_used is None else np.array(gauges_used)
        tt, xx = np.meshgrid(self.ts, g[idx], indexing='ij')
        self.xd = xx.ravel(); self.td = tt.ravel(); self.hd = data['h_obs'][:, idx].ravel()
        self.Q0d, self.QLd = data['Q0_obs'], data['QL_obs']
        self.n_col = n_col; self.resample()
        self.hist = []
        self.wd, self.wf1, self.wf2 = 1.0, 1.0, 1.0

    # ---- parameter vector helpers ----
    def get_vec(self):
        return np.concatenate([w.ravel() for w in self.W] + [b.ravel() for b in self.b] + [self.phys])
    def set_vec(self, v):
        i = 0
        for k in range(len(self.W)):
            s = self.W[k].size; self.W[k] = v[i:i + s].reshape(self.W[k].shape); i += s
        for k in range(len(self.b)):
            s = self.b[k].size; self.b[k] = v[i:i + s].reshape(self.b[k].shape); i += s
        self.phys = v[i:i + 4].copy()

    def resample(self):
        r = self.rng
        x = r.uniform(0, C.L, self.n_col); t = r.uniform(0, self.Tend, self.n_col)
        # 30 % of points concentrated near outlets and ramps (residual-adaptive would also work)
        k = self.n_col // 10
        x[:k] = np.clip(np.concatenate([r.normal(xk, 1500, k // 4 + 1) for xk in C.OUTLETS.values()])[:k], 0, C.L)
        self.xc, self.tc = x, t

    # ---- network with forward-mode tangents in x and t ----
    def net(self, x, t, Wt, bt):
        X = np.stack([2 * x / C.L - 1, 2 * t / self.Tend - 1], 1)
        a = T(X); ax = T(np.tile([[2 / C.L, 0.0]], (len(x), 1))); at = T(np.tile([[0.0, 2 / self.Tend]], (len(x), 1)))
        for k in range(len(Wt) - 1):
            z = a @ Wt[k] + bt[k]; zx = ax @ Wt[k]; zt = at @ Wt[k]
            a = tanh(z); s = 1 - a * a; ax = s * zx; at = s * zt
        o = a @ Wt[-1] + bt[-1]; ox = ax @ Wt[-1]; ot = at @ Wt[-1]
        return o, ox, ot

    def fields(self, x, t, Wt, bt, derivs=True):
        o, ox, ot = self.net(x, t, Wt, bt)
        h = H_C + H_S * o.col(0); N = Q_C + Q_S * o.col(1)
        sk = sum(self.outs[k](t) * C.step_fn(x, xk) for k, xk in C.OUTLETS.items())[:, None]
        Q = N - sk
        if not derivs: return h, Q
        hx, ht = H_S * ox.col(0), H_S * ot.col(0)
        Nx, Nt = Q_S * ox.col(1), Q_S * ot.col(1)
        skx = sum(self.outs[k](t) * C.kernel(x, xk) for k, xk in C.OUTLETS.items())[:, None]
        skt = sum(self.outs[k].d(t) * C.step_fn(x, xk) for k, xk in C.OUTLETS.items())[:, None]
        return h, Q, hx, ht, Nx, Nx - skx, Nt - skt

    def loss(self, vec, parts=False):
        self.set_vec(vec)
        Wt = [T(w) for w in self.W]; bt = [T(b) for b in self.b]; ph = T(self.phys[None, :])
        P = lambda j: T(np.array([[1.0 if i == j else 0.0] for i in range(4)]))
        lnn1, lnn2, lnk = ph @ P(0), ph @ P(1), ph @ P(2)
        beta = T(np.array([[self.fixed_beta]])) if self.fixed_beta is not None else ph @ P(3)
        n1, n2 = exp(lnn1), exp(lnn2)
        # --- data misfit ---
        hd, _ = self.fields(self.xd, self.td, Wt, bt, derivs=False)
        Lh = (((hd - self.hd[:, None]) * (1 / 0.01)) ** 2).mean()
        _, Q0 = self.fields(np.zeros_like(self.ts), self.ts, Wt, bt, derivs=False)
        _, QL = self.fields(np.full_like(self.ts, C.L), self.ts, Wt, bt, derivs=False)
        LQ = (((Q0 - self.Q0d[:, None]) * (1 / 2.0)) ** 2).mean() + (((QL - self.QLd[:, None]) * (1 / 1.2)) ** 2).mean()
        # --- physics residuals ---
        x, t = self.xc, self.tc
        h, Q, hx, ht, Nx, Qx, Qt = self.fields(x, t, Wt, bt)
        b, m, z, bx, mx, zx = (v[:, None] for v in C.geom(x))
        A = (b + m * h) * h; Tw = b + 2 * m * h; Pw = b + 2 * h * np.sqrt(1 + m * m)
        R = A / Pw
        w2 = C.zone2_weight(x)[:, None]
        n = n1 * (1 - w2) + n2 * w2
        qp = (self.pumps(t) * C.pump_density(x))[:, None]
        if self.seepage:
            kf = exp(lnk) * (1 / 86400.0)
            hpos = absv(h) + 1e-6
            qf = kf * C.Z_PAV * (Tw + 2 * h) * exp(beta * logT(hpos * (1 / C.H_REF)))
        else:
            qf = 0.0
        r1 = (Tw * ht + Nx + qp + qf) * (C.L / Q_S)
        Ax = Tw * hx + (bx * h + mx * h * h)
        r2 = (Qt + 2 * Q * Qx / A - Q * Q * Ax / (A * A) + C.g * A * (hx + zx)
              + C.g * n * n * Q * absv(Q) / (A * R ** (4 / 3))) * (1 / (C.g * 200 * C.J))
        Lf1 = (r1 * r1).mean(); Lf2 = (r2 * r2).mean()
        total = self.wd * (Lh + LQ) + self.wf1 * Lf1 + self.wf2 * Lf2
        if parts: return dict(Lh=Lh.v, LQ=LQ.v, Lf1=Lf1.v, Lf2=Lf2.v, total=total.v)
        total.backward()
        grad = np.concatenate([w.g.ravel() for w in Wt] + [bb.g.ravel() for bb in bt] + [ph.g.ravel()])
        return total.v.item(), grad

    def params(self):
        n1, n2, k, beta = np.exp(self.phys[0]), np.exp(self.phys[1]), np.exp(self.phys[2]), self.phys[3]
        return dict(n1=n1, n2=n2, k=k if self.seepage else 0.0, beta=self.fixed_beta if self.fixed_beta is not None else beta)

    def adam(self, iters, lr=1e-3, lr_phys=5e-3, resample_every=500, log_every=250, decay=0.9998, verbose=True):
        v = self.get_vec(); mvec = np.zeros_like(v); svec = np.zeros_like(v)
        nphys = 4; b1, b2, eps = 0.9, 0.999, 1e-8
        lrs = np.full(v.size, lr); lrs[-nphys:] = lr_phys
        t0 = time.time()
        for it in range(1, iters + 1):
            if it % resample_every == 0: self.resample()
            f, gr = self.loss(v)
            mvec = b1 * mvec + (1 - b1) * gr; svec = b2 * svec + (1 - b2) * gr * gr
            mh = mvec / (1 - b1 ** it); sh = svec / (1 - b2 ** it)
            v = v - lrs * mh / (np.sqrt(sh) + eps); lrs *= decay
            if it % log_every == 0:
                self.set_vec(v); p = self.params()
                self.hist.append((it, f, p['n1'], p['n2'], p['k'], p['beta']))
                if verbose: print(f"it {it:6d} loss {f:.4e} n1 {p['n1']:.5f} n2 {p['n2']:.5f} k {p['k']:.4f} beta {p['beta']:.3f} [{time.time()-t0:.0f}s]", flush=True)
        self.set_vec(v)

    def lbfgs(self, maxiter=3000, verbose=True):
        it0 = self.hist[-1][0] if self.hist else 0
        cnt = [0]
        def cb(v):
            cnt[0] += 1
            if cnt[0] % 100 == 0:
                self.set_vec(v); p = self.params(); f = self.loss(v)[0]
                self.hist.append((it0 + cnt[0], f, p['n1'], p['n2'], p['k'], p['beta']))
                if verbose: print(f"lbfgs {cnt[0]:5d} loss {f:.4e} n1 {p['n1']:.5f} n2 {p['n2']:.5f} k {p['k']:.4f} beta {p['beta']:.3f}", flush=True)
        r = minimize(self.loss, self.get_vec(), jac=True, method='L-BFGS-B', callback=cb,
                     options=dict(maxiter=maxiter, maxcor=50, ftol=1e-12, gtol=1e-9))
        self.set_vec(r.x); return r

    def predict(self, x, t):
        X, Tt = np.meshgrid(x, t)
        h, Q = self.fields(X.ravel(), Tt.ravel(), [T(w) for w in self.W], [T(b) for b in self.b], derivs=False)
        return h.v.reshape(Tt.shape), Q.v.reshape(Tt.shape)

def logT(a):
    from autodiff import log
    return log(a)
