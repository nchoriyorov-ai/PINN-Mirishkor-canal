"""Mirishkor main canal, pool 1 (PK 0+00 - PK 793+35): geometry, forcing and
physical closures shared by the Preissmann simulator and the PINN."""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__))); _os.makedirs('data', exist_ok=True); _os.makedirs('fig', exist_ok=True)
import numpy as np
g = 9.81
L = 79335.0                       # pool length, m
J = 3e-5                          # bed slope (design)
# design sections of pool 1: (x_start km, x_end km, b m, h m, Qmax m3/s, V m/s) [Declaration 2026]
SECTIONS = [(0.0,10.0,24,5.70,149.9,.61),(10.0,21.3,24,5.70,149.9,.59),(21.34,24.11,22,5.70,142.5,.58),
            (24.11,30.0,21.5,5.70,139.8,.58),(30.0,31.89,24.5,5.45,139.8,.55),(31.89,40.0,24,5.45,137.1,.56),
            (40.0,50.0,24,5.45,137.1,.60),(50.0,62.158,24,5.45,137.1,.57),(62.158,64.355,21,5.45,122.5,.55),
            (64.355,72.12,20,5.60,122.5,.58),(72.12,79.335,21,5.37,115.7,.56)]
_xm, _b, _m = [], [], []
for a, e, b, h, Q, V in SECTIONS:
    A = Q / V; m = (A / h - b) / h
    _xm.append((a + e) / 2 * 1000); _b.append(b); _m.append(m)
_xm, _b, _m = map(np.array, (_xm, _b, _m))

def _interp_with_slope(x, xp, fp):
    v = np.interp(x, xp, fp)
    s = np.diff(fp) / np.diff(xp)
    idx = np.clip(np.searchsorted(xp, x) - 1, -1, len(s))
    slope = np.where((idx < 0) | (idx >= len(s)), 0.0, s[np.clip(idx, 0, len(s) - 1)])
    return v, slope

def geom(x):
    """bottom width b, side slope m, bed elevation z and their x-derivatives"""
    b, bx = _interp_with_slope(x, _xm, _b)
    m, mx = _interp_with_slope(x, _xm, _m)
    z = -J * x
    return b, m, z, bx, mx, -J * np.ones_like(x)

def area(h, b, m):  return (b + m * h) * h
def top(h, b, m):   return b + 2 * m * h
def perim(h, b, m): return b + 2 * h * np.sqrt(1 + m * m)

# roughness zones: zone 1 = PK 0-400 (0-40 km), zone 2 = PK 400-793 (40-79.3 km, siltation reach)
X_ZONE = 40000.0
ZONE_W = 1500.0                   # smooth transition half-width, m
def zone2_weight(x):
    return 0.5 * (1 + np.tanh((x - X_ZONE) / ZONE_W))
def roughness(x, n1, n2):
    w = zone2_weight(x); return n1 * (1 - w) + n2 * w

Z_PAV = 0.78                      # Pavlovsky coefficient for trapezoidal canal
H_REF = 5.0                       # reference depth for the pressure term, m
def seepage(h, b, m, k, beta):
    """dynamic seepage per unit length, m2/s (k in m/s)"""
    return k * Z_PAV * (top(h, b, m) + 2 * h) * (np.maximum(h, 1e-3) / H_REF) ** beta

# ---- lateral outlets (smoothed point sinks) ----
OUTLETS = {'Toyintiruvchi': 4500.0, 'UR-10': 62000.0, 'UR-1': 68000.0, 'UR-2': 71900.0}
SIG_OUT = 400.0                   # kernel width, m
def step_fn(x, xk):               # smooth Heaviside used in the PINN (integral of the kernel)
    return 0.5 * (1 + np.tanh((x - xk) / SIG_OUT))
def kernel(x, xk):                # derivative of step_fn
    return 0.5 / SIG_OUT / np.cosh((x - xk) / SIG_OUT) ** 2
PUMP_RANGE = (22000.0, 64000.0)   # small pumps distributed over PK 220-640
def pump_density(x):
    a, e = PUMP_RANGE
    return (step_fn(x, a) - step_fn(x, e)) / (e - a)

# ---- check structure at PK 793+35 (3 x 2.5 m gates + bypass regulator 2 x 3.0 m) ----
GATE_W = 13.5; MU = 0.65
Z_END = -J * L
def gate_flow(eta_up, eta_dn, a):
    dH = np.maximum(eta_up - eta_dn, 1e-6)
    return MU * GATE_W * a * np.sqrt(2 * g * dH)
