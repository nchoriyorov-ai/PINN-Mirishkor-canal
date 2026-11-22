"""Minimal reverse-mode automatic differentiation on NumPy arrays (written for this
study because no deep-learning framework is available in the computing environment)."""
import numpy as np

def _unbroadcast(g, shape):
    while g.ndim > len(shape): g = g.sum(0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1: g = g.sum(i, keepdims=True)
    return g

class T:
    __slots__ = ('v', 'g', 'parents', 'bw')
    __array_ufunc__ = None
    def __init__(self, v, parents=(), bw=None):
        self.v = np.asarray(v, dtype=float); self.g = None; self.parents = parents; self.bw = bw
    # --- elementary ops ---
    def __add__(a, b):
        b = b if isinstance(b, T) else T(b)
        def bw(g): return (_unbroadcast(g, a.v.shape), _unbroadcast(g, b.v.shape))
        return T(a.v + b.v, (a, b), bw)
    __radd__ = __add__
    def __neg__(a): return T(-a.v, (a,), lambda g: (-g,))
    def __sub__(a, b): return a + (-(b if isinstance(b, T) else T(b)))
    def __rsub__(a, b): return T(b) - a
    def __mul__(a, b):
        b = b if isinstance(b, T) else T(b)
        def bw(g): return (_unbroadcast(g * b.v, a.v.shape), _unbroadcast(g * a.v, b.v.shape))
        return T(a.v * b.v, (a, b), bw)
    __rmul__ = __mul__
    def __truediv__(a, b):
        b = b if isinstance(b, T) else T(b)
        def bw(g): return (_unbroadcast(g / b.v, a.v.shape), _unbroadcast(-g * a.v / b.v ** 2, b.v.shape))
        return T(a.v / b.v, (a, b), bw)
    def __rtruediv__(a, b): return T(b) / a
    def __rmatmul__(a, b): return T(b) @ a
    def __pow__(a, p):  # scalar constant exponent
        return T(a.v ** p, (a,), lambda g: (g * p * a.v ** (p - 1),))
    def __matmul__(a, b):
        def bw(g): return (g @ b.v.T, a.v.T @ g)
        return T(a.v @ b.v, (a, b), bw)
    def sum(a): return T(a.v.sum(), (a,), lambda g: (np.ones_like(a.v) * g,))
    def mean(a): return T(a.v.mean(), (a,), lambda g: (np.ones_like(a.v) * g / a.v.size,))
    def col(a, j):
        def bw(g):
            z = np.zeros_like(a.v); z[:, j:j + 1] = g; return (z,)
        return T(a.v[:, j:j + 1], (a,), bw)
    def backward(self):
        order, seen = [], set()
        stack = [(self, False)]
        while stack:
            node, done = stack.pop()
            if done: order.append(node); continue
            if id(node) in seen: continue
            seen.add(id(node)); stack.append((node, True))
            for p in node.parents: stack.append((p, False))
        for n in order: n.g = None
        self.g = np.ones_like(self.v)
        for n in reversed(order):
            if n.bw is None or n.g is None: continue
            for p, gp in zip(n.parents, n.bw(n.g)):
                p.g = gp if p.g is None else p.g + gp

def tanh(a):
    y = np.tanh(a.v); return T(y, (a,), lambda g: (g * (1 - y * y),))
def exp(a):
    y = np.exp(a.v); return T(y, (a,), lambda g: (g * y,))
def log(a): return T(np.log(a.v), (a,), lambda g: (g / a.v,))
def sqrt(a):
    y = np.sqrt(a.v); return T(y, (a,), lambda g: (g * 0.5 / y,))
def absv(a): return T(np.abs(a.v), (a,), lambda g: (g * np.sign(a.v),))
