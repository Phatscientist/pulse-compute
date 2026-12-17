"""S11 Round 11: Python side of the Lane A / AD kernels (own code; C kernels in s11k.c / libs11k.so)."""
import os, ctypes, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NORM = 1.0 / (32.0 * np.sqrt(2.0) * np.pi ** 2)
_lib = ctypes.CDLL(os.path.join(HERE, "libs11k.so"))
_P = ctypes.POINTER(ctypes.c_double)
_U8 = ctypes.POINTER(ctypes.c_ubyte)
VAR = {"0": 0, "F": 1, "A": 2}


def _p(a):
    assert a.dtype == np.float64 and a.flags.c_contiguous
    return a.ctypes.data_as(_P)


# ---------------- octonions (Cayley-Dickson on H + H) ----------------
def qmul(p, q):
    a0, a1, a2, a3 = p; b0, b1, b2, b3 = q
    return np.array([a0*b0 - a1*b1 - a2*b2 - a3*b3,
                     a0*b1 + a1*b0 + a2*b3 - a3*b2,
                     a0*b2 + a2*b0 + a3*b1 - a1*b3,
                     a0*b3 + a3*b0 + a1*b2 - a2*b1])


def qconj(p):
    return np.array([p[0], -p[1], -p[2], -p[3]])


def omul(X, Y):
    """(a, b)(c, d) = (a c - conj(d) b, d a + b conj(c))"""
    a, b, c, d = X[:4], X[4:], Y[:4], Y[4:]
    return np.concatenate([qmul(a, c) - qmul(qconj(d), b), qmul(d, a) + qmul(b, qconj(c))])


def cross_table():
    E = np.eye(8); C = np.zeros((7, 7, 7))
    for a in range(7):
        for b in range(7):
            if a != b:
                C[a, b] = omul(E[a + 1], E[b + 1])[1:]
    return C


CROSS = cross_table()
_idx = np.zeros((7, 7), np.int32); _sgn = np.zeros((7, 7))
for a in range(7):
    for b in range(7):
        if a != b:
            nz = np.nonzero(CROSS[a, b])[0]; assert len(nz) == 1
            _idx[a, b] = nz[0]; _sgn[a, b] = CROSS[a, b, nz[0]]
_lib.set_cross(_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), _sgn.ctypes.data_as(_P))
CMC = np.ascontiguousarray(CROSS[3:, :3, 3:])          # meat x core -> meat (4, 3, 4)
_lib.set_cmc(_p(CMC))

_lib.energy7.restype = ctypes.c_double
_lib.energy7.argtypes = [_P, ctypes.c_long, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_double, _P]
_lib.grad7.argtypes = [_P, ctypes.c_long, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_double, _P, _P]
_lib.accel7.argtypes = [_P, ctypes.c_long, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_double, _U8, _P, _P]
_lib.step7.restype = ctypes.c_double
_lib.step7.argtypes = [_P, _P, _P, ctypes.c_long, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                       _U8, _P, ctypes.c_double, _P]
_lib.meat_apply.argtypes = [_P, _P, ctypes.c_int, ctypes.c_long, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double,
                            _P, _P, _P, ctypes.c_double, _P, _P, _P]


def fixed_mask(N):
    f = np.zeros((N,) * 3, bool)
    f[:2] = f[-2:] = True; f[:, :2] = f[:, -2:] = True; f[:, :, :2] = f[:, :, -2:] = True
    return f


def embed7(n3):
    n = np.zeros((7,) + n3.shape[1:]); n[:3] = n3; return n


def energy7(n, h, variant, gamma, mu=1.0, dens=False):
    n = np.ascontiguousarray(n, float); N = n.shape[1]
    d = np.zeros(n.shape[1:]) if dens else None
    E = _lib.energy7(_p(n), N, h, 2 * mu * mu, VAR[variant], float(gamma), NORM, _p(d) if dens else None)
    return (E, d) if dens else E


def grad7(n, h, variant, gamma, mu=1.0, scratch=None):
    n = np.ascontiguousarray(n, float); N = n.shape[1]
    g = np.empty_like(n); Gt = scratch if scratch is not None else np.empty((3, 7) + n.shape[1:])
    _lib.grad7(_p(n), N, h, 2 * mu * mu, VAR[variant], float(gamma), NORM, _p(g), _p(Gt))
    return g


def Dcentral(f, a, h):
    g = np.zeros_like(f); ax = a + 1
    sc = [slice(None)] * f.ndim; sp = list(sc); sm = list(sc)
    sc[ax] = slice(1, -1); sp[ax] = slice(2, None); sm[ax] = slice(0, -2)
    g[tuple(sc)] = (f[tuple(sp)] - f[tuple(sm)]) / (2 * h)
    return g


class MeatOp:
    """H_perp on meat fields: apply_interior(x) acts on the interior vector (m, ni^3) flattened and returns
    scale * H x (scale = 1/(2 NORM h^3) gives omega^2 units)."""

    def __init__(self, n3, h, variant, gamma, m, mu=1.0):
        assert m in (1, 4) and not (variant == "A" and m == 1)
        N = n3.shape[1]; self.N, self.h, self.m, self.variant, self.gamma = N, float(h), m, variant, float(gamma)
        n0 = embed7(n3)
        g = grad7(n0, h, "0", 0.0, mu)
        lam = (n0 * g).sum(0); lam[fixed_mask(N)] = 0.0
        self.lam = np.ascontiguousarray(lam)
        self.n0c = np.ascontiguousarray(n3, float)
        self.Dc = np.ascontiguousarray(np.stack([Dcentral(self.n0c, a, h) for a in range(3)]))   # (3 axes, 3, N, N, N)
        self.ni = N - 4; self.dim = m * self.ni ** 3
        self.wf = np.empty((m, N, N, N)); self.ga = np.empty((3, m, N, N, N)); self.gl = np.empty((m, N, N, N))
        self.scale_omega = 1.0 / (2 * NORM * h ** 3)
        self.count = 0

    def apply_interior(self, x, scale=None):
        x = np.ascontiguousarray(x, float); y = np.empty(self.dim)
        sc = self.scale_omega if scale is None else scale
        _lib.meat_apply(_p(x), _p(y), self.m, self.N, self.h, NORM, VAR[self.variant], self.gamma, _p(self.n0c), _p(self.Dc),
                        _p(self.lam), sc, _p(self.wf), _p(self.ga), _p(self.gl))
        self.count += 1
        return y

    def apply_field(self, w):
        """unscaled H w for a full field w (m, N, N, N) (values on fixed sites ignored, output 0 there)."""
        N = self.N; x = w[:, 2:-2, 2:-2, 2:-2].ravel()
        y = self.apply_interior(x, scale=1.0)
        out = np.zeros((self.m, N, N, N)); out[:, 2:-2, 2:-2, 2:-2] = y.reshape(self.m, self.ni, self.ni, self.ni)
        return out


# ---------------- lean operator (memory overrides, 2026-12-08): no full-grid scratch ----------------
_lib.grad_core3.argtypes = [_P, ctypes.c_long, ctypes.c_double, ctypes.c_double, ctypes.c_double, _P, _P]
_lib.meat_apply_lean.argtypes = [_P, _P, ctypes.c_int, ctypes.c_long, ctypes.c_double, ctypes.c_double, ctypes.c_int,
                                 ctypes.c_double, _P, _P, ctypes.c_double, _P, _P]


def lam_core(n3, h, mu=1.0):
    """lambda(s) = n0 . dE/dn (S6-0 terms; e_X contributes 0 at a core-plane n0), 0 on fixed sites."""
    n3 = np.ascontiguousarray(n3, float); N = n3.shape[1]
    g = np.empty_like(n3); Gt = np.empty((3, 3) + n3.shape[1:])
    _lib.grad_core3(_p(n3), N, h, 2 * mu * mu, NORM, _p(g), _p(Gt))
    del Gt
    lam = (n3 * g).sum(0); del g
    lam[fixed_mask(N)] = 0.0
    return np.ascontiguousarray(lam)


class MeatOpLean:
    """Same operator as MeatOp (bitwise-identical per-site arithmetic), memory ~ n0 core + lambda + 3-plane ring.
    apply_interior(x, out=None): out = scale * H x on the interior vector (m, ni^3)."""

    def __init__(self, n3, h, variant, gamma, m, mu=1.0):
        assert m in (1, 4) and not (variant == "A" and m == 1)
        n3 = np.ascontiguousarray(n3, float); N = n3.shape[1]
        self.N, self.h, self.m, self.variant, self.gamma = N, float(h), m, variant, float(gamma)
        self.n0c = n3
        self.lam = lam_core(n3, h, mu)
        self.ni = N - 4; self.dim = m * self.ni ** 3
        self.rga = np.zeros((3, 3, m, N, N)); self.rgl = np.zeros((3, m, N, N))
        self.scale_omega = 1.0 / (2 * NORM * h ** 3)
        self.count = 0

    def apply_interior(self, x, out=None, scale=None):
        if not (x.dtype == np.float64 and x.flags.c_contiguous):
            x = np.ascontiguousarray(x, float)
        y = np.empty(self.dim) if out is None else out
        assert y.flags.c_contiguous and y.size == self.dim
        sc = self.scale_omega if scale is None else scale
        _lib.meat_apply_lean(_p(x), _p(y), self.m, self.N, self.h, NORM, VAR[self.variant], self.gamma, _p(self.n0c),
                             _p(self.lam), sc, _p(self.rga), _p(self.rgl))
        self.count += 1
        return y

    def apply_field(self, w):
        N = self.N; x = np.ascontiguousarray(w[:, 2:-2, 2:-2, 2:-2]).ravel()
        y = self.apply_interior(x, scale=1.0)
        out = np.zeros((self.m, N, N, N)); out[:, 2:-2, 2:-2, 2:-2] = y.reshape(self.m, self.ni, self.ni, self.ni)
        return out


# ---------------- ring (lean) gradient and Verlet step ----------------
_lib.grad7_ring.argtypes = [_P, ctypes.c_long, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_double, _P, _P]
_lib.accel7r.argtypes = _lib.accel7.argtypes
_lib.step7r.restype = ctypes.c_double
_lib.step7r.argtypes = _lib.step7.argtypes


def ring_scratch(N):
    return np.zeros((3, 3, 7, N, N))


def grad7r(n, h, variant, gamma, mu=1.0, ring=None):
    n = np.ascontiguousarray(n, float); N = n.shape[1]
    g = np.empty_like(n); ring = ring_scratch(N) if ring is None else ring
    _lib.grad7_ring(_p(n), N, h, 2 * mu * mu, VAR[variant], float(gamma), NORM, _p(g), _p(ring))
    return g


class Dyn:
    """Round 10 dynamics on the 7-component field (one H = E + K, geodesic velocity Verlet with exact sponge
    half-steps). State n, v, a (7, N, N, N) in place."""

    def __init__(self, n, v, h, variant, gamma, damp, fixed, mu=1.0):
        self.N = n.shape[1]; self.h = h; self.variant = variant; self.gamma = float(gamma); self.mu2 = 2 * mu * mu
        self.n = np.ascontiguousarray(n, float); self.v = np.ascontiguousarray(v, float)
        self.a = np.empty_like(self.n); self.ring = ring_scratch(self.N)
        self.damp = np.ascontiguousarray(damp, float); self.fixed = np.ascontiguousarray(fixed, np.uint8)
        _lib.accel7r(_p(self.n), self.N, h, self.mu2, VAR[variant], self.gamma, NORM, self.fixed.ctypes.data_as(_U8),
                     _p(self.a), _p(self.ring))

    def step(self, dt):
        return _lib.step7r(_p(self.n), _p(self.v), _p(self.a), self.N, self.h, self.mu2, VAR[self.variant], self.gamma, NORM,
                           self.fixed.ctypes.data_as(_U8), _p(self.damp), dt, _p(self.ring))
