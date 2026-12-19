"""V11 Round 11 Block A library (independent implementation of round11_directive.md §2).
Octonions by Cayley-Dickson (a, b)(c, d) = (ac - conj(d) b, d a + b conj(c)) on H + H; Im O comps 0..6 = e1..e7.
Heavy loops in C (libv11a.so, built from v11a.c)."""
import ctypes, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_lib = ctypes.CDLL(os.path.join(HERE, "libv11a.so"))
_dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
_lib.v11_norm.restype = ctypes.c_double
_lib.v11_energy.restype = ctypes.c_double
_lib.v11_energy.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, _dp,
                            ctypes.c_int, _ip, _ip, _ip, _dp]
_lib.v11_grad.restype = None
_lib.v11_grad.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, _dp,
                          ctypes.c_int, _ip, _ip, _ip, _dp, _dp, _dp]
_lib.v11_meat_apply.restype = None
_lib.v11_meat_apply.argtypes = [ctypes.c_int, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_double, _dp, _dp, _dp,
                                ctypes.c_int, _dp, _dp, ctypes.c_double]

NORM = 1.0 / (32.0 * np.sqrt(2.0) * np.pi ** 2)
assert abs(_lib.v11_norm() - NORM) < 1e-18
VAR = {"0": 0, "F": 1, "A": 2}


# ---------------- quaternions / octonions (own code) ----------------
def qmul(p, q):
    w1, x1, y1, z1 = p; w2, x2, y2, z2 = q
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qconj(p):
    return np.array([p[0], -p[1], -p[2], -p[3]])


def omul(X, Y):
    a, b, c, d = X[:4], X[4:], Y[:4], Y[4:]
    return np.concatenate([qmul(a, c) - qmul(qconj(d), b), qmul(d, a) + qmul(b, qconj(c))])


def cross7():
    """T[a, b, c] = <e_c, e_a x e_b>, x x y = Im(x y) on Im O (index 0..6 = e1..e7)."""
    T = np.zeros((7, 7, 7)); E = np.eye(8)
    for a in range(7):
        for b in range(7):
            if a != b:
                T[a, b] = omul(E[a + 1], E[b + 1])[1:]
    return T


CROSS = cross7()
_nz = np.argwhere(np.abs(CROSS) > 0)
TA, TB, TC = (np.ascontiguousarray(_nz[:, i].astype(np.int32)) for i in range(3))
TV = np.ascontiguousarray(CROSS[_nz[:, 0], _nz[:, 1], _nz[:, 2]])
KMM = np.ascontiguousarray(CROSS[3:, 3:, :3]).ravel()     # meat a x meat b -> core c


def fixed_mask(N):
    f = np.zeros((N,) * 3, bool)
    f[:2] = f[-2:] = True; f[:, :2] = f[:, -2:] = True; f[:, :, :2] = f[:, :, -2:] = True
    return f


def energy(n, h, variant="0", gamma=0.0, mu=1.0):
    n = np.ascontiguousarray(n, dtype=np.float64); nc, N = n.shape[0], n.shape[1]
    return _lib.v11_energy(N, h, nc, VAR[variant], float(gamma), 2.0 * mu * mu, n, len(TV), TA, TB, TC, TV)


def grad(n, h, variant="0", gamma=0.0, mu=1.0):
    n = np.ascontiguousarray(n, dtype=np.float64); nc, N = n.shape[0], n.shape[1]
    G = np.empty((3 * nc,) + n.shape[1:]); out = np.empty_like(n)
    _lib.v11_grad(N, h, nc, VAR[variant], float(gamma), 2.0 * mu * mu, n, len(TV), TA, TB, TC, TV, G, out)
    return out


class Meat:
    """H w = NORM h^3 grad_w Q(w) - lam w on free sites; ω² scale = 1/(2 NORM h^3).
    Works on packed free-site arrays (ncol, m, ni^3), ni = N - 4."""

    def __init__(self, n0core, h, variant, gamma, m, mu=1.0):
        assert variant in VAR and m in (1, 4)
        assert not (variant == "A" and m != 4)
        self.n0c = np.ascontiguousarray(n0core[:3], dtype=np.float64)
        self.N = self.n0c.shape[1]; self.h = float(h); self.variant = variant; self.gamma = float(gamma); self.m = m
        self.ni = self.N - 4; self.nf = self.ni ** 3
        g = grad(self.n0c, h, "0", 0.0, mu)
        lam = (self.n0c * g).sum(0); lam[fixed_mask(self.N)] = 0.0
        self.lam = np.ascontiguousarray(lam); del g
        self.wscale = 1.0 / (2.0 * NORM * self.h ** 3)
        self.count = 0

    def apply_packed(self, W, scale=1.0):
        """W: (ncol, m*nf) or (m*nf,) -> same shape."""
        W = np.ascontiguousarray(W, dtype=np.float64); one = W.ndim == 1
        W2 = W.reshape(1, -1) if one else W
        out = np.empty_like(W2)
        _lib.v11_meat_apply(self.N, self.h, self.m, VAR[self.variant], self.gamma, self.n0c, self.lam, KMM,
                            W2.shape[0], W2, out, float(scale))
        self.count += W2.shape[0]
        return out[0] if one else out

    # full-grid convenience (for gates)
    def pack(self, w):
        return np.ascontiguousarray(w[:, 2:-2, 2:-2, 2:-2]).ravel()

    def unpack(self, x):
        w = np.zeros((self.m, self.N, self.N, self.N)); w[:, 2:-2, 2:-2, 2:-2] = x.reshape(self.m, self.ni, self.ni, self.ni)
        return w

    def apply_full(self, w):
        return self.unpack(self.apply_packed(self.pack(w)))


def embed7(n3):
    n = np.zeros((7,) + n3.shape[1:]); n[:3] = n3; return n
