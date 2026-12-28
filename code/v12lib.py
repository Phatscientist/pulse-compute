"""V12 (Round 12) library: ctypes wrapper of kern12, lattice helpers, resampling, the arrested Newton flow with
checkpoints, the product ansatz, and the Round 11 meat operator. Fields here are site-major arrays (N, N, N, 7);
to_site / from_comp convert from the (7, N, N, N) layout of the data files."""
import os, ctypes, time, numpy as np
import oct12

HERE = os.path.dirname(os.path.abspath(__file__))
NORM = 1.0 / (32.0 * np.sqrt(2.0) * np.pi ** 2)
E3 = np.eye(7)[2]
_lib = ctypes.CDLL(os.path.join(HERE, "libkern12.so"))
_D = ctypes.POINTER(ctypes.c_double)
_U8 = ctypes.POINTER(ctypes.c_uint8)
_lib.v12_eg.restype = ctypes.c_double
_lib.v12_eg.argtypes = [_D, _D, _D, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
_lib.v12_jvp.restype = None
_lib.v12_jvp.argtypes = [_D, _D, _D, _D, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int]
_lib.v12_flow.restype = ctypes.c_double
_lib.v12_flow.argtypes = [_D, _D, _D, _D, _U8, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                          ctypes.c_int, ctypes.c_double, ctypes.c_int, _D, _D]
_idx, _sgn = oct12.cross_index()
_lib.v12_set_cross(np.ascontiguousarray(_idx, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                   np.ascontiguousarray(_sgn).ctypes.data_as(_D))
_P = {}


def _ptr(a):
    return a.ctypes.data_as(_D)


def _pbuf(N):
    if N not in _P:
        _P.clear(); _P[N] = np.empty(21 * N ** 3)
    return _P[N]


def to_site(f):
    """(m, N, N, N) -> contiguous (N, N, N, m)."""
    return np.ascontiguousarray(np.moveaxis(f, 0, -1), dtype=np.float64)


def to_comp(f):
    return np.ascontiguousarray(np.moveaxis(f, -1, 0))


def energy_grad(n, h, gamma=4.0, mu=1.0, variant="A", want_grad=True):
    """n: (N, N, N, 7) site-major. Returns E (and the Euclidean gradient, same layout)."""
    n = np.ascontiguousarray(n, dtype=np.float64); N = n.shape[0]
    g = np.empty_like(n)
    E = _lib.v12_eg(_ptr(n), _ptr(g), _ptr(_pbuf(N)), N, h, mu, gamma, 1 if variant == "A" else 0)
    return (E, g) if want_grad else E


def jvp(n, w, h, gamma=4.0, mu=1.0, variant="A"):
    """exact d/de grad(n + e w); also returns grad(n)."""
    n = np.ascontiguousarray(n, dtype=np.float64); w = np.ascontiguousarray(w, dtype=np.float64)
    out = np.empty_like(n); gv = np.empty_like(n)
    _lib.v12_jvp(_ptr(n), _ptr(w), _ptr(out), _ptr(gv), n.shape[0], h, mu, gamma, 1 if variant == "A" else 0)
    return out, gv


def fixed_mask(N):
    f = np.zeros((N, N, N), dtype=bool)
    for ax in range(3):
        sl = [slice(None)] * 3
        for k in (0, 1, N - 2, N - 1):
            sl[ax] = k; f[tuple(sl)] = True
    return f


def coords(N, h):
    return (np.arange(N) - (N - 1) / 2.0) * h


def central_D(f, h, ax):
    """central difference along spatial axis ax of a site-major field (N, N, N, m), zero on the outermost layer."""
    g = np.zeros_like(f)
    N = f.shape[0]
    a = [slice(None)] * 4; b = list(a); c = list(a)
    a[ax] = slice(1, N - 1); b[ax] = slice(2, N); c[ax] = slice(0, N - 2)
    g[tuple(a)] = (f[tuple(b)] - f[tuple(c)]) / (2 * h)
    return g


# ---------------- resampling (trilinear in stereographic coordinates) ----------------
def _lin_weights(xnew, x0min, h0, N0):
    """sparse 1D linear-interpolation matrix W (len(xnew), N0); zero rows outside [x0min, x0min + (N0-1) h0]."""
    W = np.zeros((len(xnew), N0))
    xmax = x0min + (N0 - 1) * h0
    for r, x in enumerate(xnew):
        if x < x0min or x > xmax:
            continue
        u = (x - x0min) / h0
        i = min(int(np.floor(u)), N0 - 2)
        t = u - i
        W[r, i] += 1.0 - t; W[r, i + 1] += t
    return W


def resample_core(n3, h0, N, h):
    """n3: (3, N0, N0, N0) core-plane unit field at spacing h0 (centred box). Returns site-major (N, N, N, 7)
    at spacing h: trilinear interpolation of xi = (n1, n2)/(1 + n3), e3 outside the source box, fixed layers e3."""
    N0 = n3.shape[1]
    xi = n3[:2] / (1.0 + n3[2])
    c0 = coords(N0, h0); c = coords(N, h)
    W = _lin_weights(c, c0[0], h0, N0)
    out = []
    for q in range(2):
        t = np.tensordot(W, xi[q], axes=(1, 0))                    # (N, N0, N0)
        t = np.tensordot(t, W, axes=(1, 1))                         # (N, N0, N) -> axes (x, z0, y)
        t = np.tensordot(t, W, axes=(1, 1))                         # (N, N, N)  -> axes (x, y, z)
        out.append(t)
    X1, X2 = out; r2 = X1 ** 2 + X2 ** 2
    n = np.zeros((N, N, N, 7))
    n[..., 0] = 2 * X1 / (1 + r2); n[..., 1] = 2 * X2 / (1 + r2); n[..., 2] = (1 - r2) / (1 + r2)
    n[fixed_mask(N)] = E3
    return n


# ---------------- arrested Newton flow ----------------
def flow(n, h, steps, ckpt=None, gamma=4.0, every=500, deadline=None, log=print):
    """Round 10 arrested Newton flow, dt = 0.6 h^2, exactly `steps` steps, checkpoints every `every` steps (and at the
    deadline) to `ckpt`; resumes from `ckpt` if present. Returns (n, hist) or (None, hist) at the deadline."""
    N = n.shape[0]; dt = 0.6 * h * h
    fixed = np.ascontiguousarray(fixed_mask(N).astype(np.uint8).ravel())
    n = np.ascontiguousarray(n, dtype=np.float64).copy(); v = np.zeros_like(n); it = 0
    E, g = energy_grad(n, h, gamma)
    hist = [E]
    if ckpt and os.path.exists(ckpt):
        z = np.load(ckpt)
        n = np.ascontiguousarray(z["n"]); v = np.ascontiguousarray(z["v"]); it = int(z["it"]); hist = z["hist"].tolist()
        E, g = energy_grad(n, h, gamma)
        log(f"resumed from {ckpt} at step {it}, E {E:.13f} (stored {hist[-1]:.13f})")
    E_old = np.array([hist[-1]]); t0 = time.time()
    P = _pbuf(N)

    def save(k):
        tmp = ckpt + ".tmp.npz"
        np.savez(tmp, n=n, v=v, it=k, hist=np.array(hist)); os.replace(tmp, ckpt)

    chunk = 50
    while it < steps:
        k = min(chunk, steps - it, every - it % every)
        hb = np.empty(k)
        _lib.v12_flow(_ptr(n), _ptr(v), _ptr(g), _ptr(P), fixed.ctypes.data_as(_U8), N, h, 1.0, gamma, 1, dt, k,
                      _ptr(E_old), _ptr(hb))
        hist.extend(hb.tolist()); it += k
        if it % 100 == 0:
            log(f"step {it} E {hist[-1]:.13f} wall {time.time() - t0:.0f}s")
        if ckpt and it % every == 0:
            save(it)
        if deadline and time.time() > deadline and it < steps:
            if ckpt:
                save(it)
            log(f"deadline reached at step {it}; checkpoint saved")
            return None, hist
    return n, hist


# ---------------- Block L ----------------
def shift_x(n1, cells):
    """n(x) = n1(x - cells h) along the first spatial axis, e3 filled in."""
    out = np.empty_like(n1); out[...] = E3
    if cells > 0:
        out[cells:] = n1[:-cells]
    elif cells < 0:
        out[:cells] = n1[-cells:]
    else:
        out[...] = n1
    return out


def ansatz(n1, h, d, theta, X):
    """normalize(n1(x - d/2) + g(theta) n1(x + d/2) - e3), fixed layers e3. n1 site-major."""
    k = int(round(d / (2 * h)))
    if abs(2 * k * h - d) > 1e-9:
        raise ValueError("d/2 must be a whole number of cells")
    G = oct12.rotation(X, theta)
    n = shift_x(n1, k) + shift_x(n1, -k) @ G.T - E3
    n /= np.sqrt((n * n).sum(-1))[..., None]
    n[fixed_mask(n1.shape[0])] = E3
    return n


# ---------------- Round 11 meat operator ----------------
class MeatOp:
    """H w = (J w)_meat - lam w on non-fixed sites, lam = n0 . grad E(n0); w: (N, N, N, 4) meat field (site-major).
    omega^2 = eig(H) / (2 NORM h^3)."""

    def __init__(self, n0, h, gamma=4.0, variant="A"):
        self.n0 = np.ascontiguousarray(n0); self.h = h; self.gamma = gamma; self.variant = variant
        N = n0.shape[0]; self.N = N; self.fixed = fixed_mask(N); self.wgt = NORM * h ** 3
        E, g = energy_grad(self.n0, h, gamma, variant=variant)
        self.E0 = E; self.grad0 = g
        self.lam = (self.n0 * g).sum(-1); self.lam[self.fixed] = 0.0
        self.meat_grad_max = float(np.abs(g[..., 3:]).max())

    def apply(self, w):
        full = np.zeros(self.n0.shape); full[..., 3:] = w
        full[self.fixed] = 0.0
        Jw, _ = jvp(self.n0, full, self.h, self.gamma, variant=self.variant)
        out = Jw[..., 3:] - self.lam[..., None] * w
        out[self.fixed] = 0.0
        return out
