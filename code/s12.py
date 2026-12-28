"""S12 library, Round 12 (own implementation).

Octonions (Cayley-Dickson (a, b)(c, d) = (ac - conj(d) b, da + b conj(c)) on quaternion pairs), the Lie algebras
g2 > su(3) > u(2) and the broken set b, the C++ kernel wrapper (energy, gradient, Hessian-vector product, flow),
resampling of the stored knot, the product ansatz and the companion projection.
Components 0..6 = e1..e7; e1, e2, e3 core; e4..e7 meat. Lattice x_k = (k - (N-1)/2) h; outer two layers fixed (e3).
"""
import os, ctypes, numpy as np

NORM = 1.0 / (32.0 * np.sqrt(2.0) * np.pi ** 2)
HERE = os.path.dirname(os.path.abspath(__file__))
E3 = np.zeros(7); E3[2] = 1.0


# ---------------------------------------------------------------- octonions
def qmul(p, q):
    """Hamilton product of quaternions (w, x, y, z)."""
    w1, x1, y1, z1 = p; w2, x2, y2, z2 = q
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def qconj(p):
    return np.array([p[0], -p[1], -p[2], -p[3]])


def omul(X, Y):
    """octonion product, X = (a, b), Y = (c, d) as 8-vectors (real part first)."""
    a, b, c, d = X[:4], X[4:], Y[:4], Y[4:]
    return np.concatenate([qmul(a, c) - qmul(qconj(d), b), qmul(d, a) + qmul(b, qconj(c))])


def unit(i):
    """basis octonion e_i, i = 0..7 (0 = real)."""
    v = np.zeros(8); v[i] = 1.0; return v


def cross_table():
    """C[i, j, k] = <e_{k+1}, Im(e_{i+1} e_{j+1})> for i != j (7D cross product on Im O)."""
    C = np.zeros((7, 7, 7))
    for i in range(7):
        for j in range(7):
            if i != j:
                C[i, j] = omul(unit(i + 1), unit(j + 1))[1:]
    return C


CROSS = cross_table()


# ---------------------------------------------------------------- Lie algebras
def deriv_matrix(i, j):
    """D_{a,b}(x) = [[a, b], x] - 3 (a, b, x) with a = e_{i+1}, b = e_{j+1}; 7x7 matrix on Im O."""
    a, b = unit(i + 1), unit(j + 1)
    ab = omul(a, b) - omul(b, a)
    M = np.zeros((7, 7))
    for k in range(7):
        x = unit(k + 1)
        val = (omul(ab, x) - omul(x, ab)) - 3.0 * (omul(omul(a, b), x) - omul(a, omul(b, x)))
        M[:, k] = val[1:]
    return M


def tform(A, B):
    """trace form <A, B> = -tr(A B) / 2."""
    return -0.5 * np.trace(A @ B)


def orthonormal(mats, tol=1e-9):
    """Gram-Schmidt (twice) in the trace form; drops dependent elements."""
    out = []
    for M in mats:
        V = M.copy()
        for _ in range(2):
            for Q in out:
                V = V - tform(Q, V) * Q
        nv = np.sqrt(max(tform(V, V), 0.0))
        if nv > tol:
            out.append(V / nv)
    return out


def kernel_combos(basis, constraint):
    """elements of span(basis) on which the linear map `constraint` (matrix -> vector) vanishes."""
    A = np.array([constraint(M) for M in basis]).T
    U, s, Vt = np.linalg.svd(A)
    rank = int((s > 1e-10 * max(1.0, s[0] if s.size else 1.0)).sum())
    null = Vt[rank:]
    return orthonormal([sum(c * M for c, M in zip(row, basis)) for row in null])


def algebras():
    """returns dict with g2, su3, u2, b (broken), su2, u1 (lists of 7x7 matrices, trace-orthonormal)."""
    g2 = orthonormal([deriv_matrix(i, j) for i in range(7) for j in range(i + 1, 7)])
    su3 = kernel_combos(g2, lambda M: M[:, 2])                       # D e3 = 0
    meat = [3, 4, 5, 6]
    u2 = kernel_combos(su3, lambda M: M[np.ix_(meat, [0, 1])].ravel())   # D e1, D e2 in span(e1, e2, e3)
    # broken set: trace-orthogonal complement of u2 in su3
    comp = []
    for M in su3:
        V = M.copy()
        for Q in u2:
            V = V - tform(Q, V) * Q
        comp.append(V)
    b = orthonormal(comp)
    # centre of u2: element commuting with all of u2
    centre = kernel_combos(u2, lambda M: np.concatenate([(M @ Q - Q @ M).ravel() for Q in u2]))
    u1 = centre
    su2 = []
    for M in u2:
        V = M.copy()
        for Q in u1:
            V = V - tform(Q, V) * Q
        su2.append(V)
    su2 = orthonormal(su2)
    return {"g2": g2, "su3": su3, "u2": u2, "b": b, "su2": su2, "u1": u1}


def derivation_error(mats):
    """max over mats and unit pairs of |D(xy) - D(x) y - x D(y)| (D extended by D e0 = 0)."""
    err = 0.0
    for M in mats:
        D8 = np.zeros((8, 8)); D8[1:, 1:] = M
        for i in range(8):
            for j in range(8):
                x, y = unit(i), unit(j)
                err = max(err, np.abs(D8 @ omul(x, y) - omul(D8 @ x, y) - omul(x, D8 @ y)).max())
    return float(err)


def unit_rotation_generator(M):
    """scale an su(3) element so that its nonzero eigenvalues are +-i."""
    return M / np.abs(np.linalg.eigvals(M).imag).max()


def rotation(M, theta):
    """exp(theta M) for real antisymmetric M (via its eigen-decomposition of i M, Hermitian)."""
    w, V = np.linalg.eigh(1j * M)                 # i M = V diag(w) V^H,  M = -i V diag(w) V^H
    return (V @ np.diag(np.exp(-1j * theta * w)) @ V.conj().T).real


def act(M, f):
    """apply a 7x7 matrix sitewise to a (7, ...) field."""
    return np.tensordot(M, f, axes=(1, 0))


# ---------------------------------------------------------------- kernel
_lib = None
_P = ctypes.POINTER(ctypes.c_double)


def lib():
    global _lib
    if _lib is None:
        L = ctypes.CDLL(os.path.join(HERE, "libs12k.so"))
        L.s12_eg.restype = ctypes.c_double
        L.s12_eg.argtypes = [_P, _P, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, _P]
        L.s12_hv.restype = None
        L.s12_hv.argtypes = [_P, _P, _P, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, _P, _P]
        L.s12_set_cross.argtypes = [_P]
        L.s12_ncross.restype = ctypes.c_int
        L.s12_accel.argtypes = [_P, _P, _P, ctypes.c_int, ctypes.c_double]
        L.s12_update.argtypes = [_P, _P, _P, ctypes.c_int, ctypes.c_double]
        L.s12_comp_gram.argtypes = [_P, _P, _P, _P, ctypes.c_int, _P, _P]
        L.s12_comp_sub.argtypes = [_P, _P, _P, _P, ctypes.c_int, _P]
        C = np.ascontiguousarray(CROSS.ravel())
        L.s12_set_cross(C.ctypes.data_as(_P))
        assert L.s12_ncross() == 42
        _lib = L
    return _lib


def _p(a):
    assert a.dtype == np.float64 and a.flags["C_CONTIGUOUS"]
    return a.ctypes.data_as(_P)


class Kernel:
    """energy / gradient / Hessian-vector product on an N^3 lattice with spacing h; keeps its work arrays."""

    def __init__(self, N, h, mu=1.0, gamma=4.0, variant="A"):
        self.N, self.h, self.mu, self.gamma = int(N), float(h), float(mu), float(gamma)
        self.var = 1 if variant == "A" else 0
        self.M = self.N ** 3
        self.work = np.empty(42 * self.M)
        self.hwork = None

    def eg(self, n, grad=True):
        n = np.ascontiguousarray(n, dtype=np.float64)
        g = np.empty_like(n) if grad else None
        E = lib().s12_eg(_p(n), _p(g) if grad else None, self.N, self.h, self.mu, self.gamma, self.var, _p(self.work))
        return (E, g) if grad else E

    def Df(self):
        """D_a n of the last eg call, shape (3, 7, N, N, N) (a view of the work array)."""
        return self.work[:21 * self.M].reshape(3, 7, self.N, self.N, self.N)

    def hv(self, n, w):
        if self.hwork is None:
            self.hwork = (np.empty(84 * self.M), np.empty(28 * self.M))
        n = np.ascontiguousarray(n, dtype=np.float64); w = np.ascontiguousarray(w, dtype=np.float64)
        out = np.empty_like(n)
        lib().s12_hv(_p(n), _p(w), _p(out), self.N, self.h, self.mu, self.gamma, self.var, _p(self.hwork[0]), _p(self.hwork[1]))
        return out


# ---------------------------------------------------------------- lattice helpers
def coords(N, h):
    return (np.arange(N) - (N - 1) / 2.0) * h


def fixed_mask(N):
    k = np.arange(N); e = (k < 2) | (k > N - 3)
    return e[:, None, None] | e[None, :, None] | e[None, None, :]


def embed7(n3):
    n = np.zeros((7,) + n3.shape[1:]); n[:3] = n3; return n


def trilinear(f, c0, h0, pts):
    """trilinear interpolation of the 3D array f on the uniform grid c0 (spacing h0) at points pts (P, 3);
    points outside [c0[0], c0[-1]] in any coordinate get 0."""
    N0 = f.shape[0]; out = np.zeros(pts.shape[0])
    u = (pts - c0[0]) / h0
    inside = np.all((pts >= c0[0]) & (pts <= c0[-1]), axis=1)
    ui = u[inside]
    i0 = np.clip(np.floor(ui).astype(np.int64), 0, N0 - 2)
    t = ui - i0
    acc = np.zeros(ui.shape[0])
    for dx in (0, 1):
        wx = t[:, 0] if dx else 1.0 - t[:, 0]
        for dy in (0, 1):
            wy = t[:, 1] if dy else 1.0 - t[:, 1]
            for dz in (0, 1):
                wz = t[:, 2] if dz else 1.0 - t[:, 2]
                acc += wx * wy * wz * f[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
    out[inside] = acc
    return out


def resample_knot(path, N, h):
    """stored core-plane knot -> 7-field on N^3 with spacing h: trilinear interpolation of xi = (n1, n2) / (1 + n3),
    xi = 0 (e3) outside the source box; fixed layers e3."""
    z = np.load(path); n3 = np.asarray(z["n"], dtype=np.float64); h0 = float(z["h"]); N0 = n3.shape[1]
    c0 = coords(N0, h0); c = coords(N, h)
    xi = n3[:2] / (1.0 + n3[2])
    out = np.empty((2, N, N, N))
    X, Y = np.meshgrid(c, c, indexing="ij")
    for k in range(N):              # slab by slab along z to keep memory small
        pts = np.stack([X.ravel(), Y.ravel(), np.full(X.size, c[k])], axis=1)
        for q in range(2):
            out[q, :, :, k] = trilinear(xi[q], c0, h0, pts).reshape(N, N)
    r2 = out[0] ** 2 + out[1] ** 2
    n = np.zeros((7, N, N, N))
    n[0] = 2 * out[0] / (1 + r2); n[1] = 2 * out[1] / (1 + r2); n[2] = (1 - r2) / (1 + r2)
    n[:, fixed_mask(N)] = E3[:, None]
    return n


def shift_x(n1, cells):
    """n(x) = n1(x - cells h) along axis x, e3 where nothing is shifted in."""
    out = np.empty_like(n1); out[:] = E3[:, None, None, None]
    if cells > 0: out[:, cells:] = n1[:, :-cells]
    elif cells < 0: out[:, :cells] = n1[:, -cells:]
    else: out[:] = n1
    return out


def product_ansatz(n1, h, d, R):
    """normalize(n1(x - d/2) + R n1(x + d/2) - e3), fixed layers e3. d/2 must be a whole number of cells."""
    k = int(round(d / (2 * h)))
    if abs(2 * k * h - d) > 1e-9:
        raise ValueError("d/2 is not a whole number of cells")
    n = shift_x(n1, k) + act(R, shift_x(n1, -k)) - E3[:, None, None, None]
    n /= np.sqrt((n * n).sum(0))
    n[:, fixed_mask(n1.shape[1])] = E3[:, None]
    return np.ascontiguousarray(n)


# ---------------------------------------------------------------- flow
class Flow:
    """arrested Newton flow (Round 10 stepping): a = -P_n grad E / (2 NORM h^3); v += dt a; geodesic drift; renormalise;
    v projected tangent; v = 0 on fixed sites; v = 0 whenever E rises. dt = 0.6 h^2. Optional companion projection
    of a off the 14 directions (4 broken generators and 3 translations per half-space)."""

    def __init__(self, kern, gens=None):
        self.k = kern; self.wt = NORM * kern.h ** 3; self.dt = 0.6 * kern.h ** 2
        self.gens = None if gens is None else np.ascontiguousarray(np.array(gens, dtype=np.float64))
        self.proj_info = []

    def project(self, n, a):
        N = self.k.N; gram = np.zeros((2, 7, 7)); b = np.zeros((2, 7))
        lib().s12_comp_gram(_p(n), _p(self.k.work), _p(a), _p(self.gens), N, _p(gram), _p(b))
        coef = np.zeros((2, 7)); ranks = []
        for s in range(2):
            # projection onto span{f_k}: Gram-Schmidt in coefficient space (pivoted, drop |f| < 1e-12 after orthogonalisation)
            G = gram[s]; Bm = np.zeros((7, 7)); kept = []      # rows of Bm: coefficients of orthonormal q's in f basis
            for kidx in range(7):
                cvec = np.zeros(7); cvec[kidx] = 1.0
                for _ in range(2):
                    for q in kept:
                        cvec = cvec - (q @ G @ cvec) * q
                nn = np.sqrt(max(cvec @ G @ cvec, 0.0))
                if nn > 1e-12:
                    kept.append(cvec / nn)
            for q in kept:
                coef[s] += (q @ b[s]) * q
            ranks.append(len(kept))
        self.last_ranks = ranks
        lib().s12_comp_sub(_p(n), _p(self.k.work), _p(a), _p(self.gens), N, _p(coef))
        return a

    def run(self, n, steps, state=None, ckpt=None, every=500, deadline=None, log=print, log_every=100):
        """returns (n, hist, done). state = (v, it, hist) to resume. On deadline: checkpoint, done = False."""
        import time
        n = np.ascontiguousarray(n, dtype=np.float64); N = self.k.N
        if state is None:
            v = np.zeros_like(n); it0 = 0; E, g = self.k.eg(n); hist = [E]
        else:
            v, it0, hist = state; v = np.ascontiguousarray(v); hist = list(hist); E, g = self.k.eg(n)
        E_old = hist[-1]; a = np.empty_like(n); t0 = time.time()

        def save(it):
            if ckpt:
                tmp = ckpt + ".tmp.npz"
                np.savez(tmp, n=n, v=v, it=it, hist=np.array(hist)); os.replace(tmp, ckpt)

        for it in range(it0 + 1, steps + 1):
            lib().s12_accel(_p(n), _p(g), _p(a), N, self.wt)
            if self.gens is not None:
                self.project(n, a)
            lib().s12_update(_p(n), _p(v), _p(a), N, self.dt)
            E, g = self.k.eg(n)
            if E > E_old:
                v[:] = 0.0
            E_old = E; hist.append(E)
            if it % every == 0:
                save(it)
            if log and it % log_every == 0:
                log(f"step {it} E {E:.13f} wall {time.time() - t0:.0f}s")
            if deadline is not None and time.time() > deadline and it < steps:
                save(it)
                if log: log(f"deadline at step {it}: checkpoint saved")
                return n, hist, False
        return n, hist, True
