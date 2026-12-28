"""S12 Block G (own implementation): broken generators on a core-plane knot n0, S6-A.

Operator (Round 11 meat Hessian): for a meat perturbation w (components e4..e7, zero on fixed sites)
    H w = [Hess E . w]_meat - lam w,   lam = n0 . grad E (sitewise),   omega^2 = eigenvalues of H / (2 NORM h^3).
Hess E . w is the exact Hessian-vector product of the kernel (dual numbers). This is the second variation of E along
n0 sqrt(1 - |w|^2) + w (the meat part of grad E vanishes on core-plane fields)."""
import time, numpy as np
import s12


def load_knot(path):
    z = np.load(path); n0 = s12.embed7(np.asarray(z["n"], dtype=np.float64)); return np.ascontiguousarray(n0), float(z["h"])


class MeatOp:
    def __init__(self, n0, h, gamma=4.0):
        self.n0, self.h = n0, h; self.N = N = n0.shape[1]
        self.K = s12.Kernel(N, h, 1.0, gamma, "A")
        self.E0, g = self.K.eg(n0)
        self.fixed = s12.fixed_mask(N)
        self.lam = (n0 * g).sum(0); self.lam[self.fixed] = 0.0
        self.meat_grad_max = float(np.abs(g[3:]).max())
        self.wt = s12.NORM * h ** 3
        self.nmv = 0

    def apply(self, wm):
        """wm: (4, N, N, N) meat field (fixed sites must be zero). Returns H wm, zero on fixed sites."""
        W = np.zeros((7,) + wm.shape[1:]); W[3:] = wm
        out = self.K.hv(self.n0, W)[3:] - self.lam * wm
        out[:, self.fixed] = 0.0; self.nmv += 1
        return out

    # interior vector space (non-fixed sites, 4 meat components), scaled so eigenvalues are omega^2
    def to_full(self, x):
        N = self.N; ni = N - 4; w = np.zeros((4, N, N, N)); w[:, 2:-2, 2:-2, 2:-2] = x.reshape(4, ni, ni, ni); return w

    def to_int(self, w):
        return np.ascontiguousarray(w[:, 2:-2, 2:-2, 2:-2]).ravel()

    def mv_scaled(self, x):
        return self.to_int(self.apply(self.to_full(x))) / (2 * self.wt)


def lowest_modes(op, k=8, block=12, tol=1e-6, maxiter=1500, seed=12, log=print, X_start=None, deadline=None, chunk=100):
    """lowest k omega^2 of the meat operator, scipy LOBPCG with a shifted Dirichlet-Laplacian preconditioner."""
    from scipy.sparse.linalg import LinearOperator, lobpcg
    from scipy.fft import dstn, idstn
    N, h = op.N, op.h; ni = N - 4; n = 4 * ni ** 3
    q = np.arange(1, ni + 1); l1 = (2 - 2 * np.cos(np.pi * q / (ni + 1))) / h ** 2
    sym = l1[:, None, None] + l1[None, :, None] + l1[None, None, :] + 1.0

    def prec1(x):
        f = x.reshape(4, ni, ni, ni)
        return np.stack([idstn(dstn(f[c], type=1) / sym, type=1) for c in range(4)]).ravel()

    def mm(X):
        X = np.asarray(X); X2 = X.reshape(n, -1)
        return np.column_stack([op.mv_scaled(X2[:, j]) for j in range(X2.shape[1])])

    def pm(X):
        X = np.asarray(X); X2 = X.reshape(n, -1)
        return np.column_stack([prec1(X2[:, j]) for j in range(X2.shape[1])])

    A = LinearOperator((n, n), matvec=lambda x: op.mv_scaled(np.ravel(x)), matmat=mm, dtype=float)
    Mp = LinearOperator((n, n), matvec=lambda x: prec1(np.ravel(x)), matmat=pm, dtype=float)
    X = np.random.default_rng(seed).normal(size=(n, block))
    if X_start is not None:                       # start vectors (e.g. the broken-generator fields) in the first columns
        X[:, :X_start.shape[1]] = X_start
    t0 = time.time(); total = 0; chunks = []
    while True:
        tc = time.time()
        lv, V, rn = lobpcg(A, X, M=Mp, tol=tol, maxiter=min(chunk, maxiter - total), largest=False, retResidualNormsHistory=True)
        o = np.argsort(lv); lv, V = lv[o], V[:, o]; total += len(rn)
        R = mm(V[:, :k]) - V[:, :k] * lv[:k]
        res = np.linalg.norm(R, axis=0) / np.linalg.norm(V[:, :k], axis=0)
        dtc = time.time() - tc
        chunks.append({"iterations": total, "wall_s": time.time() - t0, "omega2": lv[:k].tolist(), "max_residual": float(res.max())})
        if log: log(f"lobpcg chunk: {total} iterations, {op.nmv} matvecs, {time.time() - t0:.0f}s; omega2 {lv[:k]}; residuals {res}")
        if res.max() <= tol or total >= maxiter:
            break
        if deadline is not None and time.time() + 1.5 * dtc > deadline:
            if log: log("lobpcg: stopping at the wall-clock guard")
            break
        X = V                                       # restart from the current Ritz vectors
    return lv[:k], V[:, :k], res, total, chunks


def principal_angles(A, B):
    Qa, _ = np.linalg.qr(A); Qb, _ = np.linalg.qr(B)
    s = np.linalg.svd(Qa.T @ Qb, compute_uv=False)
    return np.arccos(np.clip(s, -1.0, 1.0))


def measure(path, gamma=4.0, modes=True, log=print, deadline=None):
    t0 = time.time()
    n0, h = load_knot(path); N = n0.shape[1]
    op = MeatOp(n0, h, gamma); wt = op.wt
    A = s12.algebras()
    nrm = lambda f: float(np.sqrt((f * f).sum()))
    ref = nrm(n0)
    out = {"N": N, "h": h, "gamma": gamma, "E0": op.E0, "meat_grad_max": op.meat_grad_max}
    out["dims"] = {k: len(v) for k, v in A.items()}
    out["derivation_err"] = s12.derivation_error(A["g2"])
    out["dims_su3_e3_err"] = float(max(np.abs(M[:, 2]).max() for M in A["su3"]))
    # u(2): SU(2) and U(1) on n0
    su2_core = [nrm(s12.act(M, n0)[:3]) / ref for M in A["su2"]]
    su2_meat = [nrm(s12.act(M, n0)[3:]) / ref for M in A["su2"]]
    u1 = A["u1"][0]
    out["u2"] = {"su2_core_rel": su2_core, "su2_meat_rel": su2_meat,
                 "u1_core_rel": nrm(s12.act(u1, n0)[:3]) / ref, "u1_meat_rel": nrm(s12.act(u1, n0)[3:]) / ref,
                 "u2_meat_rel": [nrm(s12.act(M, n0)[3:]) / ref for M in A["u2"]]}
    # broken generators
    dn = []
    for M in A["b"]:
        f = s12.act(M, n0); f[:, op.fixed] = 0.0; dn.append(f)
    br = []
    for f in dn:
        Hm = op.apply(np.ascontiguousarray(f[3:]))
        br.append({"core_norm_rel": nrm(f[:3]) / nrm(f[3:]), "meat_norm": nrm(f[3:]),
                   "r": nrm(Hm) / (nrm(f[3:]) * 2 * wt),
                   "rayleigh_omega2": float((f[3:] * Hm).sum() / ((f[3:] ** 2).sum() * 2 * wt))})
    out["broken"] = br
    Lam = np.array([[2 * wt * float((a * c).sum()) for c in dn] for a in dn])
    ev = np.linalg.eigvalsh(Lam)
    out["Lambda"] = Lam.tolist(); out["Lambda_eig"] = ev.tolist()
    out["Lambda_spread"] = float((ev.max() - ev.min()) / ev.mean())
    out["octet_gap_3_over_2Lambda"] = float(3.0 / (2.0 * ev.mean()))
    # spatial rotations (x cross grad) and U(1)
    c = s12.coords(N, h); X = np.meshgrid(c, c, c, indexing="ij")
    op.K.eg(n0, grad=False); D = [op.K.Df()[a].copy() for a in range(3)]
    rot = [X[1] * D[2] - X[2] * D[1], X[2] * D[0] - X[0] * D[2], X[0] * D[1] - X[1] * D[0]]
    oth = rot + [s12.act(u1, n0)]
    for f in oth: f[:, op.fixed] = 0.0
    out["Lambda_other_labels"] = ["rot_x", "rot_y", "rot_z", "U1"]
    out["Lambda_other"] = [[2 * wt * float((a * b).sum()) for b in oth] for a in oth]
    out["Lambda_cross"] = [[2 * wt * float((a * b).sum()) for b in dn] for a in oth]
    del D, rot, oth
    if modes:
        B = np.column_stack([op.to_int(np.ascontiguousarray(f[3:])) for f in dn])
        lv, V, res, iters, chunks = lowest_modes(op, log=log, X_start=B / np.linalg.norm(B, axis=0), deadline=deadline)
        ang = principal_angles(B, V[:, :4])
        out["modes"] = {"omega2": lv.tolist(), "residuals": res.tolist(), "iterations": iters,
                        "principal_angles": ang.tolist(), "chunks": chunks,
                        "start": "4 broken-generator fields + 8 random (seed 12); restarts every 100 iterations; stop at max residual 1e-6 or the wall-clock guard"}
    out["wall_s"] = time.time() - t0
    return out
