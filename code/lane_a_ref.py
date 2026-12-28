"""Round 11 reference, Lane A (Claude): the meat-block Hessian of a core-plane knot in the S^6 (Im O) Faddeev-Skyrme
model. Specification: PREREG_11_claude.md, Lane A, and round11_directive.md section 2.

Im O components 0..6 = e1..e7 (Cayley-Dickson (a,b)(c,d) = (ac - conj(d) b, da + b conj(c)); e1, e2, e3 = core i, j, k;
e4..e7 = meat l, il, jl, kl). A core-plane field n0 = (n1, n2, n3, 0, 0, 0, 0); perturbations w live in the meat
(components 3..6). Lattice, D, DT, NORM, mu2 exactly as Round 10's fs3d_ref.

Energy  E = NORM sum h^3 [ e2 + e4 + gamma e_X + mu2 (1 - n3) ],  e4 = sum_{i<j} |D_i n ^ D_j n|^2,
        e_X = sum_{i<j} G(n, D_i n, D_j n),  G(x, y, z) = |x^y^z|^2 - Phi(x, y, z)^2,
        Phi = phi (phi(x,y,z) = <x, y x z>, octonionic, variant "A") or phi0 = det of core parts (variant "F").
Second variation at n0 along meat w (all first-order terms vanish):
        E(n0 sqrt(1-|w|^2) + w) = E0 + NORM h^3 Q(w) - 1/2 sum_s lam_s |w_s|^2 + O(w^4),  lam = n0 . dE/dn (Euclidean)
        Q = Q2 + Q4 + gamma QX;  Q2 = sum_links |dw|^2 / h^2;
        Q4 = sum_{i<j} A_i |D_j w|^2 + A_j |D_i w|^2 - 2 T_ij (D_i w . D_j w),  A_i = |D_i n0|^2, T_ij = D_i n0 . D_j n0
        QX = sum_{i<j} [ sum_pq adj(G0)_pq (d_p . d_q) - 2 phi00 S ],  (d_x, d_y, d_z) = (w, D_i w, D_j w),
             G0 = Gram(n0, D_i n0, D_j n0), phi00 = det(n0, D_i n0, D_j n0),
             S = <z0, w x a> + <y0, b x w> + <x0, a x b> for "A" (a = D_i w, b = D_j w), S = 0 for "F".
Operator  H w = NORM h^3 grad_w Q(w) - lam w  (on non-fixed sites);  omega^2 = eig(H) / (2 NORM h^3).
"""
import numpy as np

NORM = 1.0 / (32.0 * np.sqrt(2.0) * np.pi ** 2)


# ---------------- octonions ----------------
def _qmul(a, b):
    a0, a1, a2, a3 = a; b0, b1, b2, b3 = b
    return np.array([a0*b0 - a1*b1 - a2*b2 - a3*b3, a0*b1 + a1*b0 + a2*b3 - a3*b2,
                     a0*b2 - a1*b3 + a2*b0 + a3*b1, a0*b3 + a1*b2 - a2*b1 + a3*b0])


def omul(X, Y):
    qc = np.array([1, -1, -1, -1])
    a, b, c, d = X[:4], X[4:], Y[:4], Y[4:]
    return np.concatenate([_qmul(a, c) - _qmul(qc * d, b), _qmul(d, a) + _qmul(b, qc * c)])


def cross_tensor():
    """C[a, b, c] = <e_c, e_a x e_b> on Im O (7 x 7 x 7), x y = Im(x y) for imaginary x, y."""
    C = np.zeros((7, 7, 7))
    E = np.eye(8)
    for a in range(7):
        for b in range(7):
            C[a, b] = omul(E[a + 1], E[b + 1])[1:] if a != b else 0.0
    return C


CROSS = cross_tensor()
CORE, MEAT = slice(0, 3), slice(3, 7)
# meat x meat -> core, core x meat -> meat, meat x core -> meat
C_MM = CROSS[3:, 3:, :3]          # (4, 4, 3)
C_CM = CROSS[:3, 3:, 3:]          # (3, 4, 4): core x meat -> meat
C_MC = CROSS[3:, :3, 3:]          # (4, 3, 4): meat x core -> meat


# ---------------- lattice ops (Round 10 conventions) ----------------
class Lat:
    def __init__(self, N, h, mu=1.0):
        self.N, self.h, self.mu = int(N), float(h), float(mu)
        self.mu2 = 2.0 * mu * mu
        f = np.zeros((self.N,) * 3, bool)
        f[:2] = f[-2:] = True; f[:, :2] = f[:, -2:] = True; f[:, :, :2] = f[:, :, -2:] = True
        self.fixed = f; self.free = ~f
        self.w = NORM * self.h ** 3

    def D(self, f, a):
        g = np.zeros_like(f); ax = a + 1
        sc = [slice(None)] * 4; sp = list(sc); sm = list(sc)
        sc[ax] = slice(1, -1); sp[ax] = slice(2, None); sm[ax] = slice(0, -2)
        g[tuple(sc)] = (f[tuple(sp)] - f[tuple(sm)]) / (2 * self.h)
        return g

    def DT(self, g, a):
        out = np.zeros_like(g); ax = a + 1; h = self.h
        gi = g.copy(); idx = [slice(None)] * 4
        idx[ax] = 0; gi[tuple(idx)] = 0.0; idx[ax] = -1; gi[tuple(idx)] = 0.0
        sc = [slice(None)] * 4; sp = list(sc); sm = list(sc)
        sc[ax] = slice(1, -1); sp[ax] = slice(2, None); sm[ax] = slice(0, -2)
        out[tuple(sc)] += (gi[tuple(sm)] - gi[tuple(sp)]) / (2 * h)
        idx = [slice(None)] * 4; idx[ax] = 0; i1 = list(idx); i1[ax] = 1
        out[tuple(idx)] += -gi[tuple(i1)] / (2 * h)
        idx[ax] = -1; i2 = list(idx); i2[ax] = -2
        out[tuple(idx)] += gi[tuple(i2)] / (2 * h)
        return out

    def grad3(self, n):
        """Euclidean dE/dn of Round 10's energy (e2 + e4 + e0) for a field of any component count (e3 = index 2)."""
        h = self.h; s = NORM * h ** 3; g = np.zeros_like(n)
        for a in range(3):
            d = np.diff(n, axis=a + 1) / (h * h)
            sl0 = [slice(None)] * 4; sl1 = list(sl0); sl0[a + 1] = slice(0, -1); sl1[a + 1] = slice(1, None)
            g[tuple(sl1)] += 2 * d; g[tuple(sl0)] -= 2 * d
        Dn = [self.D(n, a) for a in range(3)]; sq = [(d * d).sum(0) for d in Dn]
        for i in range(3):
            G = np.zeros_like(n)
            for j in range(3):
                if j != i:
                    G += 2 * (Dn[i] * sq[j] - (Dn[i] * Dn[j]).sum(0) * Dn[j])
            g += self.DT(G, i)
        g[2] -= self.mu2
        return s * g


PAIRS = ((0, 1), (0, 2), (1, 2))


def _det3(x, y, z):
    return (x[0] * (y[1] * z[2] - y[2] * z[1]) - x[1] * (y[0] * z[2] - y[2] * z[0]) + x[2] * (y[0] * z[1] - y[1] * z[0]))


class MeatHessian:
    """H acting on meat perturbations w of shape (m, N, N, N), m = 4 (variant A, or any) or m = 1 (S6-0 / S6-F only:
    the O(4)-scalar block)."""

    def __init__(self, lat, n0, variant="0", gamma=0.0):
        assert variant in ("0", "A", "F")
        self.L, self.n0, self.variant, self.gamma = lat, n0, variant, float(gamma)
        Dn = [lat.D(n0, a) for a in range(3)]
        self.Dn = Dn
        self.A = [(d * d).sum(0) for d in Dn]
        self.T = {(i, j): (Dn[i] * Dn[j]).sum(0) for i, j in PAIRS}
        g = lat.grad3(n0)
        self.lam = (n0 * g).sum(0)                     # n0 . dE/dn  (e_X contributes 0 at n0)
        self.lam[lat.fixed] = 0.0
        if variant in ("A", "F") and self.gamma != 0.0:
            self.adj, self.phi00 = {}, {}
            for i, j in PAIRS:
                V = (n0, Dn[i], Dn[j])
                G0 = np.array([[(V[p] * V[q]).sum(0) for q in range(3)] for p in range(3)])   # (3,3,N,N,N)
                adj = np.empty_like(G0)
                for p in range(3):
                    for q in range(3):
                        r = [k for k in range(3) if k != q]; c = [k for k in range(3) if k != p]
                        minor = G0[r[0], c[0]] * G0[r[1], c[1]] - G0[r[0], c[1]] * G0[r[1], c[0]]
                        adj[p, q] = (-1) ** (p + q) * minor
                self.adj[(i, j)] = adj
                self.phi00[(i, j)] = _det3(n0, Dn[i], Dn[j])

    # cross products between a core vector field c (3,...) and a meat field u (4,...), and meat x meat
    @staticmethod
    def _mc(u, c):          # meat x core -> meat
        return np.einsum('abc,a...,b...->c...', C_MC, u, c, optimize=True)

    @staticmethod
    def _cm(c, u):          # core x meat -> meat
        return np.einsum('abc,a...,b...->c...', C_CM, c, u, optimize=True)

    @staticmethod
    def _mm(u, v):          # meat x meat -> core
        return np.einsum('abc,a...,b...->c...', C_MM, u, v, optimize=True)

    def Q(self, w):
        """the quadratic form Q(w) (summed over sites, without NORM h^3)."""
        L = self.L; h = L.h
        q = 0.0
        for a in range(3):
            q += (np.diff(w, axis=a + 1) ** 2).sum() / h ** 2
        Dw = [L.D(w, a) for a in range(3)]
        for i, j in PAIRS:
            ai, bj = Dw[i], Dw[j]
            q += (self.A[i] * (bj * bj).sum(0) + self.A[j] * (ai * ai).sum(0) - 2 * self.T[(i, j)] * (ai * bj).sum(0)).sum()
            if self.variant in ("A", "F") and self.gamma != 0.0:
                d = (w, ai, bj); adj = self.adj[(i, j)]
                gx = sum(adj[p, r] * (d[p] * d[r]).sum(0) for p in range(3) for r in range(3)).sum()
                if self.variant == "A":
                    x0, y0, z0 = self.n0[:3], self.Dn[i][:3], self.Dn[j][:3]
                    S = (z0 * self._mm(w, ai)).sum(0) + (y0 * self._mm(bj, w)).sum(0) + (x0 * self._mm(ai, bj)).sum(0)
                    gx -= 2 * (self.phi00[(i, j)] * S).sum()
                q += self.gamma * gx
        return q

    def gradQ(self, w):
        L = self.L; h = L.h
        g = np.zeros_like(w)
        for a in range(3):
            d = np.diff(w, axis=a + 1) / (h * h)
            sl0 = [slice(None)] * 4; sl1 = list(sl0); sl0[a + 1] = slice(0, -1); sl1[a + 1] = slice(1, None)
            g[tuple(sl1)] += 2 * d; g[tuple(sl0)] -= 2 * d
        Dw = [L.D(w, a) for a in range(3)]
        ga = [np.zeros_like(w) for _ in range(3)]          # dQ/d(D_a w)
        for i, j in PAIRS:
            ai, bj = Dw[i], Dw[j]
            ga[i] += 2 * self.A[j] * ai - 2 * self.T[(i, j)] * bj
            ga[j] += 2 * self.A[i] * bj - 2 * self.T[(i, j)] * ai
            if self.variant in ("A", "F") and self.gamma != 0.0:
                gm = self.gamma; d = (w, ai, bj); adj = self.adj[(i, j)]
                dd = [2 * sum(adj[p, r] * d[r] for r in range(3)) for p in range(3)]
                if self.variant == "A":
                    x0, y0, z0 = self.n0[:3], self.Dn[i][:3], self.Dn[j][:3]
                    f = self.phi00[(i, j)]
                    # S = <z0, w x a> + <y0, b x w> + <x0, a x b>
                    dd[0] = dd[0] - 2 * f * (self._mc(ai, z0) + self._cm(y0, bj))
                    dd[1] = dd[1] - 2 * f * (self._cm(z0, w) + self._mc(bj, x0))
                    dd[2] = dd[2] - 2 * f * (self._mc(w, y0) + self._cm(x0, ai))
                g += gm * dd[0]; ga[i] += gm * dd[1]; ga[j] += gm * dd[2]
        for a in range(3):
            g += L.DT(ga[a], a)
        return g

    def apply(self, w):
        L = self.L
        out = L.w * self.gradQ(w) - self.lam * w
        out[:, L.fixed] = 0.0
        return out


# ---------------- full energy of a 7-component field (for gate GA2) ----------------
def energy7(lat, n, variant="0", gamma=0.0):
    L = lat; h = L.h; s = NORM * h ** 3
    e = 0.0
    for a in range(3):
        e += (np.diff(n, axis=a + 1) ** 2).sum() / h ** 2
    Dn = [L.D(n, a) for a in range(3)]
    for i, j in PAIRS:
        a, b = Dn[i], Dn[j]
        e += ((a * a).sum(0) * (b * b).sum(0) - (a * b).sum(0) ** 2).sum()
        if variant in ("A", "F") and gamma != 0.0:
            V = (n, a, b)
            G0 = np.array([[(V[p] * V[q]).sum(0) for q in range(3)] for p in range(3)])
            gram = (G0[0, 0] * (G0[1, 1] * G0[2, 2] - G0[1, 2] * G0[2, 1]) - G0[0, 1] * (G0[1, 0] * G0[2, 2] - G0[1, 2] * G0[2, 0])
                    + G0[0, 2] * (G0[1, 0] * G0[2, 1] - G0[1, 1] * G0[2, 0]))
            if variant == "A":
                yz = np.einsum('abc,a...,b...->c...', CROSS, a, b, optimize=True)
                Phi = (n * yz).sum(0)
            else:
                Phi = _det3(n[:3], a[:3], b[:3])
            e += gamma * (gram - Phi ** 2).sum()
    e += (L.mu2 * (1.0 - n[2])).sum()
    return s * e


def embed7(n3):
    n = np.zeros((7,) + n3.shape[1:]); n[:3] = n3; return n


class MeatHessianFast(MeatHessian):
    """Same operator as MeatHessian; for variant "A" the core-vector cross-product maps u -> u x c (meat x core ->
    meat) are precomputed as 4x4 matrix fields R(c), using c x u = -(u x c)."""

    def __init__(self, lat, n0, variant="0", gamma=0.0):
        super().__init__(lat, n0, variant, gamma)
        if variant == "A" and self.gamma != 0.0:
            mk = lambda c: np.einsum('abd,b...->ad...', C_MC, c, optimize=True)   # (4, 4, N, N, N)
            self.Rx = mk(n0[:3]); self.Rd = [mk(d[:3]) for d in self.Dn]

    @staticmethod
    def _ap(R, u):
        return np.einsum('ad...,a...->d...', R, u, optimize=True)

    def gradQ(self, w):
        if not (self.variant == "A" and self.gamma != 0.0):
            return super().gradQ(w)
        L = self.L; h = L.h
        g = np.zeros_like(w)
        for a in range(3):
            d = np.diff(w, axis=a + 1) / (h * h)
            sl0 = [slice(None)] * 4; sl1 = list(sl0); sl0[a + 1] = slice(0, -1); sl1[a + 1] = slice(1, None)
            g[tuple(sl1)] += 2 * d; g[tuple(sl0)] -= 2 * d
        Dw = [L.D(w, a) for a in range(3)]
        ga = [np.zeros_like(w) for _ in range(3)]
        gm = self.gamma
        for i, j in PAIRS:
            ai, bj = Dw[i], Dw[j]
            ga[i] += 2 * self.A[j] * ai - 2 * self.T[(i, j)] * bj
            ga[j] += 2 * self.A[i] * bj - 2 * self.T[(i, j)] * ai
            d = (w, ai, bj); adj = self.adj[(i, j)]
            dd = [2 * sum(adj[p, r] * d[r] for r in range(3)) for p in range(3)]
            f = self.phi00[(i, j)]; Rx, Ry, Rz = self.Rx, self.Rd[i], self.Rd[j]
            # u x c = R(c) u ;  c x u = -R(c) u
            dd[0] = dd[0] - 2 * f * (self._ap(Rz, ai) - self._ap(Ry, bj))
            dd[1] = dd[1] - 2 * f * (-self._ap(Rz, w) + self._ap(Rx, bj))
            dd[2] = dd[2] - 2 * f * (self._ap(Ry, w) - self._ap(Rx, ai))
            g += gm * dd[0]; ga[i] += gm * dd[1]; ga[j] += gm * dd[2]
        for a in range(3):
            g += L.DT(ga[a], a)
        return g


# ---------------- full Euclidean gradient of the 7-component energy (for Lane A dynamics, Block AD) ----------------
def grad7(lat, n, variant="0", gamma=0.0):
    """dE/dn (Euclidean, not projected) of energy7. e_X part: with (x, y, z) = (n, D_i n, D_j n) and adj = adj(Gram),
    dG/dx = 2 (adj_xx x + adj_xy y + adj_xz z) - 2 Phi dPhi/dx, cyclic in (x, y, z); dphi/dx = y x z (7D cross),
    dphi0/dx = (y_c x z_c, 0) (core parts, 3D cross); then dE/dn = dG/dx + D_i^T dG/dy + D_j^T dG/dz."""
    L = lat; g = L.grad3(n)
    if variant not in ("A", "F") or gamma == 0.0:
        return g
    s = NORM * L.h ** 3
    Dn = [L.D(n, a) for a in range(3)]
    gx = np.zeros_like(n); gd = [np.zeros_like(n) for _ in range(3)]
    def cr(u, v):
        if variant == "A":
            return np.einsum('abc,a...,b...->c...', CROSS, u, v, optimize=True)
        out = np.zeros_like(u); out[:3] = np.cross(u[:3], v[:3], axis=0); return out
    for i, j in PAIRS:
        V = (n, Dn[i], Dn[j])
        G0 = np.array([[(V[p] * V[q]).sum(0) for q in range(3)] for p in range(3)])
        adj = np.empty_like(G0)
        for p in range(3):
            for q in range(3):
                r = [k for k in range(3) if k != q]; c = [k for k in range(3) if k != p]
                adj[p, q] = (-1) ** (p + q) * (G0[r[0], c[0]] * G0[r[1], c[1]] - G0[r[0], c[1]] * G0[r[1], c[0]])
        yz, zx, xy = cr(V[1], V[2]), cr(V[2], V[0]), cr(V[0], V[1])
        Phi = (V[0] * yz).sum(0)
        dG = [2 * sum(adj[p, q] * V[q] for q in range(3)) - 2 * Phi * dP for p, dP in zip(range(3), (yz, zx, xy))]
        gx += dG[0]; gd[i] += dG[1]; gd[j] += dG[2]
    for a in range(3):
        gx += L.DT(gd[a], a)
    return g + gamma * s * gx
