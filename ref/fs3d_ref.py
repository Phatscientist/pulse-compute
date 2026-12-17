"""Round 10 reference: 3D Faddeev-Skyrme model on a cubic lattice (Claude).

Executable form of round10_directive.md sections 2-3 for 3D runs. GM10 compares agent code with values from here.

Grid        sites x_k = (k - (N-1)/2) h, k = 0..N-1, in each of x, y, z. L = (N-1) h / 2.
Fixed       the outer 2 layers on every face are held at the vacuum e3.
Energy      E = NORM sum_sites h^3 [ e2 + e4 + mu2 (1 - n3) ],  NORM = 1/(32 sqrt(2) pi^2),  mu2 = 2 mu^2
            e2 = sum_{i=1..3} |n(s + e_i) - n(s)|^2 / h^2   (each forward link counted once, links inside the grid)
            e4 = sum_{i<j} |D_i n x D_j n|^2,  D_i central difference, set to 0 on the outermost layer
Kinetic     K = NORM h^3 sum |dn/dt|^2;  H = E + K.  Per-site metric weight w = NORM h^3.
Motion      dn/dt = v,  dv/dt = -(1/(2 w)) P_n dE/dn - |v|^2 n.
"""
import numpy as np

NORM = 1.0 / (32.0 * np.sqrt(2.0) * np.pi ** 2)
E3 = np.array([0.0, 0.0, 1.0])


class Lattice3D:
    def __init__(self, N, h, mu=0.0):
        self.N, self.h, self.mu = int(N), float(h), float(mu)
        c = (np.arange(self.N) - (self.N - 1) / 2.0) * self.h
        self.c = c
        self.x, self.y, self.z = np.meshgrid(c, c, c, indexing='ij')
        self.L = (self.N - 1) * self.h / 2.0
        f = np.zeros((self.N,) * 3, bool)
        f[:2] = f[-2:] = True; f[:, :2] = f[:, -2:] = True; f[:, :, :2] = f[:, :, -2:] = True
        self.fixed = f
        self.w = NORM * self.h ** 3
        self.mu2 = 2.0 * self.mu ** 2

    def D(self, f, a):
        """central difference along spatial axis a (0, 1, 2) of a (3, N, N, N) field; 0 on the outermost layer."""
        g = np.zeros_like(f); ax = a + 1
        sc = [slice(None)] * 4; sp = list(sc); sm = list(sc)
        sc[ax] = slice(1, -1); sp[ax] = slice(2, None); sm[ax] = slice(0, -2)
        g[tuple(sc)] = (f[tuple(sp)] - f[tuple(sm)]) / (2 * self.h)
        return g

    def DT(self, g, a):
        """exact adjoint of D (sum_s g . D f = sum_s f . DT g)."""
        out = np.zeros_like(g); ax = a + 1; h = self.h
        gi = g.copy(); idx = [slice(None)] * 4
        idx[ax] = 0; gi[tuple(idx)] = 0.0; idx[ax] = -1; gi[tuple(idx)] = 0.0     # D is zero on outer layer
        sc = [slice(None)] * 4; sp = list(sc); sm = list(sc)
        sc[ax] = slice(1, -1); sp[ax] = slice(2, None); sm[ax] = slice(0, -2)
        out[tuple(sc)] += (gi[tuple(sm)] - gi[tuple(sp)]) / (2 * h)
        idx = [slice(None)] * 4; idx[ax] = 0; i1 = list(idx); i1[ax] = 1
        out[tuple(idx)] += -gi[tuple(i1)] / (2 * h)
        idx[ax] = -1; i2 = list(idx); i2[ax] = -2
        out[tuple(idx)] += gi[tuple(i2)] / (2 * h)
        return out

    def densities(self, n):
        """per-site energies (already x NORM h^3): e2 split half to each end of every link, e4, e0."""
        h = self.h; s = NORM * h ** 3
        e2 = np.zeros((self.N,) * 3)
        for a in range(3):
            d = ((np.diff(n, axis=a + 1)) ** 2).sum(0) / h ** 2
            sl0 = [slice(None)] * 3; sl1 = list(sl0); sl0[a] = slice(0, -1); sl1[a] = slice(1, None)
            e2[tuple(sl0)] += 0.5 * d; e2[tuple(sl1)] += 0.5 * d
        Dn = [self.D(n, a) for a in range(3)]
        e4 = np.zeros_like(e2)
        for i in range(3):
            for j in range(i + 1, 3):
                cr = np.cross(Dn[i], Dn[j], axis=0); e4 += (cr * cr).sum(0)
        e0 = self.mu2 * (1.0 - n[2])
        return dict(e2=s * e2, e4=s * e4, e0=s * e0)

    def parts(self, n):
        d = self.densities(n)
        return dict(E2=float(d['e2'].sum()), E4=float(d['e4'].sum()), E0=float(d['e0'].sum()))

    def energy(self, n):
        p = self.parts(n); return p['E2'] + p['E4'] + p['E0']

    def grad(self, n):
        h = self.h; s = NORM * h ** 3
        g = np.zeros_like(n)
        for a in range(3):
            d = np.diff(n, axis=a + 1) / (h * h)
            sl0 = [slice(None)] * 4; sl1 = list(sl0); sl0[a + 1] = slice(0, -1); sl1[a + 1] = slice(1, None)
            g[tuple(sl1)] += 2 * d; g[tuple(sl0)] -= 2 * d
        Dn = [self.D(n, a) for a in range(3)]
        sq = [(d * d).sum(0) for d in Dn]
        for i in range(3):
            G = np.zeros_like(n)
            for j in range(3):
                if j == i:
                    continue
                G += 2 * (Dn[i] * sq[j] - (Dn[i] * Dn[j]).sum(0) * Dn[j])
            g += self.DT(G, i)
        g[2] -= self.mu2
        return s * g

    def project(self, n, v):
        return v - (v * n).sum(0) * n

    def vacuum_fix(self, n):
        n[:, self.fixed] = E3[:, None]
        return n


# ---------- Hopf charge (Whitehead, FFT Coulomb gauge, unpadded) ----------
def hopf_whitehead(Lt, n):
    """F_ij = n . (D_i n x D_j n); B = (F_yz, F_zx, F_xy); A_k = i (k x B_k) / |k|^2 (k = 0 mode set to 0);
    Q_W = (1 / 16 pi^2) sum_s A . B h^3. Periodic FFT on the N^3 grid, no padding."""
    h = Lt.h; Dn = [Lt.D(n, a) for a in range(3)]
    F = lambda i, j: (n * np.cross(Dn[i], Dn[j], axis=0)).sum(0)
    B = np.stack([F(1, 2), F(2, 0), F(0, 1)])
    k = 2 * np.pi * np.fft.fftfreq(Lt.N, d=h)
    kx, ky, kz = np.meshgrid(k, k, k, indexing='ij'); k2 = kx * kx + ky * ky + kz * kz; k2[0, 0, 0] = 1.0
    Bk = np.fft.fftn(B, axes=(1, 2, 3))
    Ak = 1j * np.stack([ky * Bk[2] - kz * Bk[1], kz * Bk[0] - kx * Bk[2], kx * Bk[1] - ky * Bk[0]]) / k2
    Ak[:, 0, 0, 0] = 0.0
    A = np.fft.ifftn(Ak, axes=(1, 2, 3)).real
    return float((A * B).sum() * h ** 3 / (16 * np.pi ** 2))


# ---------- initial data ----------
def ward_field(Lt, scale=1.0, m=1, mirror=False):
    """Ward Q = 1 map in 3D, lengths x scale; m = 2 doubles the azimuthal phase (|Q| = 2); mirror = True reflects
    space (z -> -z), which reverses the sign of Q. (Reflecting the TARGET, e.g. conjugating W, does NOT change Q:
    the Hopf invariant is quadratic in the target degree.) W = rho e^{i m phi} / (f(r) + i z), f as in ax_ref."""
    x, y, z = Lt.x / scale, Lt.y / scale, Lt.z / scale
    r = np.sqrt(x * x + y * y + z * z); rho = np.sqrt(x * x + y * y); ph = np.arctan2(y, x)
    f = 0.453 * (r - 0.878) * (r * r + 0.705 * r + 1.415)
    W = rho * np.exp(1j * m * ph) / (f + 1j * (-z if mirror else z))
    a2 = np.abs(W) ** 2
    n = np.stack([2 * W.real / (1 + a2), 2 * W.imag / (1 + a2), (1 - a2) / (1 + a2)])
    return Lt.vacuum_fix(n)


def untwisted_ring3d(Lt, R0=0.75, w=0.58):
    rho = np.sqrt(Lt.x ** 2 + Lt.y ** 2); ph = np.arctan2(Lt.y, Lt.x)
    T = np.pi * rho ** 2 / (rho ** 2 + 0.01) * np.exp(-((rho - R0) ** 2 + Lt.z ** 2) / (2 * w * w))
    n = np.stack([np.sin(T) * np.cos(ph), np.sin(T) * np.sin(ph), np.cos(T)])
    return Lt.vacuum_fix(n)


def from_axial(Lt, Mx, Nax):
    """Build a 3D field from an axial solution: n1 + i n2 = e^{i m phi}(N1 + i N2), n3 = N3, with N(rho, z) taken by
    the same bilinear rule as ax_ref.resample (lam = 1) at rho = sqrt(x^2 + y^2), z."""
    rho = np.sqrt(Lt.x ** 2 + Lt.y ** 2); ph = np.arctan2(Lt.y, Lt.x)
    fi = rho / Mx.D - 0.5; fj = (Lt.z + Mx.Zb) / Mx.D - 0.5
    i0 = np.floor(fi).astype(int); j0 = np.floor(fj).astype(int); ti = fi - i0; tj = fj - j0
    def get(ii, jj):
        out = np.zeros((3,) + ii.shape); out[2] = 1.0
        ok = (ii >= -1) & (ii <= Mx.Nr - 1) & (jj >= 0) & (jj <= Mx.Nz - 1)
        val = Nax[:, np.clip(ii, 0, Mx.Nr - 1), np.clip(jj, 0, Mx.Nz - 1)]
        val = np.where((ii == -1)[None], Mx.P[:, :, None, None] * val, val)
        return np.where(ok[None], val, out)
    N = ((1 - ti) * (1 - tj))[None] * get(i0, j0) + (ti * (1 - tj))[None] * get(i0 + 1, j0) \
        + ((1 - ti) * tj)[None] * get(i0, j0 + 1) + (ti * tj)[None] * get(i0 + 1, j0 + 1)
    N /= np.sqrt((N * N).sum(0))
    c, s = np.cos(Mx.m * ph), np.sin(Mx.m * ph)
    n = np.stack([c * N[0] - s * N[1], s * N[0] + c * N[1], N[2]])
    return Lt.vacuum_fix(n)


# ---------- kicks ----------
def squeeze(Lt, n, lam):
    """n_new(x) = n(x / lam): trilinear interpolation of the 3 components on the grid; outside the grid e3;
    renormalise; fixed layers e3."""
    fi = [(c / lam) / Lt.h + (Lt.N - 1) / 2.0 for c in (Lt.x, Lt.y, Lt.z)]
    i0 = [np.floor(f).astype(int) for f in fi]; t = [f - i for f, i in zip(fi, i0)]
    out = np.zeros_like(n)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                ii, jj, kk = i0[0] + dx, i0[1] + dy, i0[2] + dz
                wgt = (t[0] if dx else 1 - t[0]) * (t[1] if dy else 1 - t[1]) * (t[2] if dz else 1 - t[2])
                ok = (ii >= 0) & (ii < Lt.N) & (jj >= 0) & (jj < Lt.N) & (kk >= 0) & (kk < Lt.N)
                val = n[:, np.clip(ii, 0, Lt.N - 1), np.clip(jj, 0, Lt.N - 1), np.clip(kk, 0, Lt.N - 1)]
                val = np.where(ok[None], val, E3[:, None, None, None])
                out += wgt[None] * val
    out /= np.sqrt((out * out).sum(0))
    return Lt.vacuum_fix(out)


def shake(Lt, n, KE_target):
    """Deterministic 'shake' velocity:
    xi = (sin(2.1 y + 0.3) cos(1.7 z), sin(1.9 z + 1.1) cos(2.3 x), sin(2.2 x + 0.7) cos(1.6 y)) * exp(-|x|^2 / 4.5);
    v0 = P_n xi; remove the three translation zero modes t_i = P_n D_i n by metric-orthogonal projection
    (Gram system over free sites); v = A v0 with A > 0 chosen so that K = NORM h^3 sum |v|^2 = KE_target;
    fixed sites v = 0."""
    x, y, z = Lt.x, Lt.y, Lt.z
    env = np.exp(-(x * x + y * y + z * z) / 4.5)
    xi = np.stack([np.sin(2.1 * y + 0.3) * np.cos(1.7 * z), np.sin(1.9 * z + 1.1) * np.cos(2.3 * x),
                   np.sin(2.2 * x + 0.7) * np.cos(1.6 * y)]) * env
    v = Lt.project(n, xi); v[:, Lt.fixed] = 0.0
    T = [Lt.project(n, Lt.D(n, a)) for a in range(3)]
    for t in T:
        t[:, Lt.fixed] = 0.0
    G = np.array([[(T[i] * T[j]).sum() for j in range(3)] for i in range(3)])
    b = np.array([(T[i] * v).sum() for i in range(3)])
    c = np.linalg.solve(G, b)
    v = v - sum(ci * t for ci, t in zip(c, T))
    K0 = Lt.w * (v * v).sum()
    return v * np.sqrt(KE_target / K0)


# ---------- stepping ----------
def geodesic_drift(n, v, dt):
    sp = np.sqrt((v * v).sum(0)); th = dt * sp
    u = v / np.where(sp > 0, sp, 1.0)
    c, s = np.cos(th), np.sin(th)
    n2 = n * c + u * s; v2 = (-n * s + u * c) * sp
    n2 = n2 / np.sqrt((n2 * n2).sum(0))
    return n2, v2


def accel(Lt, n):
    a = -Lt.project(n, Lt.grad(n)) / (2 * Lt.w)
    a[:, Lt.fixed] = 0.0
    return a


def relax(Lt, n, dt, max_steps=200000, min_steps=3000, window=1000, tol=1e-11):
    v = np.zeros_like(n); E_old = Lt.energy(n); hist = [E_old]
    for it in range(1, max_steps + 1):
        v = v + dt * accel(Lt, n)
        n, v = geodesic_drift(n, v, dt)
        v = Lt.project(n, v); v[:, Lt.fixed] = 0.0
        E = Lt.energy(n)
        if E > E_old:
            v[:] = 0.0
        E_old = E; hist.append(E)
        if it >= min_steps and it > window and hist[-window - 1] - E < tol * E:
            break
    return n, it, E_old


def sponge_damp(Lt, dt, width=2.0, gamma0=6.0):
    r = np.sqrt(Lt.x ** 2 + Lt.y ** 2 + Lt.z ** 2); r_s = Lt.L - width
    gam = np.where(r > r_s, gamma0 * ((r - r_s) / width) ** 2, 0.0)
    return np.exp(-gam * dt / 2)


def step(Lt, n, v, a, dt, damp):
    k0 = Lt.w * (v * v).sum(); v = v * damp; dA = k0 - Lt.w * (v * v).sum()
    v = v + 0.5 * dt * a
    n, v = geodesic_drift(n, v, dt)
    a = accel(Lt, n)
    v = v + 0.5 * dt * a
    v = Lt.project(n, v); v[:, Lt.fixed] = 0.0
    k0 = Lt.w * (v * v).sum(); v = v * damp; dA += k0 - Lt.w * (v * v).sum()
    return n, v, a, float(dA)


# ---------- measures ----------
def core_stats(Lt, n):
    """sites with n3 < 0: V- = count h^3; centroid c; R_g = rms distance from c; a = sqrt(V- / (2 pi^2 R_g));
    a_cells = a / h."""
    m = n[2] < 0
    if not m.any():
        return None
    V = float(m.sum() * Lt.h ** 3)
    cx, cy, cz = (float(q[m].mean()) for q in (Lt.x, Lt.y, Lt.z))
    Rg = float(np.sqrt(((Lt.x[m] - cx) ** 2 + (Lt.y[m] - cy) ** 2 + (Lt.z[m] - cz) ** 2).mean()))
    a = float(np.sqrt(V / (2 * np.pi ** 2 * Rg)))
    return dict(V=V, c=[cx, cy, cz], R_g=Rg, a=a, a_cells=a / Lt.h)


def energy_in_sphere(Lt, n, v, radius, c):
    d = Lt.densities(n); e = d['e2'] + d['e4'] + d['e0'] + Lt.w * (v * v).sum(0)
    inside = (Lt.x - c[0]) ** 2 + (Lt.y - c[1]) ** 2 + (Lt.z - c[2]) ** 2 <= radius ** 2
    return float(e[inside].sum())


def virial(p):
    return p['E2'] - p['E4'] + 3 * p['E0']
