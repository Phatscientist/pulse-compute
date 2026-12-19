#!/usr/bin/env python3
"""
H1-D reference model: balanced-depletion gravity with a counterflow (Dirac) relay.
Reference implementation for the 8DHD agent pool. Standalone: numpy + scipy.

MODEL (all quantities computed from the actual kept points, not imposed):
  base set   1D Fibonacci chain (cut-and-project, slope 1/phi), density rho0
  capacity   f(x) in (0,1]; a gate keeps a local fraction f of base sites
  gates      window : keep |x_perp - c| < HALF*f          (Kesten-balanced only if f in Z + Z/phi)
             index  : Sturmian rule floor((i+1)f+t)-floor(i f+t) = 1   (balanced for every f)
             mech   : variable-f balanced gate, keep i where floor(F_i + t) increments,
                      F_i = sum_{j<=i} f(x_j)   (discrepancy <= 1 at every scale)
  relay      right mover H_R = -i kappa G,  G_ij = (x_j - x_i) exp(-(x_j-x_i)^2 / 2 l^2)
             continuum dispersion E = c k exp(-k^2 l^2/2), c = kappa rho sqrt(2 pi) l^3 = f
  counterflow Dirac  H = [[H_R, M], [M, -H_R]]  (R = forward/"core", L = backward/"meat")
  mass       M = diag(m_i),  m_i = m0 * sqrt(S_i / S0)   (COHERENT sum: m ~ sqrt(f) = lapse N)
             control: m_i = m0 * S_i / S0                (ADDITIVE sum: m ~ f)
             S_i = sum_{j kept} exp(-(x_i - x_j)^2 / l^2), S0 = mean S_i on the full chain
  clock      rate = (4/pi) |g|, g_j = exp(-(x_j - xc)^2 / 2 l^2)  ->  ~ sqrt(f)
  well       U(x) = U0 exp(-x^2 / 2 w^2),  f = exp(-2U)   (multiplicative depletion)
Effective Hamiltonian this realizes:  H = f c alpha.p + sqrt(f) m c^2 beta, which squares to
  E^2 = N^4 c^2 p^2 + N^2 m^2 c^4 with N = sqrt(f): a Dirac particle in the static
  isotropic metric ds^2 = -N^2 c^2 dt^2 + N^-2 dx^2 (PPN gamma = 1; beta = 1 with f = e^-2U).

PRE-REGISTERED PREDICTIONS (fixed before the first run of this file):
 M1  balance and phi (l = 4 and 12; local exponents vs f = 1; 5 offsets/phases each)
   P1.1 window discrepancy (max over index windows n = 10..300) <= 1.5 at f = phi^-1,
        phi^-2, phi^-3, and >= 1.9 at f = 0.5 and 0.3.
   P1.2 DISCRIMINATING: under the B2 centroid measure (k0 = 1/l) at l = 4, the balance
        hypothesis predicts the window PASSES (|beta/alpha - 2| <= 0.10) at phi^-k;
        the critical-state hypothesis predicts it FAILS as at generic f. Report which.
   P1.3 index rule at f = phi^-1, sqrt2 - 1, 1/e passes the Gaussian-MSD and DOS40
        measures at both l; spread of beta/alpha across those slopes < 0.05
        (no phi preference among balanced gates).
 M2  1D lattice dynamics in a well (l = 3, U0 = 0.35 -> f_min = 0.497, w = 50, mech gate)
   P2.1 massless relay: Shapiro delay / WKB prediction in [0.9, 1.1];
        delay / lapse-only prediction >= 1.5;  reflected weight < 0.05.
   P2.2 CONTROL: single-band Gaussian hopping launched at k0 l = 1 (E needs f >= e^-1/2 =
        0.607 to propagate; f_min = 0.497): reflected weight >= 0.80.
   P2.3 massive Dirac packet released at rest at x0 = w: early acceleration
        a_meas / a_pred in [0.9, 1.1] with coherent mass (a_pred = <f^2 U'>);
        CONTROL with additive mass: a_meas / a_pred in [1.8, 2.2].
 M3  2D effective-Hamiltonian ray tracing around f = exp(-2 r_g / r), r_g = 1
   P3.1 light-like relay H = f|k|: deflection * b / (4 r_g) within 5% of 1 for b >= 50;
        lapse-only H = sqrt(f)|k|: within 5% of 0.5; single-band H = -f exp(-k^2/2) at k = 1:
        negative (repelled).
"""
import time
import numpy as np
from scipy.integrate import solve_ivp

PHI = (1 + 5 ** 0.5) / 2
TH = np.arctan(1 / PHI)
C, S = np.cos(TH), np.sin(TH)
HALF = (C + S) / 2


def chain(L):
    m = np.arange(-int(L) - 5, int(L) + 6)
    xs, ps = [], []
    for dn in (0, 1, 2):
        n = np.ceil((m * S - HALF) / C).astype(np.int64) + dn
        perp = -m * S + n * C
        par = m * C + n * S
        ok = (np.abs(perp) < HALF) & (np.abs(par) < L / 2)
        xs.append(par[ok]); ps.append(perp[ok])
    x, p = np.concatenate(xs), np.concatenate(ps)
    o = np.argsort(x)
    return x[o], p[o]


# ------------------------------------------------------------------ M1
def gate(kind, x, p, f, r, nreal=5):
    if kind == "window":
        c = HALF * (1 - f) * (-0.8 + 1.6 * r / (nreal - 1))
        return np.abs(p - c) < HALF * f
    i = np.arange(len(x))
    t = (r + 0.5) / nreal
    return (np.floor((i + 1) * f + t) - np.floor(i * f + t)) == 1


def discrepancy(keep, ns=(10, 30, 100, 300)):
    f = keep.mean()
    cs = np.concatenate([[0], np.cumsum(keep)])
    return max(np.max(np.abs(cs[n:] - cs[:-n] - f * n)) for n in ns)


def m1_measures(x, ell, T):
    xc = np.linspace(-300, 300, 41)
    clock = (4 / np.pi * np.sqrt(np.exp(-(x[None, :] - xc[:, None]) ** 2 / ell ** 2).sum(1))).mean()
    d = x[None, :] - x[:, None]
    H = -np.exp(-0.5 * (d / ell) ** 2)
    np.fill_diagonal(H, 0.0)
    E, V = np.linalg.eigh(H)
    ts = np.logspace(np.log10(T / 100), np.log10(T), 20)
    ph = np.exp(-1j * E[:, None] * ts[None, :])
    dvar = np.zeros(len(ts))
    for xl in np.linspace(-100, 100, 9):
        psi = np.exp(-(x - xl) ** 2 / (4 * (3 * ell) ** 2)).astype(complex)
        psi /= np.linalg.norm(psi)
        P0 = np.abs(psi) ** 2
        v0 = np.sum(x ** 2 * P0) - np.sum(x * P0) ** 2
        P = np.abs(V @ ((V.T @ psi)[:, None] * ph)) ** 2
        mx = (x[:, None] * P).sum(0)
        dvar += (x[:, None] ** 2 * P).sum(0) - mx ** 2 - v0
    dvar /= 9
    ok = dvar[10:] > 0
    mu = np.polyfit(np.log(ts[10:][ok]), np.log(dvar[10:][ok]), 1)[0] / 2 if ok.sum() >= 3 else np.nan
    v_g = np.sqrt(dvar[-1]) / T if dvar[-1] > 0 else np.nan
    ec = 0.5 * (E.min() + E.max())
    near = np.sort(E[np.argsort(np.abs(E - ec))[:40]])
    v_dos = (near[-1] - near[0]) / (np.pi * 40 / (x.max() - x.min()))
    cs = []
    for x0 in np.linspace(-290, -170, 5):
        psi = np.exp(-(x - x0) ** 2 / (4 * (3 * ell) ** 2)) * np.exp(1j * x / ell)
        psi /= np.linalg.norm(psi)
        P = np.abs(V @ (np.exp(-1j * E * T) * (V.T @ psi))) ** 2
        cs.append((np.sum(x * P) - np.sum(x * np.abs(psi) ** 2)) / T)
    return dict(clock=clock, msd=v_g, dos=v_dos, cen=np.mean(cs), mu=mu)


def m1():
    print("=" * 78 + "\nM1  balance and phi\n" + "=" * 78)
    x, p = chain(800.0)
    full = np.ones(len(x), bool)
    print(f"chain {len(x)} sites")
    cases = [("window", "phi^-1", 1 / PHI), ("window", "phi^-2", PHI ** -2), ("window", "phi^-3", PHI ** -3),
             ("window", "0.5", 0.5), ("window", "0.3", 0.3),
             ("index", "phi^-1", 1 / PHI), ("index", "sqrt2-1", 2 ** 0.5 - 1), ("index", "1/e", np.exp(-1)),
             ("index", "0.5", 0.5), ("index", "0.3", 0.3)]
    print("\nP1.1 discrepancy (realization 0):")
    for kind, name, f in cases:
        print(f"  {kind:6s} f={name:8s} D = {discrepancy(gate(kind, x, p, f, 0)):.2f}")
    res = {}
    for ell in (4.0, 12.0):
        d = x[None, :] - x[:, None]
        A = -np.exp(-0.5 * (d / ell) ** 2) * d
        np.fill_diagonal(A, 0.0)
        v = np.random.default_rng(3).standard_normal(len(x))
        for _ in range(80):
            v = A.T @ (A @ v); v /= np.linalg.norm(v)
        T = 0.30 * (x.max() - x.min()) / np.linalg.norm(A @ v)
        ref = m1_measures(x, ell, T)
        print(f"\nl={ell:g}: T={T:.4f}  reference mu={ref['mu']:.3f}")
        print(f"  {'gate':6s} {'f':8s} {'kept':>5s} {'a/b ratio: centroid':>22s} {'gauss-MSD':>16s} {'DOS40':>16s} {'mu':>12s}")
        for kind, name, f in cases:
            rat = {k: [] for k in ("cen", "msd", "dos")}
            mus, kept = [], []
            for r in range(5):
                keep = gate(kind, x, p, f, r)
                kept.append(keep.mean())
                mm = m1_measures(x[keep], ell, T)
                fe = keep.mean()
                al = np.log(mm["clock"] / ref["clock"]) / np.log(fe)
                for k in rat:
                    val = mm[k] / ref[k]
                    rat[k].append(np.log(val) / np.log(fe) / al if val > 0 else np.nan)
                mus.append(mm["mu"])
            out = []
            for k in ("cen", "msd", "dos"):
                a = np.array(rat[k]); a = a[np.isfinite(a)]
                out.append((np.mean(a), np.std(a, ddof=1)) if len(a) > 1 else (np.nan, np.nan))
            res[(ell, kind, name)] = out
            print(f"  {kind:6s} {name:8s} {np.mean(kept):5.3f} "
                  + " ".join(f"{m:9.3f}+/-{s:5.3f}" for m, s in out)
                  + f" {np.nanmean(mus):6.3f}+/-{np.nanstd(mus):.3f}")
    print("\nP1.2 window under centroid at l=4: " + ", ".join(
        f"{n}: {'PASS' if abs(res[(4.0, 'window', n)][0][0] - 2) <= 0.10 else 'FAIL'}"
        for n in ("phi^-1", "phi^-2", "phi^-3", "0.5", "0.3")))
    for ell in (4.0, 12.0):
        for j, k in ((1, "gauss-MSD"), (2, "DOS40")):
            vals = [res[(ell, "index", n)][j][0] for n in ("phi^-1", "sqrt2-1", "1/e")]
            ok = all(abs(v - 2) <= 0.10 for v in vals)
            print(f"P1.3 l={ell:g} {k:9s}: index ratios {', '.join(f'{v:.3f}' for v in vals)}; "
                  f"all pass: {ok}; spread {max(vals) - min(vals):.3f} (< 0.05: {max(vals) - min(vals) < 0.05})")


# ------------------------------------------------------------------ M2
def mech_gate(x, f, t=0.5):
    F = np.cumsum(f) + t
    prev = np.concatenate([[t], F[:-1]])
    return np.floor(F) - np.floor(prev) == 1


def relay(x, ell, kappa):
    d = x[None, :] - x[:, None]
    return -1j * kappa * d * np.exp(-0.5 * (d / ell) ** 2)


def centroid_series(E, V, psi0, x_rep, ts, xs_weight=None):
    c0 = V.conj().T @ psi0
    out, P_last = [], None
    for t in ts:
        psi = V @ (np.exp(-1j * E * t) * c0)
        P = np.abs(psi) ** 2
        if xs_weight is not None:
            P = P.reshape(2, -1).sum(0)
        out.append(np.sum(x_rep * P) / P.sum())
        P_last = P
    return np.array(out), P_last


def crossing_time(ts, xc, x_end):
    i = np.nonzero(xc >= x_end)[0]
    if len(i) == 0:
        return np.nan
    i = i[0]
    return ts[i - 1] + (x_end - xc[i - 1]) / (xc[i] - xc[i - 1]) * (ts[i] - ts[i - 1])


def m2():
    print("\n" + "=" * 78 + "\nM2  1D lattice dynamics in a well\n" + "=" * 78)
    ell, U0, w, L = 3.0, 0.35, 50.0, 1000.0
    x_full, _ = chain(L)
    rho0 = len(x_full) / (x_full.max() - x_full.min())
    U = U0 * np.exp(-x_full ** 2 / (2 * w ** 2))
    keep = mech_gate(x_full, np.exp(-2 * U))
    xw = x_full[keep]
    Uw = U0 * np.exp(-xw ** 2 / (2 * w ** 2))
    print(f"full chain {len(x_full)} sites, well chain {len(xw)} sites, f_min = {np.exp(-2 * U0):.4f}, "
          f"mech-gate discrepancy {discrepancy(keep):.2f}")
    kappa = 1 / (rho0 * np.sqrt(2 * np.pi) * ell ** 3)

    # ---- P2.1 massless relay, Shapiro delay
    k0, sig, x0, x_end = 0.25 / ell, 30.0, -300.0, 300.0
    ts = np.arange(0, 1100, 1.0)
    times = {}
    for name, xx in (("flat", x_full), ("well", xw)):
        H = relay(xx, ell, kappa)
        E, V = np.linalg.eigh(H)
        psi0 = np.exp(-(xx - x0) ** 2 / (4 * sig ** 2)) * np.exp(1j * k0 * xx)
        psi0 /= np.linalg.norm(psi0)
        xc, P = centroid_series(E, V, psi0, xx, ts)
        times[name] = (crossing_time(ts, xc, x_end), float(P[xx < 0].sum()))
    dt_meas = times["well"][0] - times["flat"][0]

    def wkb_time(fun):
        xs = np.linspace(x0, x_end, 20001)
        E0 = k0 * np.exp(-(k0 * ell) ** 2 / 2)
        tt = []
        for xv in xs:
            fv = fun(xv)
            kk = np.linspace(1e-6, 1 / ell, 4001)
            g = fv * kk * np.exp(-(kk * ell) ** 2 / 2) - E0
            j = np.nonzero(np.diff(np.sign(g)))[0]
            k = kk[j[0]] if len(j) else 1 / ell
            tt.append(1 / (fv * np.exp(-(k * ell) ** 2 / 2) * (1 - (k * ell) ** 2)))
        return np.trapezoid(tt, xs)
    fwell = lambda xv: np.exp(-2 * U0 * np.exp(-xv ** 2 / (2 * w ** 2)))
    dt_wkb = wkb_time(fwell) - wkb_time(lambda xv: 1.0)
    xs = np.linspace(x0, x_end, 20001)
    dt_ideal = np.trapezoid(1 / fwell(xs) - 1, xs)
    dt_lapse = np.trapezoid(1 / np.sqrt(fwell(xs)) - 1, xs)
    print(f"\nP2.1 massless relay: crossing times flat {times['flat'][0]:.1f}, well {times['well'][0]:.1f}")
    print(f"     measured delay {dt_meas:.2f} | WKB (H1 + lattice dispersion) {dt_wkb:.2f} | "
          f"ideal light-like int(1/f-1) {dt_ideal:.2f} | lapse-only int(1/sqrt f-1) {dt_lapse:.2f}")
    print(f"     delay/WKB = {dt_meas / dt_wkb:.3f} (pass [0.9,1.1]: {0.9 <= dt_meas / dt_wkb <= 1.1}); "
          f"delay/lapse-only = {dt_meas / dt_lapse:.3f} (>= 1.5: {dt_meas / dt_lapse >= 1.5}); "
          f"reflected (x<0 at end) = {times['well'][1]:.4f} (< 0.05: {times['well'][1] < 0.05})")

    # ---- P2.2 single-band control
    ks = 1 / (rho0 * np.sqrt(2 * np.pi) * ell ** 3 * np.exp(-0.5))
    refl = {}
    for name, xx in (("flat", x_full), ("well", xw)):
        d = xx[None, :] - xx[:, None]
        H = -ks * np.exp(-0.5 * (d / ell) ** 2)
        np.fill_diagonal(H, 0.0)
        E, V = np.linalg.eigh(H)
        psi0 = (np.exp(-(xx - x0) ** 2 / (4 * sig ** 2)) * np.exp(1j * xx / ell)).astype(complex)
        psi0 /= np.linalg.norm(psi0)
        xc, P = centroid_series(E, V.astype(complex), psi0, xx, np.arange(0, 701, 1.0))
        refl[name] = float(P[xx < 0].sum())
    print(f"\nP2.2 single-band control (k0 l = 1): weight at x<0 at t=700: flat {refl['flat']:.4f}, "
          f"well {refl['well']:.4f} (>= 0.80: {refl['well'] >= 0.80})")

    # ---- P2.3 massive packet, coherent vs additive mass
    m0, sig_m, xs0 = 0.3, 12.0, w
    S_full = np.exp(-(x_full[None, :] - x_full[:, None]) ** 2 / ell ** 2).sum(1)
    S0 = S_full.mean()
    Sw = np.exp(-(xw[None, :] - xw[:, None]) ** 2 / ell ** 2).sum(1)
    HR = relay(xw, ell, kappa)
    n = len(xw)
    psi_up = np.exp(-(xw - xs0) ** 2 / (4 * sig_m ** 2))
    psi_up /= np.linalg.norm(psi_up)
    P_init = psi_up ** 2
    Uprime = -U0 * xw / w ** 2 * np.exp(-xw ** 2 / (2 * w ** 2))
    a_pred = np.sum(P_init * np.exp(-2 * Uw) ** 2 * Uprime)
    tfit = np.arange(0, 61, 1.0)
    for label, mvec in (("coherent m ~ sqrt(f)", m0 * np.sqrt(Sw / S0)), ("additive m ~ f (control)", m0 * Sw / S0)):
        Hd = np.block([[HR, np.diag(mvec).astype(complex)], [np.diag(mvec).astype(complex), -HR]])
        E, V = np.linalg.eigh(Hd)
        psi0 = np.concatenate([psi_up, psi_up]).astype(complex) / np.sqrt(2)
        c0 = V.conj().T @ psi0
        c0[E < 0] = 0
        psi0 = V @ c0
        psi0 /= np.linalg.norm(psi0)
        xrep = np.concatenate([xw, xw])
        xc, _ = centroid_series(E, V, psi0, xw, tfit, xs_weight=True)
        a_meas = 2 * np.polyfit(tfit, xc, 2)[0]
        r = a_meas / a_pred
        band = (0.9, 1.1) if label.startswith("coherent") else (1.8, 2.2)
        print(f"\nP2.3 {label}: a_meas = {a_meas:.6f}, a_pred(coherent) = {a_pred:.6f}, ratio = {r:.3f} "
              f"(pass {band}: {band[0] <= r <= band[1]}); drift x(60)-x(0) = {xc[-1] - xc[0]:.3f}")


# ------------------------------------------------------------------ M3
def m3():
    print("\n" + "=" * 78 + "\nM3  2D effective-Hamiltonian ray tracing\n" + "=" * 78)

    def make(model):
        def rhs(t, s):
            x, y, kx, ky = s
            r = np.hypot(x, y)
            f = np.exp(-2 / r)
            gradf = f * 2 / r ** 3 * np.array([x, y])
            k = np.hypot(kx, ky)
            if model == "light":
                F, gF, h, dh = f, gradf, k, np.array([kx, ky]) / k
            elif model == "lapse":
                F, gF, h, dh = np.sqrt(f), gradf / (2 * np.sqrt(f)), k, np.array([kx, ky]) / k
            else:
                F, gF = f, gradf
                h = -np.exp(-k ** 2 / 2)
                dh = np.array([kx, ky]) * np.exp(-k ** 2 / 2)
            v = F * dh
            kd = -h * gF
            return [v[0], v[1], kd[0], kd[1]]
        return rhs
    print(f"{'b':>6s} {'light-like relay':>18s} {'lapse-only':>12s} {'single-band':>12s}   (deflection * b / 4r_g; + = toward mass)")
    for b in (20, 50, 100, 200):
        row = []
        for model in ("light", "lapse", "single"):
            s0 = [-4000.0, float(b), 1.0, 0.0]
            sol = solve_ivp(make(model), (0, 1e5), s0, rtol=1e-10, atol=1e-12, max_step=50,
                            events=lambda t, s: s[0] - 4000.0)
            x, y, kx, ky = sol.y[:, -1]
            v = make(model)(0, [x, y, kx, ky])
            ang = np.arctan2(v[1], v[0])
            row.append(-ang * b / 4)
        print(f"{b:6d} {row[0]:18.4f} {row[1]:12.4f} {row[2]:12.4f}")


if __name__ == "__main__":
    t0 = time.time()
    print(f"numpy {np.__version__}")
    m1()
    m2()
    m3()
    print(f"\ntotal time {time.time() - t0:.0f}s")
