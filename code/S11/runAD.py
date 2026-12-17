#!/usr/bin/env python3
"""Block AD (S11 code): dynamics confirmation (directive 3).
Model 2.2 (7 components), Round 10 dynamics (H = E + K, geodesic velocity Verlet, exact sponge half-steps, sponge of
fs3d_ref: width 2, gamma0 6), N 126, h 0.08, dt 0.003846 (or --dt).
Initial data: n0 (A0) + meat seed w0 = 0.01 u / max|u|, u = Gaussian-smoothed (sigma 0.3) i.i.d. normal noise in the
4 meat components (default_rng(11)) times exp(-r^2/8); n = normalize(n0 + w0) (fixed layers kept at e3, w0 = 0 there).
Velocity: fs3d_ref.shake(L, n_core, 0.5 E) on the 3 core components of the seeded field (E = this variant's energy of
the seeded field), embedded with meat velocity 0, projected tangent to n, 0 on fixed sites.
Measures every 0.5: W_out = sum h^3 |n_meat|^2; Q_W (Whitehead, FFT Coulomb gauge, unpadded) of n_c = n_core/|n_core|
when min|n_core| >= 0.5 (else null); E_hold = E + K inside the sphere centred on the core centroid (sites n3 < 0),
radius min(3, L - 2 - |c|); budget B = (H + absorbed)/H(0). Checkpoint every 10 time units (restartable).
usage: runAD.py A0_tT.npz fs3d_ref.py variant gamma T out.json [--dt 0.003846]"""
import sys, os, json, time, resource, importlib.util, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s11lib as L
from scipy.ndimage import gaussian_filter

snap, fsref, variant, gamma, T, out = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
dt = float(sys.argv[sys.argv.index("--dt") + 1]) if "--dt" in sys.argv else 0.003846
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
ck = out.replace(".json", "_ckpt.npz"); ckj = out.replace(".json", "_ckpt.json")
z = np.load(snap); h = float(z["h"]); N = z["n"].shape[1]
Lh = (N - 1) * h / 2.0
c1 = (np.arange(N) - (N - 1) / 2.0) * h
X1, Y1, Z1 = c1[:, None, None], c1[None, :, None], c1[None, None, :]
fixed = L.fixed_mask(N)
W = L.NORM * h ** 3


def sponge():
    r = np.sqrt(X1 ** 2 + Y1 ** 2 + Z1 ** 2); rs = Lh - 2.0
    gam = np.where(r > rs, 6.0 * ((r - rs) / 2.0) ** 2, 0.0)
    return np.exp(-gam * dt / 2)


def Dax(f, a):
    g = np.zeros_like(f); ax = a + 1
    sc = [slice(None)] * f.ndim; sp = list(sc); sm = list(sc)
    sc[ax] = slice(1, -1); sp[ax] = slice(2, None); sm[ax] = slice(0, -2)
    g[tuple(sc)] = (f[tuple(sp)] - f[tuple(sm)]) / (2 * h)
    return g


def hopf(nc):
    """Whitehead Q_W of a unit 3-field (same definition as fs3d_ref.hopf_whitehead; real FFTs, built per component)."""
    D = [Dax(nc, a) for a in range(3)]
    def F(i, j):
        cr = np.cross(D[i], D[j], axis=0); return np.einsum("c...,c...->...", nc, cr)
    B = np.stack([F(1, 2), F(2, 0), F(0, 1)]); del D
    k = 2 * np.pi * np.fft.fftfreq(N, d=h); kz = 2 * np.pi * np.fft.rfftfreq(N, d=h)
    kx, ky, kzz = k[:, None, None], k[None, :, None], kz[None, None, :]
    k2 = kx ** 2 + ky ** 2 + kzz ** 2; k2[0, 0, 0] = 1.0
    Bk = [np.fft.rfftn(B[c]) for c in range(3)]
    tot = 0.0
    for c, (ka, kb, ba, bb) in enumerate(((ky, kzz, 2, 1), (kzz, kx, 0, 2), (kx, ky, 1, 0))):
        Ak = 1j * (ka * Bk[ba] - kb * Bk[bb]) / k2; Ak[0, 0, 0] = 0.0
        tot += float((np.fft.irfftn(Ak, s=(N, N, N)) * B[c]).sum())
    return tot * h ** 3 / (16 * np.pi ** 2)


def measure(dyn, t):
    n, v = dyn.n, dyn.v
    E, dens = L.energy7(n, h, variant, gamma, dens=True)
    kd = W * np.einsum("c...,c...->...", v, v); K = float(kd.sum())
    Wout = float(np.vdot(n[3:], n[3:])) * h ** 3
    ncn = np.sqrt(np.einsum("c...,c...->...", n[:3], n[:3])); mn = float(ncn.min())
    Q = hopf(n[:3] / ncn[None]) if mn >= 0.5 else None
    del ncn
    m = n[2] < 0
    if m.any():
        cnt = m.sum(); c = [float((m * X1).sum() / cnt), float((m * Y1).sum() / cnt), float((m * Z1).sum() / cnt)]
    else:
        c = [0.0, 0.0, 0.0]
    R = min(3.0, Lh - 2.0 - float(np.linalg.norm(c)))
    ins = (X1 - c[0]) ** 2 + (Y1 - c[1]) ** 2 + (Z1 - c[2]) ** 2 <= R * R
    Eh = float((dens + kd)[ins].sum()); Ehp = float(dens[ins].sum())
    return dict(t=t, E=E, K=K, W_out=Wout, Q_W=Q, min_ncore=mn, E_hold=Eh, E_hold_pot=Ehp, centroid=c, R_hold=R,
                core_sites=int(m.sum()))


t_wall = time.time()
steps_total = int(round(T / dt))
meas_steps = sorted(set(int(round(j * 0.5 / dt)) for j in range(0, int(round(T / 0.5)) + 1)))
ck_steps = set(int(round(j * 10.0 / dt)) for j in range(1, int(T // 10) + 1))
if os.path.exists(ck) and os.path.exists(ckj):
    c = np.load(ck); st = json.load(open(ckj))
    dyn = L.Dyn(c["n"], c["v"], h, variant, gamma, sponge(), fixed); del c
    step0, absorbed, series, info = st["step"], st["absorbed"], st["series"], st["info"]
    print(f"resumed at step {step0} t {step0 * dt:.3f}", flush=True)
else:
    n3 = np.ascontiguousarray(z["n"], float); del z
    n = L.embed7(n3)
    rng = np.random.default_rng(11)
    u = rng.normal(size=(4, N, N, N))
    for q in range(4):
        u[q] = gaussian_filter(u[q], sigma=0.3 / h)
    u *= np.exp(-(X1 ** 2 + Y1 ** 2 + Z1 ** 2) / 8.0)[None]
    umax = float(np.sqrt(np.einsum("c...,c...->...", u, u)).max())
    n[3:] += 0.01 * u / umax; del u
    n /= np.sqrt(np.einsum("c...,c...->...", n, n))[None]
    n[:, fixed] = 0.0; n[2, fixed] = 1.0
    E0 = L.energy7(n, h, variant, gamma)
    spec = importlib.util.spec_from_file_location("fs3d", fsref); fs = importlib.util.module_from_spec(spec); spec.loader.exec_module(fs)
    Lt = fs.Lattice3D(N, h, 1.0)
    v3 = fs.shake(Lt, np.ascontiguousarray(n[:3]), 0.5 * E0); del Lt
    v = np.zeros_like(n); v[:3] = v3; del v3
    v -= np.einsum("c...,c...->...", v, n)[None] * n; v[:, fixed] = 0.0
    W_knot = float(((1.0 - n[2]) * h ** 3).sum())
    dyn = L.Dyn(n, v, h, variant, gamma, sponge(), fixed); del n, v
    step0, absorbed, series = 0, 0.0, []
    m0 = measure(dyn, 0.0)
    info = {"E_seeded": E0, "K0_target": 0.5 * E0, "K0": m0["K"], "H0": m0["E"] + m0["K"], "W_knot": W_knot,
            "E_hold_ref": m0["E_hold_pot"], "E_hold0_with_K": m0["E_hold"], "dt": dt, "variant": variant, "gamma": gamma, "T": T,
            "seed_max_meat": 0.01}
    series.append({**m0, "B": 1.0})
    print("t 0", json.dumps(series[-1]), flush=True)
H0 = info["H0"]
for stp in range(step0 + 1, steps_total + 1):
    absorbed += dyn.step(dt)
    if stp in meas_steps:
        mm = measure(dyn, stp * dt); mm["B"] = (mm["E"] + mm["K"] + absorbed) / H0; mm["absorbed"] = absorbed
        series.append(mm)
        if len(series) % 4 == 1:
            print(f"t {stp * dt:.2f} W_out {mm['W_out']:.3e} Q_W {mm['Q_W']} min|nc| {mm['min_ncore']:.3f} E_hold {mm['E_hold']:.4f} "
                  f"B-1 {mm['B'] - 1:.2e} wall {time.time() - t_wall:.0f}s rss {rss():.0f}MB", flush=True)
    if stp in ck_steps:
        np.savez(ck + ".tmp.npz", n=dyn.n, v=dyn.v); os.replace(ck + ".tmp.npz", ck)
        json.dump({"step": stp, "absorbed": absorbed, "series": series, "info": info}, open(ckj + ".tmp", "w")); os.replace(ckj + ".tmp", ckj)
ts = [s["t"] for s in series]
Bdev = max(abs(s["B"] - 1) for s in series)
ratio = [s["W_out"] / info["W_knot"] for s in series]
qv = [s["Q_W"] for s in series]
min_absQ = 0.0 if any(q is None for q in qv) else min(abs(q) for q in qv)
res = {"status": "OK" if Bdev <= 1e-3 else "INVALID (budget)", "variant": variant, "gamma": gamma, "T": T, "dt": dt,
       "series": {"t": ts, "W_out": [s["W_out"] for s in series], "Q_W": qv, "E_hold": [s["E_hold"] for s in series],
                  "E_hold_pot": [s["E_hold_pot"] for s in series], "min_ncore": [s["min_ncore"] for s in series],
                  "B": [s["B"] for s in series], "centroid": [s["centroid"] for s in series], "R_hold": [s["R_hold"] for s in series],
                  "E": [s["E"] for s in series], "K": [s["K"] for s in series]},
       "W_out_ratio_max_t30": max(r for r, t in zip(ratio, ts) if t <= 30 + 1e-9),
       "min_absQW_core": min_absQ, "n_QW_undefined": sum(q is None for q in qv),
       "min_absQW_defined": (min(abs(q) for q in qv if q is not None) if any(q is not None for q in qv) else None),
       "E_hold_T_over_ref": series[-1]["E_hold"] / info["E_hold_ref"], "budget_maxdev": Bdev, "info": info,
       "wall_s_last_segment": time.time() - t_wall, "max_rss_MB": rss()}
json.dump(res, open(out, "w"))
print("AD", variant, gamma, "W_out_ratio_max_t30", res["W_out_ratio_max_t30"], "min|Q|", min_absQ, "E_hold ratio",
      res["E_hold_T_over_ref"], "budget", Bdev, res["status"], flush=True)
