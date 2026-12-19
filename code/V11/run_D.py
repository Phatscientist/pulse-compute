#!/usr/bin/env python3
"""V11 Block D (round11_directive.md §5): resonant four-wave mixing on a root shell. RK4 (C), dt = frac * tau0 per seed,
T = 1000 tau0, s4 recorded every tau0, invariants checked every tau0; a seed whose max relative drift of N or H exceeds
1e-6 is repeated at dt/2. Restartable per seed. usage: run_D.py E8|D8 out.json ckdir [frac=0.02] [T=1000]"""
import sys, os, json, time, ctypes, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(HERE, "libv11d.so"))
dp = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS"); ip = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
lib.v11d_rk4.argtypes = [ctypes.c_int, ip, ctypes.c_int, ctypes.c_double, dp, ctypes.c_double, ctypes.c_int]
lib.v11d_rhs.argtypes = [ctypes.c_int, ip, ctypes.c_int, ctypes.c_double, dp, dp]
lib.v11d_inv.argtypes = [ctypes.c_int, ip, ctypes.c_int, ctypes.c_double, dp, dp]

shell, out, ck = sys.argv[1], sys.argv[2], sys.argv[3]
frac0 = float(sys.argv[4]) if len(sys.argv) > 4 else 0.02
TT = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
os.makedirs(ck, exist_ok=True)


def shell_roots(name):
    """doubled integer coordinates (2k); |k|^2 = 2 -> |2k|^2 = 8."""
    R = []
    for i in range(8):
        for j in range(i + 1, 8):
            for si, sj in itertools.product((2, -2), repeat=2):
                v = [0] * 8; v[i], v[j] = si, sj; R.append(v)
    if name == "E8":
        for sg in itertools.product((1, -1), repeat=8):
            if sg.count(-1) % 2 == 0:
                R.append(list(sg))
    R = np.array(R, dtype=np.int64); assert ((R ** 2).sum(1) == 8).all()
    return R


R2 = shell_roots(shell); n = len(R2); K = R2 / 2.0; g = 1.0 / n
lut = {}; cls = np.empty((n, n), np.int32)
for p in range(n):
    for r in range(n):
        cls[p, r] = lut.setdefault(tuple(R2[p] + R2[r]), len(lut))
ncls = len(lut); cls = np.ascontiguousarray(cls)


def rhs(a):
    o = np.empty(2 * n); lib.v11d_rhs(n, cls, ncls, g, np.ascontiguousarray(a.view(np.float64)), o); return o.view(np.complex128)


def inv(a):
    o = np.empty(2); lib.v11d_inv(n, cls, ncls, g, np.ascontiguousarray(a.view(np.float64)), o); return o


def s4(a):
    p = np.abs(a) ** 2; M = (K.T * p) @ K / p.sum(); ev = np.linalg.eigvalsh(M); return float(ev[-4:].sum() / ev.sum())


def run_seed(sd, frac):
    rng = np.random.default_rng(sd)
    a = (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2)
    a *= np.sqrt(n / (np.abs(a) ** 2).sum())
    tau0 = 1.0 / np.median(np.abs(rhs(a) / a)); dt = frac * tau0; per = int(round(1 / frac))
    N0, H0 = inv(a); drift = 0.0; ser = []; s40 = s4(a)
    buf = np.ascontiguousarray(a.view(np.float64)).copy()
    for rec in range(TT):
        lib.v11d_rk4(n, cls, ncls, g, buf, dt, per)
        ac = buf.view(np.complex128); ser.append(s4(ac))
        Nn, Hn = inv(ac); drift = max(drift, abs(Nn / N0 - 1), abs(Hn / H0 - 1))
    ser = np.array(ser)
    return {"seed": sd, "tau0": float(tau0), "dt_fraction": frac, "s4_t0": s40, "s4_avg_last20": float(ser[int(0.8 * TT):].mean()),
            "s4_final": float(ser[-1]), "max_invariant_drift": float(drift), "s4_series_every_tau0": ser.tolist()}


t0 = time.time(); seeds = []
for sd in range(20):
    f = os.path.join(ck, f"{shell}_seed{sd}.json")
    if os.path.exists(f):
        seeds.append(json.load(open(f))); continue
    frac = frac0; ts = time.time()
    while True:
        r = run_seed(sd, frac)
        if r["max_invariant_drift"] <= 1e-6 or frac < frac0 / 8:
            break
        print(f"seed {sd}: drift {r['max_invariant_drift']:.1e} at frac {frac}; halving", flush=True); frac /= 2
    r["wall_s"] = time.time() - ts
    json.dump(r, open(f, "w")); seeds.append(r)
    print(f"{shell} seed {sd}: tau0 {r['tau0']:.4f} s4 avg {r['s4_avg_last20']:.4f} final {r['s4_final']:.4f} drift {r['max_invariant_drift']:.1e} "
          f"frac {r['dt_fraction']} wall {r['wall_s']:.0f}s", flush=True)
drift = max(s["max_invariant_drift"] for s in seeds)
res = {"status": "OK" if drift <= 1e-6 else "INVALID", "shell": shell, "n": n, "nclasses": ncls,
       "tau0": [s["tau0"] for s in seeds], "s4_avg_last20": [s["s4_avg_last20"] for s in seeds],
       "s4_final": [s["s4_final"] for s in seeds], "s4_t0": [s["s4_t0"] for s in seeds], "max_invariant_drift": drift,
       "dt_fraction": max(s["dt_fraction"] for s in seeds), "dt_fraction_per_seed": [s["dt_fraction"] for s in seeds],
       "T_over_tau0": TT, "wall_s": time.time() - t0}
json.dump(res, open(out, "w"), indent=1)
avg = np.array(res["s4_avg_last20"])
print(f"{shell}: mean s4 {avg.mean():.4f} range {avg.min():.4f}-{avg.max():.4f} n>=0.9: {(avg >= 0.9).sum()} drift {drift:.1e}", flush=True)
