#!/usr/bin/env python3
"""Round 12 reference, Block L (Claude). Field: 7-component unit vectors, Round 11 S6 energy (k12 kernel), mu 1.
Box: N^3 sites, spacing h, x_k = (k - (N-1)/2) h, outer two layers fixed at e3.

  resample A0.npz N h out.npz          A0 (core-plane knot) -> N^3, spacing h: trilinear interpolation of the
                                       stereographic coordinates xi = n_perp / (1 + n3); outside A0's box, e3
  relax in.npz out.npz steps gamma     arrested Newton flow (Round 10 fs3d_ref.relax), dt = 0.6 h^2, exactly `steps`
                                       steps, checkpoint every 500 steps to out.npz.ckpt.npz (resumes if present)
  pair n1.npz d theta gamma out.json   scored product ansatz n = normalize(n1(x - d/2) + g n1(x + d/2) - e3),
                                       g = exp(theta X), no relaxation; energy E(d, theta)
  flow n1.npz d theta gamma steps out.json   unscored companion: arrested Newton flow from the ansatz, acceleration
                                       projected off 14 directions (per knot: 4 broken-generator fields D_a n and
                                       3 translations d_i n, masked to its half-space x >< 0), Gram-Schmidt each step
  energy in.npz gamma                  print the energy of a stored field
X: the first broken generator of su3_ref.algebras(), scaled so its nonzero eigenvalues are +-i (exp(pi X / 2) turns
the core plane span(e1, e2) wholly into the meat and fixes e3). Because n1 is SU(2)-invariant and SU(2) acts
transitively on unit broken directions, E(d, theta) does not depend on which unit broken generator is used.
"""
import sys, os, json, time, hashlib, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lane_a_ref as R, su3_ref as S, k12
from scipy.linalg import expm
from scipy.interpolate import RegularGridInterpolator
E3 = np.eye(7)[2]

def fixed_mask(N):
    f = np.zeros((N,) * 3, bool); f[:2] = f[-2:] = True; f[:, :2] = f[:, -2:] = True; f[:, :, :2] = f[:, :, -2:] = True
    return f

def unit_X():
    b = S.algebras()[3][0]; return b / np.abs(np.linalg.eigvals(b).imag).max()

def resample(src, N, h):
    z = np.load(src); n3 = z["n"]; h0 = float(z["h"]); N0 = n3.shape[1]
    c0 = (np.arange(N0) - (N0 - 1) / 2) * h0; c = (np.arange(N) - (N - 1) / 2) * h
    xi = n3[:2] / (1.0 + n3[2])
    P = np.stack(np.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)
    out = np.zeros((2, P.shape[0]))
    for q in range(2):
        out[q] = RegularGridInterpolator((c0, c0, c0), xi[q], bounds_error=False, fill_value=0.0)(P)
    out = out.reshape(2, N, N, N); r2 = (out ** 2).sum(0)
    n = np.zeros((7, N, N, N)); n[0] = 2 * out[0] / (1 + r2); n[1] = 2 * out[1] / (1 + r2); n[2] = (1 - r2) / (1 + r2)
    n[:, fixed_mask(N)] = E3[:, None]
    return n

def geodesic_drift(n, v, dt):
    sp = np.sqrt((v * v).sum(0)); th = dt * sp; u = v / np.where(sp > 0, sp, 1.0)
    c, s = np.cos(th), np.sin(th); n2 = n * c + u * s; v2 = (-n * s + u * c) * sp
    return n2 / np.sqrt((n2 * n2).sum(0)), v2

def accel(n, g, w, fixed):
    a = -(g - (g * n).sum(0) * n) / (2 * w); a[:, fixed] = 0.0; return a

def flow(n, h, gamma, steps, ckpt=None, proj=None, every=500, log=None, deadline=None):
    """returns (n, hist), or (None, hist) if `deadline` (time.time() value) passed: checkpoint saved, resume later."""
    N = n.shape[1]; fixed = fixed_mask(N); w = R.NORM * h ** 3; dt = 0.6 * h * h
    v = np.zeros_like(n); it0 = 0
    E, g = k12.eg(n, h, 1.0, gamma, "A"); E_old = E; hist = [E]
    if ckpt and os.path.exists(ckpt):
        z = np.load(ckpt); n, v, it0 = z["n"], z["v"], int(z["it"]); hist = z["hist"].tolist()
        E, g = k12.eg(n, h, 1.0, gamma, "A"); E_old = hist[-1]
    t0 = time.time()
    for it in range(it0 + 1, steps + 1):
        a = accel(n, g, w, fixed)
        if proj is not None: a = proj(n, a)
        v = v + dt * a
        n, v = geodesic_drift(n, v, dt)
        v = v - (v * n).sum(0) * n; v[:, fixed] = 0.0
        E, g = k12.eg(n, h, 1.0, gamma, "A")
        if E > E_old: v[:] = 0.0
        E_old = E; hist.append(E)
        if ckpt and it % every == 0:
            np.savez(ckpt + ".tmp.npz", n=n, v=v, it=it, hist=np.array(hist)); os.replace(ckpt + ".tmp.npz", ckpt)
        if deadline and time.time() > deadline and it < steps:
            if ckpt:
                np.savez(ckpt + ".tmp.npz", n=n, v=v, it=it, hist=np.array(hist)); os.replace(ckpt + ".tmp.npz", ckpt)
            print(f"deadline reached at step {it}; checkpoint saved", flush=True); return None, hist
        if log and it % 100 == 0: print(f"step {it} E {E:.12f} wall {time.time() - t0:.0f}s", flush=True)
    return n, hist

def shift(n1, cells):
    """n(x) = n1(x - cells*h) along axis x, filled with e3."""
    out = np.broadcast_to(E3[:, None, None, None], n1.shape).copy()
    if cells > 0: out[:, cells:] = n1[:, :-cells]
    elif cells < 0: out[:, :cells] = n1[:, -cells:]
    else: out[:] = n1
    return out

def ansatz(n1, h, d, theta):
    k = int(round(d / (2 * h))); assert abs(k * 2 * h - d) < 1e-9, "d/2 must be a whole number of cells"
    G = expm(theta * unit_X())
    n = shift(n1, k) + np.einsum('ij,j...->i...', G, shift(n1, -k)) - E3[:, None, None, None]
    n /= np.sqrt((n * n).sum(0)); n[:, fixed_mask(n1.shape[1])] = E3[:, None]
    return n

def companion_proj(n1shape, h, d):
    """Projector off the 14 companion directions. Each direction lives on one half-space (x > 0 or x < 0) and is zero
    on the other, so the two groups of 7 are orthogonal to each other; they are stored and Gram-Schmidt-ed per half
    (memory: 14 half-box fields instead of 14 full-box fields). Same projector as block_l_ref_v1."""
    N = n1shape[1]; c = (np.arange(N) - (N - 1) / 2) * h
    halves = [np.nonzero(c > 0)[0], np.nonzero(c < 0)[0]]
    halves = [slice(int(ix[0]), int(ix[-1]) + 1) for ix in halves]
    b = S.algebras()[3]; fixed = fixed_mask(N); lat = R.Lat(N, h, 1.0)
    def P(n, a):
        Dn = [lat.D(n, ax) for ax in range(3)]
        for sl in halves:
            ns, fx = n[:, sl], fixed[sl]; Q = []
            for f in [np.einsum('ij,j...->i...', M, ns) for M in b] + [D[:, sl].copy() for D in Dn]:
                f[:, fx] = 0.0
                for q in Q: f -= (f * q).sum() * q
                nn = np.sqrt((f * f).sum())
                if nn > 1e-12: Q.append(f / nn)
            asl = a[:, sl]
            for q in Q: asl -= (asl * q).sum() * q
            a[:, sl] = asl
        return a
    return P

def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest()

if __name__ == "__main__":
    cmd = sys.argv[1]; t0 = time.time()
    if cmd == "resample":
        n = resample(sys.argv[2], int(sys.argv[3]), float(sys.argv[4])); np.savez(sys.argv[5], n=n, h=float(sys.argv[4]))
    elif cmd == "relax":
        z = np.load(sys.argv[2]); h = float(z["h"]); out = sys.argv[3]; steps = int(sys.argv[4]); gamma = float(sys.argv[5])
        n, hist = flow(z["n"], h, gamma, steps, ckpt=out + ".ckpt.npz", log=True)
        np.savez(out, n=n, h=h, hist=np.array(hist))
        print(json.dumps({"E_final": hist[-1], "steps": len(hist) - 1, "wall_s": time.time() - t0}))
    elif cmd == "pair":
        z = np.load(sys.argv[2]); h = float(z["h"]); d, th, gamma = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
        E = k12.eg(ansatz(z["n"], h, d, th), h, 1.0, gamma, "A", grad=False)
        json.dump({"d": d, "theta": th, "gamma": gamma, "N": z["n"].shape[1], "h": h, "E": E, "wall_s": time.time() - t0},
                  open(sys.argv[6], "w"), indent=1); print(E)
    elif cmd == "flow":
        z = np.load(sys.argv[2]); h = float(z["h"]); d, th, gamma, steps = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])
        out = sys.argv[7]; n0 = ansatz(z["n"], h, d, th)
        n, hist = flow(n0, h, gamma, steps, ckpt=out + ".ckpt.npz", proj=companion_proj(n0.shape, h, d), log=True)
        json.dump({"d": d, "theta": th, "gamma": gamma, "E0": hist[0], "E_final": hist[-1], "hist_every100": hist[::100],
                   "wall_s": time.time() - t0}, open(out, "w"), indent=1)
    elif cmd == "energy":
        z = np.load(sys.argv[2]); print(k12.eg(z["n"], float(z["h"]), 1.0, float(sys.argv[3]), "A", grad=False))
