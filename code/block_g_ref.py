"""Round 12 reference, Block G measurements 1, 2, 4, 5 (no LOBPCG): on a core-plane knot n0, S6-A, gamma.
usage: python3 -I block_g_ref.py snapshot.npz gamma out.json"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lane_a_ref as R, su3_ref as S
snap, gamma, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
z = np.load(snap); n3 = z["n"]; h = float(z["h"]); N = n3.shape[1]
lat = R.Lat(N, h, 1.0); n0 = R.embed7(n3); t0 = time.time()
g2, su3, u2, b = S.algebras()
apply = lambda M, f: np.einsum('ij,j...->i...', M, f, optimize=True)
H = R.MeatHessianFast(lat, n0, "A", gamma); w = lat.w
res = {"snapshot": snap.split("/")[-1], "N": N, "h": h, "gamma": gamma, "dims": S.checks()}
nrm = lambda f: float(np.sqrt((f * f).sum()))
# u(2): split into SU(2) part (traceless on meat... identify the centre as the u2 element commuting with all of u2)
C = np.array([[np.abs(A @ B - B @ A).max() for B in u2] for A in u2])
U = np.array([m.ravel() for m in u2]); comm = np.array([np.concatenate([(A @ B - B @ A).ravel() for B in u2]) for A in u2])
_, s, Vt = np.linalg.svd(comm.T); centre = sum(c * M for c, M in zip(Vt[-1], u2)); centre /= np.sqrt((centre**2).sum() / 2)
su2 = S._orth([u - (u * centre).sum() / 2 * centre for u in u2])
res["u2"] = {"su2_dim": len(su2), "centre_singular": float(s[-1]),
             "su2_core_rel": [nrm(apply(M, n0)[:3]) / nrm(n0[:3]) for M in su2],
             "su2_meat_rel": [nrm(apply(M, n0)[3:]) / nrm(n0[:3]) for M in su2],
             "U1_core_rel": nrm(apply(centre, n0)[:3]) / nrm(n0[:3]), "U1_meat_rel": nrm(apply(centre, n0)[3:]) / nrm(n0[:3])}
dn = [apply(M, n0) for M in b]
for f in dn: f[:, lat.fixed] = 0.0
res["broken"] = []
for f in dn:
    Hm = H.apply(f[3:])
    res["broken"].append({"core_norm": nrm(f[:3]), "meat_norm": nrm(f[3:]), "r": nrm(Hm) / (nrm(f[3:]) * 2 * w),
                          "rayleigh_omega2": float((f[3:] * Hm).sum() / ((f[3:] ** 2).sum() * 2 * w))})
Lam = np.array([[2 * w * (a * c).sum() for c in dn] for a in dn])
ev = np.linalg.eigvalsh(Lam)
res["Lambda"] = Lam.tolist(); res["Lambda_eig"] = ev.tolist(); res["Lambda_spread"] = float((ev.max() - ev.min()) / ev.mean())
# spatial rotations and the U(1) generator: their field changes and cross terms with b
c = (np.arange(N) - (N - 1) / 2) * h; X = np.meshgrid(c, c, c, indexing="ij")
Dn = [lat.D(n0, a) for a in range(3)]
rot = [X[1] * Dn[2] - X[2] * Dn[1], X[2] * Dn[0] - X[0] * Dn[2], X[0] * Dn[1] - X[1] * Dn[0]]
other = rot + [apply(centre, n0)]
for f in other: f[:, lat.fixed] = 0.0
res["Lambda_other"] = [[2 * w * (a * c_).sum() for c_ in other] for a in other]
res["Lambda_cross"] = [[2 * w * (a * c_).sum() for c_ in dn] for a in other]
res["wall_s"] = time.time() - t0
json.dump(res, open(out, "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k not in ("Lambda_other", "Lambda_cross")}, indent=1))
