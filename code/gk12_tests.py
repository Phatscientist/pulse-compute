#!/usr/bin/env python3
"""GK12 (Round 12 gate): reference energies and gradients of the Round 11 S6 energy on small deterministic fields,
plus the Block L building blocks. usage: python3 -I gk12_tests.py [write]  -> prints (or writes gk12_expected.json).
Agents: build the same fields exactly as below with your own code and compare within 1e-10 relative."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lane_a_ref as R, block_l_ref as L
from scipy.linalg import expm
N, h = 24, 0.1
lat = R.Lat(N, h, 1.0)
c = (np.arange(N) - (N - 1) / 2) * h; X, Y, Z = np.meshgrid(c, c, c, indexing="ij"); env = np.exp(-(X**2 + Y**2 + Z**2) / 0.5)
rng = np.random.default_rng(2028)
n7 = 0.6 * env * rng.normal(size=(7, N, N, N)); n7[2] += 1.0; n7 /= np.sqrt((n7 * n7).sum(0)); n7[:, lat.fixed] = np.eye(7)[2][:, None]
v7 = env * rng.normal(size=(7, N, N, N)); v7[:, lat.fixed] = 0.0
n3 = 0.8 * env * rng.normal(size=(3, N, N, N)); n3[2] += 1.0; n3 /= np.sqrt((n3 * n3).sum(0)); n3[:, lat.fixed] = np.eye(3)[2][:, None]
n1 = R.embed7(n3)
Xg = L.unit_X()
out = {"X_eigs_abs": sorted(np.abs(np.linalg.eigvals(Xg).imag).round(12).tolist())}
for var, gm in (("0", 0.0), ("A", 4.0)):
    k = f"S6-{var}_g{gm:g}"
    out[k] = {"energy7(n7)": R.energy7(lat, n7, var, gm), "grad7(n7).v7": float((R.grad7(lat, n7, var, gm) * v7).sum())}
# product ansatz on the core-plane test field, d = 0.6 (3 cells each way), all three angles; energy is basis-independent
for th in (0.0, np.pi / 4, np.pi / 2):
    out[f"ansatz_d0.6_theta{th:.6f}_E"] = R.energy7(lat, L.ansatz(n1, h, 0.6, th), "A", 4.0)
if len(sys.argv) > 1 and sys.argv[1] == "write":
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gk12_expected.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
