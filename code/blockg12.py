"""V12 (Round 12) Block G: generators on n0, zero-mode residuals, Lambda, LOBPCG on the Round 11 meat operator,
principal angles, gates GG1-GG7 and GM12. Own implementation."""
import time, numpy as np
import oct12, v12lib as V

OMEGA_REF_ZERO, OMEGA_REF_HI = -9.4501e-7, 1.1250700        # directive section 7, GM12


def load_core(path):
    z = np.load(path); n3 = z["n"]; h = float(z["h"])
    n0 = np.zeros(n3.shape[1:] + (7,)); n0[..., :3] = V.to_site(n3)
    return n0, h


def act(M, n):
    """sitewise M n for site-major n."""
    return n @ M.T


def measure(n0, h, alg, H=None):
    """measurements 1, 2, 4, 5 of directive section 2.2 on a core-plane knot."""
    N = n0.shape[0]; fixed = V.fixed_mask(N); w = V.NORM * h ** 3
    nrm = lambda f: float(np.sqrt((f * f).sum()))
    ncore = nrm(n0[..., :3])
    H = H or V.MeatOp(n0, h)
    res = {"N": N, "h": h, "E": H.E0, "meat_grad_max": H.meat_grad_max}
    res["u2_meat_rel"] = [nrm(act(M, n0)[..., 3:]) / ncore for M in alg["u2"]]
    res["su2_core_rel"] = [nrm(act(M, n0)[..., :3]) / ncore for M in alg["su2"]]
    res["su2_meat_rel"] = [nrm(act(M, n0)[..., 3:]) / ncore for M in alg["su2"]]
    u1 = act(alg["u1"][0], n0)
    res["U1_core_rel"] = nrm(u1[..., :3]) / ncore; res["U1_meat_rel"] = nrm(u1[..., 3:]) / ncore
    dn = []
    for M in alg["b"]:
        f = act(M, n0); f[fixed] = 0.0; dn.append(f)
    res["broken"] = []
    for f in dn:
        m = f[..., 3:]; Hm = H.apply(m)
        res["broken"].append({"core_norm": nrm(f[..., :3]), "meat_norm": nrm(m), "r": nrm(Hm) / (nrm(m) * 2 * w),
                              "rayleigh_omega2": float((m * Hm).sum() / ((m * m).sum() * 2 * w))})
    gram = lambda A, B: [[2 * w * float((a * b).sum()) for b in B] for a in A]
    Lam = np.array(gram(dn, dn)); ev = np.linalg.eigvalsh(Lam)
    res["Lambda"] = Lam.tolist(); res["Lambda_eig"] = ev.tolist()
    res["Lambda_spread"] = float((ev.max() - ev.min()) / ev.mean())
    c = V.coords(N, h); Xc = np.meshgrid(c, c, c, indexing="ij")
    Dn = [V.central_D(n0, h, a) for a in range(3)]
    rot = []
    for (j, k) in ((1, 2), (2, 0), (0, 1)):          # L_x, L_y, L_z = x_j d_k - x_k d_j
        f = Xc[j][..., None] * Dn[k] - Xc[k][..., None] * Dn[j]; f[fixed] = 0.0; rot.append(f)
    u1f = u1.copy(); u1f[fixed] = 0.0
    other = rot + [u1f]
    res["Lambda_other_labels"] = ["Lx", "Ly", "Lz", "U1"]
    res["Lambda_other"] = gram(other, other); res["Lambda_cross"] = gram(other, dn)
    return res, dn, H


def lobpcg_lowest(H, k=8, tol=1e-7, maxiter=500, seed=12, log=print):
    from scipy.sparse.linalg import LinearOperator, lobpcg
    from scipy.fft import dstn
    N = H.N; h = H.h; ni = N - 4; m = 4; nf = ni ** 3 * m; sc = 1.0 / (2 * H.wgt)
    def expand(x):
        w = np.zeros((N, N, N, m)); w[2:-2, 2:-2, 2:-2] = x.reshape(ni, ni, ni, m); return w
    count = [0]
    def mv(x):
        count[0] += 1
        return (H.apply(expand(x))[2:-2, 2:-2, 2:-2] * sc).ravel()
    def mm(Xb):
        return np.column_stack([mv(Xb[:, i]) for i in range(Xb.shape[1])])
    q = np.arange(1, ni + 1); l1 = (2.0 - 2.0 * np.cos(np.pi * q / (ni + 1))) / h ** 2
    den = (l1[:, None, None] + l1[None, :, None] + l1[None, None, :] + 1.0)[..., None]
    def prec1(x):
        f = x.reshape(ni, ni, ni, m)
        return dstn(dstn(f, type=1, axes=(0, 1, 2), norm="ortho") / den, type=1, axes=(0, 1, 2), norm="ortho").ravel()
    def precm(Xb):
        Xb = Xb.reshape(nf, -1)
        return np.column_stack([prec1(Xb[:, i]) for i in range(Xb.shape[1])])
    A = LinearOperator((nf, nf), matvec=mv, matmat=mm, dtype=np.float64)
    Mp = LinearOperator((nf, nf), matvec=prec1, matmat=precm, dtype=np.float64)
    X0 = np.random.default_rng(seed).normal(size=(nf, k))
    t0 = time.time()
    lam, vec, rnh = lobpcg(A, X0, M=Mp, tol=tol, maxiter=maxiter, largest=False, retResidualNormsHistory=True)
    o = np.argsort(lam); lam, vec = lam[o], vec[:, o]
    resid = np.array([np.linalg.norm(mv(vec[:, i]) - lam[i] * vec[:, i]) / np.linalg.norm(vec[:, i]) for i in range(k)])
    log(f"lobpcg: {len(rnh)} iterations, {count[0]} matvecs, {time.time() - t0:.0f}s, lam {lam.tolist()}, resid {resid.tolist()}")
    return lam, vec, {"iterations": len(rnh), "matvecs": count[0], "final_residuals": resid.tolist(), "tol": tol,
                      "maxiter": maxiter, "wall_s": time.time() - t0}


def principal_angles(dn, vec, N):
    B = np.column_stack([f[2:-2, 2:-2, 2:-2, 3:].ravel() for f in dn])
    Qb, _ = np.linalg.qr(B); Qv, _ = np.linalg.qr(vec)
    s = np.linalg.svd(Qb.T @ Qv, compute_uv=False)
    return np.arccos(np.clip(s, -1.0, 1.0)).tolist()


def run(a0_path, a3_path=None, log=print, maxiter=500):
    t0 = time.time()
    alg = oct12.algebras()
    dims = {k: len(v) for k, v in alg.items()}
    der_err = oct12.derivation_error(alg["g2"])
    n0, h = load_core(a0_path)
    G, dn, H = measure(n0, h, alg)
    log(f"Block G measurements on A0 done ({time.time() - t0:.0f}s): r {[b['r'] for b in G['broken']]}, Lambda eig {G['Lambda_eig']}")
    lam, vec, info = lobpcg_lowest(H, maxiter=maxiter, log=log)
    ang = principal_angles(dn, vec[:, :4], H.N)
    log(f"principal angles {ang}")
    gm = all(abs(x - OMEGA_REF_ZERO) <= 1e-6 for x in lam[:4]) and all(abs(x - OMEGA_REF_HI) <= 1e-6 * OMEGA_REF_HI for x in lam[4:8])
    G3 = None
    if a3_path:
        n3, h3 = load_core(a3_path)
        G3, _, _ = measure(n3, h3, alg)
        log(f"A3 resolution check: r {[b['r'] for b in G3['broken']]}, Lambda eig {G3['Lambda_eig']}")
    br = G["broken"]
    gates = {
        "GG1": {"pass": (dims["g2"], dims["su3"], dims["u2"]) == (14, 8, 4), "dims": dims},
        "GG2": {"pass": dims["b"] == 4, "dim_b": dims["b"]},
        "GG3": {"pass": der_err <= 1e-12, "derivation_err": der_err},
        "GG4": {"pass": max(G["u2_meat_rel"]) <= 1e-10, "u2_meat_rel": G["u2_meat_rel"]},
        "GG5": {"pass": max(b["r"] for b in br) <= 1e-3 and max(ang) <= 0.05, "r": [b["r"] for b in br], "angles": ang,
                "rayleigh_omega2": [b["rayleigh_omega2"] for b in br], "core_norm": [b["core_norm"] for b in br]},
        "GG6": {"pass": max(G["su2_core_rel"] + G["su2_meat_rel"]) <= 1e-10 and G["U1_meat_rel"] <= 1e-10,
                "su2_core_rel": G["su2_core_rel"], "su2_meat_rel": G["su2_meat_rel"], "U1_core_rel": G["U1_core_rel"],
                "U1_meat_rel": G["U1_meat_rel"]},
        "GG7": {"pass": G["Lambda_spread"] <= 1e-8, "spread": G["Lambda_spread"], "Lambda_eig": G["Lambda_eig"]},
        "GM12": {"pass": bool(gm), "omega2": lam[:8].tolist(), "ref": [OMEGA_REF_ZERO] * 4 + [OMEGA_REF_HI] * 4,
                 "lobpcg": info},
    }
    return {"gates": gates, "blockG_A0": G, "blockG_A3": G3, "wall_s": time.time() - t0}
