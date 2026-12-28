#!/usr/bin/env python3
"""Round 12 task runner (Claude's reference; the interface every agent's code/run12.py provides).
usage: python3 -I run12.py TASK OUTDIR [DATA_DIR]
  TASK = gates | relax101 | relax200 | relax220 | pairs | flow_<d>_<k> (theta = k*pi/4, k = 0, 1, 2) | collect
  Each task writes OUTDIR/<task>.json (and relax tasks OUTDIR/<task>.npz). pairs and flow_* need OUTDIR/relax200.npz.
  collect merges OUTDIR/*.json into OUTDIR/results_12.json (the score_p12.py shape)."""
import sys, os, json, time, glob, hashlib, resource, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lane_a_ref as R, su3_ref as S, block_l_ref as L, k12
task, outd = sys.argv[1], sys.argv[2]; data = sys.argv[3] if len(sys.argv) > 3 else "data"
os.makedirs(outd, exist_ok=True); t0 = time.time(); DL = t0 + float(os.environ.get("R12_SECONDS", "1e12")); A0 = os.path.join(data, "A0_tT.npz"); E_A0, E_A3 = 1.4085613163232, 1.4210861978551
E_R = E_A0 + (E_A3 - E_A0) / (0.064 ** 2 - 0.08 ** 2) * (0.1 ** 2 - 0.08 ** 2)
def md5():
    h = hashlib.md5()
    for f in sorted(glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "*.c"))): h.update(open(f, "rb").read())
    return h.hexdigest()
def save(obj):
    obj.update({"task": task, "wall_s": time.time() - t0, "max_rss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                "code_md5": md5(), "numpy": np.__version__})
    json.dump(obj, open(os.path.join(outd, task + ".json"), "w"), indent=1); print(json.dumps(obj)[:2000])
def relax(N, name):
    n = L.resample(A0, N, 0.1); ck = os.path.join(outd, name + ".ckpt.npz")
    n, hist = L.flow(n, 0.1, 4.0, 3000, ckpt=ck, log=True, deadline=DL)
    if n is None: return None
    np.savez(os.path.join(outd, name + ".npz"), n=n, h=0.1); return hist
if task == "gates":
    import subprocess
    exp = json.load(open(os.path.join(HERE, "gk12_expected.json")))
    got = json.loads(subprocess.run([sys.executable, "-I", os.path.join(HERE, "gk12_tests.py")], capture_output=True, text=True, check=True).stdout)
    def cmp(a, b):
        if isinstance(a, dict): return max(cmp(a[k], b[k]) for k in a)
        if isinstance(a, list): return max([abs(x - y) for x, y in zip(a, b)] + [0.0])
        return abs(a - b) / max(abs(a), 1e-300)
    gk = cmp(exp, got)
    gfile = os.path.join(outd, "blockG_raw.json")
    subprocess.run([sys.executable, "-I", os.path.join(HERE, "block_g_ref.py"), A0, "4", gfile], check=True, capture_output=True)
    G = json.load(open(gfile)); d = G["dims"]
    # LOBPCG on the full box (m = 4, 8 values), eigenvectors for the principal angles
    from scipy.sparse.linalg import LinearOperator, lobpcg
    from scipy.fft import dstn, idstn
    z = np.load(A0); n0 = R.embed7(z["n"]); h = float(z["h"]); N = n0.shape[1]; lat = R.Lat(N, h, 1.0)
    H = R.MeatHessianFast(lat, n0, "A", 4.0); m = 4; ni = N - 4; nf = ni ** 3; sc = 1.0 / (2 * lat.w)
    def tf(x): w = np.zeros((m, N, N, N)); w[:, 2:-2, 2:-2, 2:-2] = x.reshape(m, ni, ni, ni); return w
    mv = lambda x: (H.apply(tf(x))[:, 2:-2, 2:-2, 2:-2] * sc).ravel()
    k = np.arange(1, ni + 1); l1 = (2 - 2 * np.cos(np.pi * k / (ni + 1))) / h ** 2; LAP = l1[:, None, None] + l1[None, :, None] + l1[None, None, :]
    def prec(X):
        X = np.atleast_2d(X.T).T; Y = np.empty_like(X)
        for c in range(X.shape[1]):
            f = X[:, c].reshape(m, ni, ni, ni); Y[:, c] = np.stack([idstn(dstn(f[q], type=1) / (LAP + 1.0), type=1) for q in range(m)]).ravel()
        return Y
    A = LinearOperator((m * nf,) * 2, matvec=mv, matmat=lambda X: np.column_stack([mv(X[:, c]) for c in range(X.shape[1])]), dtype=float)
    M = LinearOperator((m * nf,) * 2, matvec=lambda x: prec(x[:, None])[:, 0], matmat=prec, dtype=float)
    lv, V = lobpcg(A, np.random.default_rng(0).normal(size=(m * nf, 8)), M=M, tol=1e-6, maxiter=400, largest=False)
    o = np.argsort(lv); lv, V = lv[o], V[:, o]
    b = S.algebras()[3]
    B = np.column_stack([np.einsum('ij,j...->i...', Mb, n0)[3:, 2:-2, 2:-2, 2:-2].ravel() for Mb in b])
    Qb, _ = np.linalg.qr(B); Qv, _ = np.linalg.qr(V[:, :4])
    ang = np.arccos(np.clip(np.linalg.svd(Qb.T @ Qv, compute_uv=False), -1, 1)).tolist()
    ref8 = [-9.450113687236953e-07] * 4 + [1.1250699640483535] * 4
    gm12 = all(abs(a - r) <= 1e-6 for a, r in zip(lv[:4], ref8[:4])) and all(abs(a - r) <= 1e-6 * r for a, r in zip(lv[4:8], ref8[4:]))
    br = G["broken"]; u2 = G["u2"]
    gates = {"GK12": {"pass": gk <= 1e-10, "max_rel": gk},
             "GG1": {"pass": (d["dim_g2"], d["dim_su3"], d["dim_u2"]) == (14, 8, 4)}, "GG2": {"pass": d["dim_b"] == 4},
             "GG3": {"pass": d["derivation_err"] <= 1e-12, "err": d["derivation_err"]},
             "GG4": {"pass": max(u2["su2_meat_rel"] + [u2["U1_meat_rel"]]) <= 1e-10},
             "GG5": {"pass": max(x["r"] for x in br) <= 1e-3 and max(ang) <= 0.05, "r": [x["r"] for x in br], "angles": ang},
             "GG6": {"pass": max(u2["su2_core_rel"] + u2["su2_meat_rel"]) <= 1e-10 and u2["U1_meat_rel"] <= 1e-10, **u2},
             "GG7": {"pass": G["Lambda_spread"] <= 1e-8, "spread": G["Lambda_spread"], "Lambda_eig": G["Lambda_eig"]},
             "GM12": {"pass": bool(gm12), "omega2": lv[:8].tolist()}}
    save({"gates": gates, "Lambda": G["Lambda"], "Lambda_other": G["Lambda_other"], "Lambda_cross": G["Lambda_cross"]})
elif task.startswith("relax"):
    N = int(task[5:]); hist = relax(N, task)
    if hist is None: sys.exit(0)
    extra = {}
    if N == 101: extra = {"GL1": {"pass": abs(hist[-1] - E_R) / E_R <= 0.005, "E1_N101": hist[-1], "E_R": E_R}}
    save({"N": N, "E1": hist[-1], "hist_every100": hist[::100], **extra})
elif task == "pairs":
    z = np.load(os.path.join(outd, "relax200.npz")); n1, h = z["n"], float(z["h"]); pairs = []
    for d in (3, 4, 5, 6, 7, 8):
        for kk in (0, 1, 2):
            th = kk * np.pi / 4; pairs.append({"d": float(d), "theta": th, "E": k12.eg(L.ansatz(n1, h, d, th), h, 1.0, 4.0, "A", grad=False)})
    save({"pairs": pairs})
elif task.startswith("flow_"):
    _, d, kk = task.split("_"); d = float(d); th = int(kk) * np.pi / 4
    z = np.load(os.path.join(outd, "relax200.npz")); n1, h = z["n"], float(z["h"]); n0 = L.ansatz(n1, h, d, th)
    n, hist = L.flow(n0, h, 4.0, 1500, ckpt=os.path.join(outd, task + ".ckpt.npz"), proj=L.companion_proj(n0.shape, h, d), log=True, deadline=DL)
    if n is None: sys.exit(0)
    save({"d": d, "theta": th, "E0": hist[0], "E_final": hist[-1], "hist_every100": hist[::100]})
elif task == "collect":
    J = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(outd, "*.json")) if not f.endswith("results_12.json") and not f.endswith("blockG_raw.json")}
    gates = dict(J.get("gates", {}).get("gates", {}))
    if "relax101" in J: gates["GL1"] = J["relax101"]["GL1"]
    res = {"agent": os.environ.get("R12_AGENT", "ref"), "gates": gates,
           "blockL": {"E1_N200": J.get("relax200", {}).get("E1"), "E1_N220": J.get("relax220", {}).get("E1"),
                      "pairs": J.get("pairs", {}).get("pairs", [])},
           "companion": {k: {"d": v["d"], "theta": v["theta"], "E0": v["E0"], "E_final": v["E_final"]} for k, v in J.items() if k.startswith("flow_")},
           "runs": {k: {"wall_s": v.get("wall_s"), "max_rss_MB": v.get("max_rss_MB"), "code_md5": v.get("code_md5")} for k, v in J.items()}}
    json.dump(res, open(os.path.join(outd, "results_12.json"), "w"), indent=1); print("collected", sorted(J))
else:
    sys.exit("unknown task " + task)
