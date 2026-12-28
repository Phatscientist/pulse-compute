#!/usr/bin/env python3
"""V12 (Round 12) task runner. usage: python3 -I run12.py TASK OUTDIR [DATA_DIR]
TASK: gates | relax101 | relax200 | pairs | collect     (V12 scope: no relax220, no companion flows)
  gates     GK12 (kit random fields rebuilt, V12 kernel), GG1-GG7 and GM12 on A0 (Block G, LOBPCG); A3 check if present
  relaxN    A0 resampled to h 0.1, N^3 box, 3000 steps arrested Newton flow; OUTDIR/relaxN.npz (site-major n), GL1 for N 101
  pairs     product ansatz energies at d = 4, 8 and theta = 0, pi/4, pi/2 from OUTDIR/relax200.npz
  collect   OUTDIR/results_12.json in the score_p12.py shape
Honours R12_SECONDS: before that much time passes a relax task saves a checkpoint and exits 0 without <task>.json."""
import sys, os, json, time, glob, hashlib, resource
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
task = sys.argv[1]
if task != "collect":                                  # collect runs without the compiled kernel
    import oct12, v12lib as V

task, outd = sys.argv[1], sys.argv[2]
data = sys.argv[3] if len(sys.argv) > 3 else "data"
os.makedirs(outd, exist_ok=True)
T0 = time.time()
DEADLINE = T0 + float(os.environ.get("R12_SECONDS", "1e12")) - 300.0
A0 = os.path.join(data, "A0_tT.npz"); A3 = os.path.join(data, "A3_tT.npz")
H_L, GAMMA, STEPS = 0.1, 4.0, 3000
TEST = os.path.exists(os.path.join(HERE, "TEST_MODE"))  # cheap pipeline test (labelled TEST); absent in production
if TEST:
    STEPS = 400
E_A0, E_A3 = 1.4085613, 1.4210862                       # directive section 4 (relaxed Round 10 knots)
C_H2 = (E_A3 - E_A0) / (0.064 ** 2 - 0.08 ** 2)
E_R = 1.388991                                          # directive section 4 (stated value)
E_R_formula = E_A0 + C_H2 * (0.1 ** 2 - 0.08 ** 2)


def log(s):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] {s}", flush=True)


def code_md5():
    h = hashlib.md5()
    for f in sorted(glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "*.cpp"))
                    + glob.glob(os.path.join(HERE, "*.sh")) + glob.glob(os.path.join(HERE, "*.json"))):
        h.update(os.path.basename(f).encode()); h.update(open(f, "rb").read())
    return h.hexdigest()


def save(obj):
    obj.update({"task": task, "agent": "V12", "wall_s": time.time() - T0, "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(T0)),
                "end_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "max_rss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "code_md5": code_md5(),
                "numpy": np.__version__, "run_id": os.environ.get("GITHUB_RUN_ID"), "omp_threads": os.environ.get("OMP_NUM_THREADS")})
    json.dump(obj, open(os.path.join(outd, task + ".json"), "w"), indent=1)
    print(json.dumps(obj)[:3000], flush=True)


def gk12():
    """GK12: the kit's deterministic test fields (gk12_tests.py construction), V12's kernel, ansatz and X."""
    N, h = 24, 0.1
    fixed = V.fixed_mask(N)
    c = (np.arange(N) - (N - 1) / 2) * h; X, Y, Z = np.meshgrid(c, c, c, indexing="ij"); env = np.exp(-(X**2 + Y**2 + Z**2) / 0.5)
    rng = np.random.default_rng(2028)
    n7 = 0.6 * env * rng.normal(size=(7, N, N, N)); n7[2] += 1.0; n7 /= np.sqrt((n7 * n7).sum(0)); n7[:, fixed] = np.eye(7)[2][:, None]
    v7 = env * rng.normal(size=(7, N, N, N)); v7[:, fixed] = 0.0
    n3 = 0.8 * env * rng.normal(size=(3, N, N, N)); n3[2] += 1.0; n3 /= np.sqrt((n3 * n3).sum(0)); n3[:, fixed] = np.eye(3)[2][:, None]
    ns, vs = V.to_site(n7), V.to_site(v7)
    Xg, info = oct12.unit_broken_X()
    got = {"X_eigs_abs": info["eig_abs"]}
    for var, gm in (("0", 0.0), ("A", 4.0)):
        E, g = V.energy_grad(ns, h, gm, variant=var)
        got[f"S6-{var}_g{gm:g}"] = {"energy7(n7)": E, "grad7(n7).v7": float((g * vs).sum())}
    n1 = np.zeros((N, N, N, 7)); n1[..., :3] = V.to_site(n3)
    for th in (0.0, np.pi / 4, np.pi / 2):
        got[f"ansatz_d0.6_theta{th:.6f}_E"] = V.energy_grad(V.ansatz(n1, h, 0.6, th, Xg), h, GAMMA, want_grad=False)
    exp = json.load(open(os.path.join(HERE, "gk12_expected.json")))
    rows = {}
    def cmp(path, a, b):
        if isinstance(a, dict):
            for k in a: cmp(path + "/" + k, a[k], b[k])
        elif isinstance(a, list):
            rows[path] = max([abs(x - y) for x, y in zip(a, b)] + [0.0])
        else:
            rows[path] = abs(a - b) / max(abs(a), 1e-300)
    cmp("", exp, got)
    mx = max(rows.values())
    return {"pass": mx <= 1e-10, "max_rel": mx, "rel": rows, "got": got, "X_info": info}


def relax(N):
    global DEADLINE
    z = np.load(A0)
    if TEST:
        N = 80 if N == 200 else 60
        if not os.path.exists(os.path.join(outd, task + ".ckpt.npz")):
            DEADLINE = T0 + 20.0                        # force a segment break in TEST mode
    n = V.resample_core(z["n"], float(z["h"]), N, H_L)
    E_res = V.energy_grad(n, H_L, GAMMA, want_grad=False)
    log(f"resampled A0 -> N {N}, h {H_L}: E {E_res:.13f}")
    ck = os.path.join(outd, task + ".ckpt.npz")
    n, hist = V.flow(n, H_L, STEPS, ckpt=ck, gamma=GAMMA, deadline=DEADLINE, log=log)
    if n is None:
        return None
    np.savez(os.path.join(outd, task + ".npz"), n=n, h=H_L)
    E, g = V.energy_grad(n, H_L, GAMMA); fx = V.fixed_mask(N)
    t = g - (g * n).sum(-1)[..., None] * n; t[fx] = 0.0; a = t / (2 * V.NORM * H_L ** 3)
    return {"N": N, "h": H_L, "steps": len(hist) - 1, "E_resampled": hist[0], "E1": hist[-1], "E1_recomputed": E,
            "hist_every100": hist[::100], "hist_last10": hist[-10:], "accel_max": float(np.abs(a).max()),
            "accel_l2": float(np.sqrt((a * a).sum())), "meat_max": float(np.abs(n[..., 3:]).max()),
            "n3_min": float(n[..., 2].min())}


if task == "gates":
    import blockg12
    G = gk12(); log(f"GK12 max_rel {G['max_rel']:.3e} pass {G['pass']}")
    res = blockg12.run(A0, A3 if os.path.exists(A3) else None, log=log, maxiter=3 if TEST else 500)
    res["gates"]["GK12"] = G
    save(res)
elif task.startswith("relax"):
    N = int(task[5:])
    r = relax(N)
    if r is None:
        sys.exit(0)
    if N == 101:
        rel = abs(r["E1"] - E_R) / E_R
        r["GL1"] = {"pass": rel <= 0.005, "E1_N101": r["E1"], "E_R": E_R, "E_R_formula": E_R_formula, "c": C_H2, "rel_dev": rel}
    r["TEST"] = TEST
    save(r)
elif task == "pairs":
    z = np.load(os.path.join(outd, "relax200.npz")); n1 = np.ascontiguousarray(z["n"]); h = float(z["h"])
    E1 = V.energy_grad(n1, h, GAMMA, want_grad=False)
    X, info = oct12.unit_broken_X()
    pairs = []
    DS = (0.4, 0.8) if TEST else (4, 8)
    for d in DS:
        for k in (0, 1, 2):
            th = k * np.pi / 4
            E = V.energy_grad(V.ansatz(n1, h, float(d), th, X), h, GAMMA, want_grad=False)
            pairs.append({"d": float(d), "theta": th, "E": E, "E_int": E - 2 * E1})
            log(f"d {d} theta {th:.6f} E {E:.15f} E_int {E - 2 * E1:.6e}")
    Ei = {(p["d"], round(p["theta"], 6)): p["E_int"] for p in pairs}
    t1, t2 = round(np.pi / 4, 6), round(np.pi / 2, 6)
    derived = {f"{d:g}": {"dE": Ei[(d, t2)] - Ei[(d, 0.0)], "angle_ratio": (Ei[(d, t1)] - Ei[(d, 0.0)]) / (Ei[(d, t2)] - Ei[(d, 0.0)])}
               for d in map(float, DS)}
    if not TEST:
        derived["ratio_dE8_dE4"] = derived["8"]["dE"] / derived["4"]["dE"]
        derived["kappa_two_point"] = -np.log(abs(8 * derived["8"]["dE"]) / abs(4 * derived["4"]["dE"])) / 4.0
    save({"TEST": TEST, "E1_check": E1, "X_info": info, "pairs": pairs, "derived": derived})
elif task == "collect":
    J = {}
    for f in glob.glob(os.path.join(outd, "*.json")):
        b = os.path.basename(f)[:-5]
        if b in ("gates", "relax101", "relax200", "pairs"):
            J[b] = json.load(open(f))
    gates = dict(J.get("gates", {}).get("gates", {}))
    if "relax101" in J:
        gates["GL1"] = J["relax101"]["GL1"]
    res = {"agent": "V12", "TEST": TEST, "gates": gates,
           "blockL": {"E1_N200": J.get("relax200", {}).get("E1"), "E1_N220": None,
                      "E1_N101": J.get("relax101", {}).get("E1"),
                      "pairs": [{k: p[k] for k in ("d", "theta", "E")} for p in J.get("pairs", {}).get("pairs", [])],
                      "derived_V12": J.get("pairs", {}).get("derived")},
           "blockG": {"A0": J.get("gates", {}).get("blockG_A0"), "A3": J.get("gates", {}).get("blockG_A3")},
           "runs": {k: {x: v.get(x) for x in ("wall_s", "max_rss_MB", "code_md5", "start_utc", "end_utc", "run_id")} for k, v in J.items()}}
    json.dump(res, open(os.path.join(outd, "results_12.json"), "w"), indent=1)
    print("collected", sorted(J))
else:
    sys.exit("unknown task " + task)
