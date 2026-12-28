#!/usr/bin/env python3
"""S12 task runner, Round 12 (own implementation).
usage: python3 -I run12.py TASK OUTDIR [DATA_DIR]
  TASK: gates | relax101 | relax200 | relax220 | pairs | flow_<d>_<k> (theta = k pi/4) | collect
        test_* tasks (small, labelled TEST): test_gk | test_relax | test_flow
  Writes OUTDIR/<task>.json when finished. Long tasks honour R12_SECONDS: checkpoint in OUTDIR, exit 0, no JSON.
  pairs and flow_* read OUTDIR/relax200.npz. collect merges OUTDIR/*.json into OUTDIR/results_12.json."""
import sys, os, json, time, glob, hashlib, resource, datetime
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
import s12

AGENT = "S12"
E_A0, E_A3 = 1.4085613163232, 1.4210861978551          # relaxed Round 10 knots (S6-A = S6-0 on core-plane fields)
C_H2 = (E_A3 - E_A0) / (0.064 ** 2 - 0.08 ** 2)
E_R = E_A0 + C_H2 * (0.1 ** 2 - 0.08 ** 2)              # directive section 4: 1.388991
H_L, GAMMA, MU, STEPS_RELAX, STEPS_FLOW = 0.1, 4.0, 1.0, 3000, 1500
DS = (3, 4, 5, 6, 7, 8); THETAS = (0, 1, 2)            # theta = k pi / 4


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def code_md5():
    h = hashlib.md5()
    for f in sorted(glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "*.cpp")) + [os.path.join(HERE, "build.sh")]):
        h.update(open(f, "rb").read())
    return h.hexdigest()


def log(msg):
    print(f"[{utc()}] {msg}", flush=True)


def main():
    task, outd = sys.argv[1], sys.argv[2]
    data = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "..", "data")
    os.makedirs(outd, exist_ok=True)
    t0 = time.time(); start = utc(); md5 = code_md5()
    deadline = t0 + float(os.environ.get("R12_SECONDS", "1e12"))
    A0 = os.path.join(data, "A0_tT.npz")
    runid = os.environ.get("GITHUB_RUN_ID", "local")
    log(f"LEDGER START task={task} run={runid} md5={md5} cmd=run12.py {task} {outd} {data}")

    def finish(obj, status="DONE"):
        obj.update({"task": task, "agent": AGENT, "start_utc": start, "end_utc": utc(), "wall_s": time.time() - t0,
                    "max_rss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, "code_md5": md5,
                    "run_id": runid, "numpy": np.__version__, "status": status})
        json.dump(obj, open(os.path.join(outd, task + ".json"), "w"), indent=1)
        log(f"LEDGER END task={task} run={runid} status={status} wall_s={obj['wall_s']:.0f} max_rss_MB={obj['max_rss_MB']:.0f}")

    def segment_end(it):
        log(f"LEDGER END task={task} run={runid} status=SEGMENT_CHECKPOINT step={it} wall_s={time.time() - t0:.0f} "
            f"max_rss_MB={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0:.0f}")

    def relax(N, name, src=A0, h=H_L, steps=STEPS_RELAX):
        ck = os.path.join(outd, name + ".ckpt.npz")
        K = s12.Kernel(N, h, MU, GAMMA, "A"); F = s12.Flow(K)
        if os.path.exists(ck):
            z = np.load(ck); n = z["n"]; state = (z["v"], int(z["it"]), z["hist"]); log(f"resume from step {int(z['it'])}")
        else:
            n = s12.resample_knot(src, N, h); state = None
        n, hist, done = F.run(n, steps, state=state, ckpt=ck, deadline=deadline, log=log)
        if not done:
            segment_end(len(hist) - 1); return None, hist
        np.savez(os.path.join(outd, name + ".npz"), n=n, h=h)
        return n, hist

    if task == "gates" or task == "test_gk":
        import gk12, blockg
        exp = json.load(open(os.path.join(HERE, "gk12_expected.json")))
        got = gk12.compute(); gk = gk12.compare(exp, got)
        gates = {"GK12": {"pass": bool(gk <= 1e-10), "max_rel": gk, "values": got}}
        if task == "test_gk":
            finish({"gates": gates, "label": "TEST"}); return
        G = blockg.measure(A0, GAMMA, modes=True, log=log, deadline=deadline - 900)
        d = G["dims"]; br = G["broken"]; u2 = G["u2"]; md = G["modes"]
        ref8 = [-9.4501e-7] * 4 + [1.1250700] * 4
        om = md["omega2"]
        gm_near = max(abs(a - r) for a, r in zip(om[:4], ref8[:4]))
        gm_quart = max(abs(a - r) / r for a, r in zip(om[4:8], ref8[4:]))
        gates.update({
            "GG1": {"pass": bool((d["g2"], d["su3"], d["u2"]) == (14, 8, 4)), "dims": d},
            "GG2": {"pass": bool(d["b"] == 4 and G["dims_su3_e3_err"] <= 1e-12), "dim_b": d["b"], "su3_e3_err": G["dims_su3_e3_err"]},
            "GG3": {"pass": bool(G["derivation_err"] <= 1e-12), "derivation_err": G["derivation_err"]},
            "GG4": {"pass": bool(max(u2["u2_meat_rel"]) <= 1e-10), "u2_meat_rel": u2["u2_meat_rel"]},
            "GG5": {"pass": bool(max(x["r"] for x in br) <= 1e-3 and max(md["principal_angles"]) <= 0.05),
                    "r": [x["r"] for x in br], "principal_angles": md["principal_angles"],
                    "rayleigh_omega2": [x["rayleigh_omega2"] for x in br]},
            "GG6": {"pass": bool(max(u2["su2_core_rel"] + u2["su2_meat_rel"]) <= 1e-10 and u2["u1_meat_rel"] <= 1e-10),
                    "su2_core_rel": u2["su2_core_rel"], "su2_meat_rel": u2["su2_meat_rel"],
                    "u1_core_rel": u2["u1_core_rel"], "u1_meat_rel": u2["u1_meat_rel"]},
            "GG7": {"pass": bool(G["Lambda_spread"] <= 1e-8), "spread": G["Lambda_spread"], "Lambda_eig": G["Lambda_eig"]},
            "GM12": {"pass": bool(gm_near <= 1e-6 and gm_quart <= 1e-6), "omega2": om, "near_zero_abs_dev": gm_near,
                     "quartet_rel_dev": gm_quart, "residuals": md["residuals"], "reference": ref8},
        })
        finish({"gates": gates, "blockG": G})
    elif task.startswith("relax"):
        N = int(task[5:])
        n, hist = relax(N, task)
        if n is None: return
        obj = {"N": N, "h": H_L, "steps": len(hist) - 1, "E1": hist[-1], "hist_every100": hist[::100],
               "dE_last500": hist[-501] - hist[-1]}
        if N == 101:
            rel = abs(hist[-1] - E_R) / E_R
            obj["GL1"] = {"pass": bool(rel <= 0.005), "E1_N101": hist[-1], "E_R": E_R, "rel_dev": rel}
        finish(obj)
    elif task == "pairs":
        z = np.load(os.path.join(outd, "relax200.npz")); n1 = z["n"]; h = float(z["h"]); N = n1.shape[1]
        K = s12.Kernel(N, h, MU, GAMMA, "A"); A = s12.algebras()
        X = s12.unit_rotation_generator(A["b"][0])
        E1 = K.eg(n1, grad=False)
        pairs = []
        for d in DS:
            for k in THETAS:
                th = k * np.pi / 4
                E = K.eg(s12.product_ansatz(n1, h, float(d), s12.rotation(X, th)), grad=False)
                pairs.append({"d": float(d), "theta": th, "E": E}); log(f"pair d={d} theta={th:.6f} E={E:.13f}")
        # check (unscored): another unit broken direction, mixed, gives the same E at d = 4 and 8
        Y = s12.unit_rotation_generator(0.6 * A["b"][1] + 0.8 * A["b"][3])
        xchk = []
        for d in (4, 8):
            for k in (1, 2):
                th = k * np.pi / 4
                E = K.eg(s12.product_ansatz(n1, h, float(d), s12.rotation(Y, th)), grad=False)
                xchk.append({"d": float(d), "theta": th, "E": E})
        finish({"E1_recomputed": E1, "pairs": pairs, "X_independence_check": xchk})
    elif task.startswith("flow_"):
        _, d, k = task.split("_"); d = float(d); th = int(k) * np.pi / 4
        z = np.load(os.path.join(outd, "relax200.npz")); n1 = z["n"]; h = float(z["h"]); N = n1.shape[1]
        A = s12.algebras(); X = s12.unit_rotation_generator(A["b"][0])
        K = s12.Kernel(N, h, MU, GAMMA, "A"); F = s12.Flow(K, A["b"])
        ck = os.path.join(outd, task + ".ckpt.npz")
        if os.path.exists(ck):
            zc = np.load(ck); n = zc["n"]; state = (zc["v"], int(zc["it"]), zc["hist"]); log(f"resume from step {int(zc['it'])}")
        else:
            n = s12.product_ansatz(n1, h, d, s12.rotation(X, th)); state = None
        n, hist, done = F.run(n, STEPS_FLOW, state=state, ckpt=ck, deadline=deadline, log=log)
        if not done:
            segment_end(len(hist) - 1); return
        finish({"d": d, "theta": th, "E0": hist[0], "E_final": hist[-1], "hist_every100": hist[::100],
                "proj_ranks_last": getattr(F, "last_ranks", None)})
    elif task == "test_relax":                     # TEST: coarse grid, few steps, checkpoint/resume exactness
        N = 40; h = 0.25; steps = 60
        nA, hA = relax(N, "test_relax_a", h=h, steps=steps)
        os.environ["R12_SECONDS"] = "0"
        ck = os.path.join(outd, "test_relax_b.ckpt.npz")
        K = s12.Kernel(N, h, MU, GAMMA, "A"); F = s12.Flow(K)
        n = s12.resample_knot(A0, N, h)
        n1, hist1, done1 = F.run(n, 30, ckpt=ck, every=10, log=None)
        z = np.load(ck); n2, hist2, done2 = F.run(z["n"], steps, state=(z["v"], int(z["it"]), z["hist"]), ckpt=ck, log=None)
        finish({"label": "TEST", "E_straight": hA[-1], "E_resumed": hist2[-1], "resume_diff": abs(hA[-1] - hist2[-1]),
                "field_diff": float(np.abs(nA - n2).max())})
    elif task == "test_flow":                      # TEST: companion flow mechanics on a coarse grid
        N = 40; h = 0.25
        n1 = s12.resample_knot(A0, N, h); A = s12.algebras(); X = s12.unit_rotation_generator(A["b"][0])
        K = s12.Kernel(N, h, MU, GAMMA, "A"); F = s12.Flow(K, A["b"])
        n = s12.product_ansatz(n1, h, 3.0, s12.rotation(X, np.pi / 2))
        n, hist, done = F.run(n, 20, log=log, log_every=5)
        finish({"label": "TEST", "E0": hist[0], "E_final": hist[-1], "ranks": F.last_ranks})
    elif task == "collect":
        J = {}
        for f in glob.glob(os.path.join(outd, "*.json")):
            b = os.path.basename(f)[:-5]
            if b.startswith("results_12"): continue
            try: J[b] = json.load(open(f))
            except Exception as e: log(f"skip {f}: {e}")
        gates = dict(J.get("gates", {}).get("gates", {}))
        if "relax101" in J: gates["GL1"] = J["relax101"]["GL1"]
        res = {"agent": AGENT, "gates": gates,
               "blockG": J.get("gates", {}).get("blockG"),
               "blockL": {"E1_N200": J.get("relax200", {}).get("E1"), "E1_N220": J.get("relax220", {}).get("E1"),
                          "E1_N101": J.get("relax101", {}).get("E1"),
                          "pairs": J.get("pairs", {}).get("pairs", []),
                          "X_independence_check": J.get("pairs", {}).get("X_independence_check")},
               "companion": {k: {"d": v["d"], "theta": v["theta"], "E0": v["E0"], "E_final": v["E_final"]}
                             for k, v in J.items() if k.startswith("flow_")},
               "runs": {k: {x: v.get(x) for x in ("status", "start_utc", "end_utc", "wall_s", "max_rss_MB", "code_md5", "run_id")}
                        for k, v in J.items()}}
        json.dump(res, open(os.path.join(outd, "results_12.json"), "w"), indent=1)
        log(f"collected {sorted(J)}")
    else:
        sys.exit("unknown task " + task)


if __name__ == "__main__":
    main()
