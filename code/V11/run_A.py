#!/usr/bin/env python3
"""V11 Block A eigen-solver (round11_directive.md §2.4). scipy lobpcg, largest=False, tol 1e-6, maxiter 400,
preconditioner (-Δ_h + 1)^-1 by DST-I on the free interior, random start default_rng(0), batches with deflation (Y),
stop when a batch holds an eigenvalue >= 0.98 or 64 modes are found. A batch with any residual > 1e-4 is rerun with
maxiter doubled (same start block). Restartable: each accepted batch is checkpointed (values + vectors).
usage: run_A.py snapshot variant gamma m batch out.json ckdir"""
import sys, os, json, time, warnings, resource
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.sparse.linalg import LinearOperator, lobpcg
from scipy.fft import dstn, idstn
import v11lib as L

snap, variant, gamma, m, bs, out, ck = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], sys.argv[7]
os.makedirs(ck, exist_ok=True)
z = np.load(snap); n3 = np.array(z["n"], dtype=np.float64); h = float(z["h"]); N = n3.shape[1]
H = L.Meat(n3, h, variant, gamma, m); del n3
ni, nf = H.ni, H.nf; n = m * nf; sc = H.wscale


def mm(X):
    X = np.asarray(X)
    if X.ndim == 1:
        return H.apply_packed(X, sc)
    return H.apply_packed(np.ascontiguousarray(X.T), sc).T


k = np.arange(1, ni + 1); l1 = (2 - 2 * np.cos(np.pi * k / (ni + 1))) / h ** 2
DEN = l1[:, None, None] + l1[None, :, None] + l1[None, None, :] + 1.0


def prec(X):
    X = np.asarray(X); one = X.ndim == 1
    X2 = X[:, None] if one else X
    Y = np.empty_like(X2)
    for c in range(X2.shape[1]):
        f = X2[:, c].reshape(m, ni, ni, ni)
        Y[:, c] = np.stack([idstn(dstn(f[q], type=1, workers=2) / DEN, type=1, workers=2) for q in range(m)]).ravel()
    return Y[:, 0] if one else Y


A = LinearOperator((n, n), matvec=mm, matmat=mm, dtype=np.float64)
M = LinearOperator((n, n), matvec=prec, matmat=prec, dtype=np.float64)
rng = np.random.default_rng(0)
state_f = os.path.join(ck, "state.json")
state = json.load(open(state_f)) if os.path.exists(state_f) else {"batches": []}
vals, Yv = [], None
t_start = time.time()
for ib, b in enumerate(state["batches"]):        # restore accepted batches (and advance the RNG identically)
    rng.normal(size=(n, bs))
    V = np.load(os.path.join(ck, f"vec{ib}.npy"))
    Yv = V if Yv is None else np.column_stack([Yv, V]); vals += b["omega2"]
    print(f"restored batch {ib}: {np.round(b['omega2'], 6).tolist()}", flush=True)
while True:
    if state["batches"] and (max(state["batches"][-1]["omega2"]) >= 0.98 or len(vals) >= 64):
        break
    X0 = rng.normal(size=(n, bs)); maxit = 400
    while True:
        H.count = 0; t0 = time.time()
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            lv, V = lobpcg(A, X0.copy(), M=M, Y=Yv, tol=1e-6, maxiter=maxit, largest=False)
        o = np.argsort(lv); lv, V = lv[o], V[:, o]
        AV = mm(V); res = [float(np.linalg.norm(AV[:, i] - lv[i] * V[:, i]) / np.linalg.norm(V[:, i])) for i in range(bs)]
        del AV
        rec = {"omega2": lv.tolist(), "residuals": res, "matvecs": H.count, "maxiter": maxit, "wall_s": time.time() - t0,
               "warnings": [str(w.message)[:200] for w in wl]}
        print(f"batch {len(state['batches'])} maxiter {maxit}: {np.round(lv, 6).tolist()} res max {max(res):.1e} "
              f"matvecs {H.count} wall {time.time() - t0:.0f}s rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f}MB", flush=True)
        if max(res) <= 1e-4 or maxit >= 3200:
            rec["residual_ok"] = bool(max(res) <= 1e-4)
            break
        state.setdefault("rejected", []).append(rec); maxit *= 2
    np.save(os.path.join(ck, f"vec{len(state['batches'])}.npy"), V)
    state["batches"].append(rec); json.dump(state, open(state_f, "w"), indent=1)
    Yv = V if Yv is None else np.column_stack([Yv, V]); vals += lv.tolist()
allv = np.array(vals); o = np.argsort(allv)
allres = sum([b["residuals"] for b in state["batches"]], [])
ok = all(b.get("residual_ok", True) for b in state["batches"])
res = {"status": "OK" if ok else "INVALID", "m": m, "variant": variant, "gamma": gamma, "snapshot": os.path.basename(snap),
       "N": N, "h": h, "omega2": allv[o].tolist(), "residuals": [allres[i] for i in o],
       "matvecs": int(sum(b["matvecs"] for b in state["batches"]) + sum(b["matvecs"] for b in state.get("rejected", []))),
       "wall_s": float(sum(b["wall_s"] for b in state["batches"]) + sum(b["wall_s"] for b in state.get("rejected", []))),
       "max_rss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "batches": state["batches"],
       "rejected_batches": state.get("rejected", [])}
json.dump(res, open(out, "w"), indent=1)
print("omega2:", np.round(allv[o], 6).tolist(), "status", res["status"], flush=True)
