#!/usr/bin/env python3
"""V11 Block B: H1-D free-fall continuum series, one run (round11_directive.md §4 = round11_plan.md §3.2).

usage: python3 -I laneB_v11.py H1_MODEL s profile m0 sigma_base out.json [--gate-dir DIR]
  H1_MODEL    path to round11_kit/reference/h1_reference_model.py (imported by path; only chain() and mech_gate()
              are used, the D2 recipe itself is re-implemented here from the directive + lane_b_ref.py description)
  s           integer scale (1, 2, 4, 8)
  profile     coherent | additive
  m0          0.15 | 0.3
  sigma_base  12 (primary) or 24 (secondary); sigma = sigma_base * s
  out.json    result file (run ID = {profile}_m{m0}_s{s}_sig{sigma})
  alternative: python3 -I laneB_v11.py --gb1 RUN_DIR GATE_DIR   (only (re)write GATE_DIR/GB1.json)
  --gate-dir  if given and the run is the GB1 case (s 1, m0 0.3, sigma 12), (re)write DIR/GB1.json from whatever
              GB1 runs (coherent / additive) are present next to out.json.

Model (ell = 3, U0 = 0.35, w = 50 s, L = 1000 s, T = 60 sqrt(s), 61 samples):
  f(x) = exp(-2 U0 exp(-x^2 / 2 w^2)); kept sites = mech gate of the Fibonacci chain with capacity f.
  relay H_R = -i kappa d exp(-d^2/2 ell^2) (|d| <= 6 ell), kappa = 1/(rho0 sqrt(2 pi) ell^3).
  S_i = sum_{j != i, |d| <= 6 ell} exp(-d^2/ell^2); S0 = mean S on the full chain; profile p = sqrt(S/S0) (coherent)
  or S/S0 (additive); Dirac H = [[H_R, m0 p], [m0 p, -H_R]].
  Packet: Gaussian (sigma) at x = w, at rest, equal R/L amplitudes; positive-energy projection by the Gaussian spectral
  window sum_t g(t) e^{-iHt} psi0, g = exp(-t^2/2tau^2) exp(i m_loc t), tau = 3/m_loc, m_loc = m0 p(w),
  t in [-6 tau, 6 tau] step 0.5 (n = ceil(24 tau) + 1 samples, uniform).
  Evolve 0..T (61 samples) with expm_multiply; a_meas = 2 * quadratic coefficient of the centroid fit;
  a_pred(t) = -sum_x P(x,t) f(x)^2 d/dx ln(smooth(p)), smooth = Gaussian (2 ell, cut 12 ell) row-normalised average;
  ratio_P0 = a_meas / a_pred(0), ratio_tavg = a_meas / mean_t a_pred(t).
Memory: no dense N x N matrix is ever formed; windowed trajectory accumulated in chunks (no full trajectory stored).
"""
import sys, os, json, time, hashlib, resource, importlib.util
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

ELL, U0 = 3.0, 0.35
GB1_REF = {"coherent": 0.754, "additive": 0.604}
GB1_BAND = 0.01


def run_id(profile, m0, s, sigma):
    return f"{profile}_m{m0:g}_s{s}_sig{sigma:g}"


def pair_matrix(x, fn, cut, dtype=float):
    """Sparse symmetric-pattern matrix A_ij = fn(x_j - x_i) for |x_j - x_i| <= cut (x sorted), diagonal included.
    Built by offsets k = 1, 2, ... (vectorised), not row by row."""
    n = len(x)
    rows, cols, vals = [np.arange(n)], [np.arange(n)], [fn(np.zeros(n)).astype(dtype)]
    k = 1
    while k < n:
        d = x[k:] - x[:-k]
        ok = d <= cut
        if not ok.any():
            break
        i = np.nonzero(ok)[0]
        rows += [i, i + k]; cols += [i + k, i]
        vals += [fn(d[ok]).astype(dtype), fn(-d[ok]).astype(dtype)]
        k += 1
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))


def evolve_chunks(H, psi, times, chunk=48):
    """yield (t_k, e^{-iH t_k} psi) for uniformly spaced increasing times >= 0, in chunks.
    (scipy expm_multiply returns wrong samples for stop < start, so negative times are handled by the caller.)"""
    times = np.asarray(times)
    assert times[0] >= 0 and np.all(np.diff(times) > 0)
    cur, tcur = psi, 0.0
    for a in range(0, len(times), chunk):
        tt = times[a:a + chunk]
        # first move from tcur to tt[0], then sample the chunk uniformly
        if tt[0] != tcur:
            cur = expm_multiply(-1j * (tt[0] - tcur) * H, cur)
            tcur = tt[0]
        if len(tt) == 1:
            yield tt[0], cur
            continue
        blk = expm_multiply(-1j * H, cur, start=0.0, stop=tt[-1] - tt[0], num=len(tt), endpoint=True)
        for j in range(len(tt)):
            yield tt[j], blk[j]
        cur, tcur = blk[-1], tt[-1]
        del blk


def main():
    a = sys.argv[1:]
    if a and a[0] == "--gb1":          # gate only: laneB_v11.py --gb1 RUN_DIR GATE_DIR
        write_gb1(a[1], a[2]); return
    gate_dir = None
    if "--gate-dir" in a:
        i = a.index("--gate-dir"); gate_dir = a[i + 1]; a = a[:i] + a[i + 2:]
    h1path, s, profile, m0, sbase, out = a[0], int(a[1]), a[2], float(a[3]), float(a[4]), a[5]
    assert profile in ("coherent", "additive")
    t0 = time.time()
    code_md5 = hashlib.md5(open(os.path.abspath(__file__), "rb").read()).hexdigest()
    spec = importlib.util.spec_from_file_location("h1_reference_model", h1path)
    h1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(h1)

    w, L, sig, T = 50.0 * s, 1000.0 * s, sbase * s, 60.0 * np.sqrt(s)
    rid = run_id(profile, m0, s, sig)
    fcap = lambda xv: np.exp(-2.0 * U0 * np.exp(-xv ** 2 / (2.0 * w ** 2)))

    xf, _ = h1.chain(L)
    rho0 = len(xf) / (xf.max() - xf.min())
    keep = h1.mech_gate(xf, fcap(xf))
    x = xf[keep]; N = len(x)
    kappa = 1.0 / (rho0 * np.sqrt(2 * np.pi) * ELL ** 3)

    gauss2 = lambda d: np.exp(-d ** 2 / ELL ** 2)
    S0 = float((np.asarray(pair_matrix(xf, gauss2, 6 * ELL).sum(axis=1)).ravel() - 1.0).mean())
    S = np.asarray(pair_matrix(x, gauss2, 6 * ELL).sum(axis=1)).ravel() - 1.0
    p = np.sqrt(S / S0) if profile == "coherent" else S / S0
    Wm = pair_matrix(x, lambda d: np.exp(-d ** 2 / (2 * (2 * ELL) ** 2)), 12 * ELL)
    wsum = np.asarray(Wm.sum(axis=1)).ravel()
    psm = (Wm @ p) / wsum
    dlnp = np.gradient(np.log(psm), x)
    del Wm

    HR = pair_matrix(x, lambda d: -1j * kappa * d * np.exp(-0.5 * (d / ELL) ** 2), 6 * ELL, dtype=complex)
    Md = sp.diags(m0 * p)
    H = sp.bmat([[HR, Md], [Md, -HR]], format="csr")
    del HR

    up = np.exp(-(x - w) ** 2 / (4 * sig ** 2)); up /= np.linalg.norm(up)
    psi0 = (np.concatenate([up, up]) / np.sqrt(2)).astype(complex)
    mloc = m0 * float(np.interp(w, x, p))
    tau = 3.0 / mloc; Tw = 6.0 * tau
    nw = int(np.ceil(2 * Tw / 0.5)) + 1
    tw = np.linspace(-Tw, Tw, nw)
    acc = np.zeros(2 * N, complex)
    # positive half (t >= 0) forward from psi0, negative half (t < 0) backward from psi0
    neg, pos = tw[tw < 0][::-1], tw[tw >= 0]
    for tk, v in evolve_chunks(H, psi0, pos):
        acc += np.exp(-tk ** 2 / (2 * tau ** 2) + 1j * mloc * tk) * v
    for tk, v in evolve_chunks(-H, psi0, -neg):          # e^{-iHt} = e^{-i(-H)(-t)}: expm_multiply needs stop > start
        tk = -tk
        acc += np.exp(-tk ** 2 / (2 * tau ** 2) + 1j * mloc * tk) * v
    psip = acc / np.linalg.norm(acc)
    del acc

    tf = np.linspace(0.0, T, 61)
    xc = np.empty(61); wid = np.empty(61); ap = np.empty(61)
    force = fcap(x) ** 2 * dlnp
    for k, (tk, v) in enumerate(evolve_chunks(H, psip, tf)):
        P = np.abs(v[:N]) ** 2 + np.abs(v[N:]) ** 2; P /= P.sum()
        xc[k] = P @ x
        wid[k] = np.sqrt(P @ (x - xc[k]) ** 2)
        ap[k] = -(P @ force)
    a_meas = 2.0 * np.polyfit(tf, xc, 2)[0]
    dk_ell = mloc * abs(ap[0]) / fcap(w) ** 2 * T * ELL
    res = {"status": "OK", "id": rid, "agent": "V11", "s": s, "profile": profile, "m0": m0, "sigma": sig,
           "sigma_base": sbase, "T": T, "sites": int(N), "full_sites": int(len(xf)), "m_loc": mloc, "tau": tau,
           "window_samples": nw, "a_meas": float(a_meas), "a_pred_P0": float(ap[0]), "a_pred_tavg": float(ap.mean()),
           "ratio_P0": float(a_meas / ap[0]), "ratio_tavg": float(a_meas / ap.mean()), "dk_ell": float(dk_ell),
           "width0": float(wid[0]), "widthT": float(wid[-1]), "x0": float(xc[0]), "xT": float(xc[-1]),
           "wall_s": time.time() - t0, "max_rss_MB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
           "code_md5": code_md5, "numpy": np.__version__}
    import scipy
    res["scipy"] = scipy.__version__
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ("id", "ratio_P0", "ratio_tavg", "dk_ell", "wall_s", "max_rss_MB")}), flush=True)

    if gate_dir and s == 1 and m0 == 0.3 and sbase == 12:
        write_gb1(os.path.dirname(os.path.abspath(out)), gate_dir)


def write_gb1(run_dir, gate_dir):
    det, ok = {}, True
    for prof, ref in GB1_REF.items():
        f = os.path.join(run_dir, run_id(prof, 0.3, 1, 12) + ".json")
        if not os.path.exists(f):
            det[prof] = {"status": "NOT RUN", "ref": ref}; ok = False; continue
        r = json.load(open(f))
        if r.get("status") != "OK":
            det[prof] = {"status": r.get("status"), "ref": ref}; ok = False; continue
        d = r["ratio_P0"] - ref
        dt = r["ratio_tavg"] - ref
        det[prof] = {"ratio_P0": r["ratio_P0"], "ratio_tavg": r["ratio_tavg"], "ref": ref, "diff": d,
                     "pass": bool(abs(d) <= GB1_BAND), "diff_tavg_info": dt, "pass_tavg_info": bool(abs(dt) <= GB1_BAND)}
        ok = ok and abs(d) <= GB1_BAND
    os.makedirs(gate_dir, exist_ok=True)
    g = {"gate": "GB1", "band": GB1_BAND, "quantity": "ratio_P0 at s 1, m0 0.3, sigma 12 (ratio_tavg comparison recorded as info)", "pass": bool(ok), "detail": det}
    with open(os.path.join(gate_dir, "GB1.json"), "w") as fh:
        json.dump(g, fh, indent=1)
    print("GB1", json.dumps(g), flush=True)


if __name__ == "__main__":
    main()
