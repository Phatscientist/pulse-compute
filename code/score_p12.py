#!/usr/bin/env python3
"""Round 12 scorer (P12-L1, P12-L2). usage: python3 -I score_p12.py results_12.json
results JSON (each agent writes this shape):
  {"agent": "S12"|"V12",
   "gates": {"GG1".."GG7", "GM12", "GK12", "GL1": {"pass": true|false, ...details}},
   "blockL": {"E1_N200": float, "E1_N220": float|null,
              "pairs": [{"d": 3, "theta": 0.0, "E": float}, ...]}}     theta in radians (0, pi/4, pi/2)
P12-M2 is a derivation and is scored in the coordinator's report, not here."""
import sys, json, math
import numpy as np
r = json.load(open(sys.argv[1])); g = r.get("gates", {}); L = r["blockL"]
gate_ok = lambda k: bool(g.get(k, {}).get("pass", False))
E1 = L["E1_N200"]; F = max(1e-10, 10 * abs(E1 - L["E1_N220"])) if L.get("E1_N220") is not None else None
Eint = {}
for p in L["pairs"]:
    Eint[(round(p["d"], 6), round(p["theta"], 6))] = p["E"] - 2 * E1
t0, t2 = 0.0, round(math.pi / 2, 6)
dE = {d: Eint[(d, t2)] - Eint[(d, t0)] for (d, t) in Eint if t == t0 and (d, t2) in Eint}
out = {"agent": r.get("agent"), "floor_F": F, "E1": E1, "dE": {str(k): v for k, v in sorted(dE.items())}, "verdicts": {}}
blocked = [k for k in ("GK12", "GL1") if not gate_ok(k)]
below = lambda x: F is None or abs(x) < F
# P12-L2
if blocked: v2 = f"UNRESOLVED (gate {', '.join(blocked)} failed)"
elif 8.0 not in dE or 4.0 not in dE: v2 = "UNRESOLVED (d = 4 or 8 missing)"
elif below(dE[8.0]): v2 = "UNRESOLVED (|dE(8)| below floor)"
else: v2 = "PASS" if abs(dE[8.0]) < abs(dE[4.0]) else "FAIL"
out["verdicts"]["P12-L2"] = v2
# P12-L1
ds = sorted(d for d in dE if 4.0 <= d <= 8.0)
if blocked: v1 = f"UNRESOLVED (gate {', '.join(blocked)} failed)"
elif len(ds) < 3: v1 = "UNRESOLVED (fewer than 3 distances in 4..8)"
elif any(below(dE[d]) for d in ds): v1 = "UNRESOLVED (a dE in 4..8 is below floor)"
else:
    x = np.array(ds); y = np.log(np.abs(x * np.array([dE[d] for d in ds])))
    A = np.vstack([x, np.ones_like(x)]).T; (slope, icpt), *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = float(np.abs(y - (slope * x + icpt)).max()); kappa = -float(slope)
    out["L1_fit"] = {"d": ds, "kappa": kappa, "max_residual": resid}
    v1 = "PASS" if (resid <= 0.1 and abs(kappa - 1.0) <= 0.25) else "FAIL"
out["verdicts"]["P12-L1"] = v1
out["verdicts"]["P12-M2"] = "by derivation (coordinator report)"
print(json.dumps(out, indent=1))
