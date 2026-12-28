#!/usr/bin/env python3
"""Round 12 S-V comparison. usage: python3 -I gx12_compare.py results_12.json results_V12.json
AGREE / CONTRADICTION on every shared number: Block L pair energies and E1 (1e-8 relative; GL2 is the d = 8, theta = 0
pair), and gate pass flags."""
import sys, json
S, V = (json.load(open(p)) for p in sys.argv[1:3]); rows = []
for k in sorted(set(S.get("gates", {})) & set(V.get("gates", {}))):
    a, b = S["gates"][k].get("pass"), V["gates"][k].get("pass"); rows.append((f"gate {k}", a, b, "AGREE" if a == b else "CONTRADICTION"))
rel = lambda a, b: abs(a - b) / max(abs(a), abs(b), 1e-300)
for k in ("E1_N200", "E1_N220"):
    a, b = S["blockL"].get(k), V["blockL"].get(k)
    if a is not None and b is not None: rows.append((k, a, b, "AGREE" if rel(a, b) <= 1e-8 else "CONTRADICTION"))
key = lambda p: (round(p["d"], 6), round(p["theta"], 6))
sp = {key(p): p["E"] for p in S["blockL"]["pairs"]}; vp = {key(p): p["E"] for p in V["blockL"]["pairs"]}
for k in sorted(set(sp) & set(vp)):
    tag = " (GL2)" if k == (8.0, 0.0) else ""
    rows.append((f"E(d={k[0]}, theta={k[1]}){tag}", sp[k], vp[k], "AGREE" if rel(sp[k], vp[k]) <= 1e-8 else "CONTRADICTION"))
for r in rows: print(f"{r[0]:40s} {r[1]!s:>24s} {r[2]!s:>24s}  {r[3]}")
print(f"\n{sum(r[3] == 'AGREE' for r in rows)} AGREE, {sum(r[3] == 'CONTRADICTION' for r in rows)} CONTRADICTION")
