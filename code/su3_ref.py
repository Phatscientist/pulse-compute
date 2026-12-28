"""Round 12 reference, Block G (Claude): g2, su(3) = stabiliser of e3, u(2), and the broken set b, in the Round 11
octonion convention (lane_a_ref.omul). Components 0..6 = e1..e7.
D_{a,b}(x) = [[a,b],x] - 3(a,b,x), (a,b,x) = (ab)x - a(bx). Trace form <A,B> = -tr(A B)/2 (normalisation irrelevant
for b; generators are returned orthonormal in this form)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lane_a_ref as R

def _im(v):
    o = np.zeros(8); o[1:] = v; return o

def _m(x, y):
    return R.omul(x, y)

def derivation(a, b):
    """7x7 matrix of D_{a,b} on Im O, a, b in 0..6."""
    E = np.eye(7); A, B = _im(E[a]), _im(E[b]); M = np.zeros((7, 7))
    ab = _m(A, B) - _m(B, A)
    for c in range(7):
        X = _im(E[c])
        comm = _m(ab, X) - _m(X, ab)
        assoc = _m(_m(A, B), X) - _m(A, _m(B, X))
        M[:, c] = (comm - 3 * assoc)[1:]
    return M

def _orth(mats, tol=1e-10):
    """orthonormal basis (in <A,B> = -tr(AB)/2 = sum A*B/2 for antisymmetric) of the span of mats."""
    V = np.array([m.ravel() for m in mats]); U, s, Wt = np.linalg.svd(V, full_matrices=False)
    k = int((s > tol * s[0]).sum()); B = Wt[:k] * np.sqrt(2.0)
    return [b.reshape(7, 7) for b in B]

def _sub(basis, constraint_rows):
    """subspace of span(basis) where the linear map coeff -> constraint vanishes; orthonormalised."""
    C = np.array([constraint_rows(M) for M in basis]).T          # (ncons, nbasis)
    U, s, Wt = np.linalg.svd(C); r = int((s > 1e-10 * max(s[0], 1)).sum()); null = Wt[r:]
    return _orth([sum(c * M for c, M in zip(row, basis)) for row in null])

def algebras():
    g2 = _orth([derivation(a, b) for a in range(7) for b in range(a + 1, 7)])
    su3 = _sub(g2, lambda M: M[:, 2])                                       # D e3 = 0
    out = [0, 1] ; meat = [3, 4, 5, 6]
    u2 = _sub(su3, lambda M: M[np.ix_(meat, [0, 1])].ravel())              # D e1, D e2 in span(e1,e2,e3)
    # broken set: complement of u2 in su3
    P = np.array([m.ravel() for m in u2]); bset = []
    for M in su3:
        v = M.ravel() - P.T @ (P @ M.ravel()) / 2.0
        bset.append(v.reshape(7, 7))
    b = _orth(bset)
    return g2, su3, u2, b

def checks():
    g2, su3, u2, b = algebras()
    # derivation property D(xy) = D(x)y + xD(y) on all unit pairs, worst over g2 basis
    E = np.eye(8); err = 0.0
    for M in g2:
        D8 = np.zeros((8, 8)); D8[1:, 1:] = M
        for i in range(8):
            for j in range(8):
                lhs = D8 @ _m(E[i], E[j]); rhs = _m(D8 @ E[i], E[j]) + _m(E[i], D8 @ E[j])
                err = max(err, np.abs(lhs - rhs).max())
    return {"dim_g2": len(g2), "dim_su3": len(su3), "dim_u2": len(u2), "dim_b": len(b), "derivation_err": float(err)}

if __name__ == "__main__":
    import json; print(json.dumps(checks(), indent=1))
