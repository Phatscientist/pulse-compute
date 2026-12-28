"""V12 (Round 12): octonion algebra, g2 / su(3) / u(2) / broken set, written independently of the kit.

Octonions by Cayley-Dickson doubling from the reals with (a, b)(c, d) = (ac - conj(d) b, da + b conj(c)).
Imaginary units e1..e7 are octonion components 1..7; for 7-vectors we use indices 0..6 = e1..e7.
e1, e2, e3 = core; e4..e7 = meat. Trace form <A, B> = -tr(A B)/2."""
import numpy as np


def _conj(x):
    y = -np.asarray(x, dtype=float).copy()
    y[0] = -y[0]
    return y


def cd_mul(x, y):
    """Cayley-Dickson product of two arrays of length 2^k (k = 0..3)."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    n = x.shape[0]
    if n == 1:
        return x * y
    m = n // 2
    a, b, c, d = x[:m], x[m:], y[:m], y[m:]
    return np.concatenate([cd_mul(a, c) - cd_mul(_conj(d), b), cd_mul(d, a) + cd_mul(b, _conj(c))])


def unit(i, n=8):
    e = np.zeros(n); e[i] = 1.0; return e


def mul_table():
    """T[a, b] = 8-vector of e_{a+1} e_{b+1} (a, b in 0..6)."""
    T = np.zeros((7, 7, 8))
    for a in range(7):
        for b in range(7):
            T[a, b] = cd_mul(unit(a + 1), unit(b + 1))
    return T


def cross_index():
    """For a != b: e_a x e_b = sgn[a, b] * e_{idx[a, b]} (7-vector indices). Diagonal: idx = -1."""
    T = mul_table(); idx = -np.ones((7, 7), dtype=np.int32); sgn = np.zeros((7, 7))
    for a in range(7):
        for b in range(7):
            if a == b:
                continue
            im = T[a, b][1:]; k = int(np.argmax(np.abs(im)))
            assert abs(abs(im[k]) - 1) < 1e-15 and abs(T[a, b][0]) < 1e-15 and np.abs(im).sum() == 1.0
            idx[a, b] = k; sgn[a, b] = im[k]
    return idx, sgn


def cross(u, v):
    """7D cross product u x v = Im(u v) for 7-vectors (no field axes)."""
    return cd_mul(np.concatenate([[0.0], u]), np.concatenate([[0.0], v]))[1:]


def derivation_matrix(a, b):
    """7x7 matrix of D_{a,b}(x) = [[e_a, e_b], x] - 3 (e_a, e_b, x), (x, y, z) = (xy)z - x(yz)."""
    A, B = unit(a + 1), unit(b + 1)
    comm_ab = cd_mul(A, B) - cd_mul(B, A)
    M = np.zeros((7, 7))
    for k in range(7):
        x = unit(k + 1)
        t = cd_mul(comm_ab, x) - cd_mul(x, comm_ab) - 3.0 * (cd_mul(cd_mul(A, B), x) - cd_mul(A, cd_mul(B, x)))
        assert abs(t[0]) < 1e-14
        M[:, k] = t[1:]
    return M


def tform(A, B):
    return -np.trace(A @ B) / 2.0


def orthonormal_span(mats, rtol=1e-9):
    """Orthonormal basis (trace form) of span(mats), by Gram matrix eigendecomposition."""
    G = np.array([[tform(A, B) for B in mats] for A in mats])
    w, U = np.linalg.eigh(G)
    keep = w > rtol * w.max()
    out = []
    for k in np.where(keep)[0]:
        M = sum(U[i, k] * mats[i] for i in range(len(mats))) / np.sqrt(w[k])
        out.append(M)
    return out


def null_combinations(basis, linmap, rtol=1e-9):
    """Orthonormal basis of {sum c_i B_i : linmap(sum c_i B_i) = 0}."""
    Cm = np.column_stack([np.ravel(linmap(B)) for B in basis])
    U, s, Vt = np.linalg.svd(Cm)
    tol = rtol * max(s.max() if s.size else 0.0, 1.0)
    r = int((s > tol).sum())
    combos = [sum(c * B for c, B in zip(row, basis)) for row in Vt[r:]]
    return orthonormal_span(combos) if combos else []


def algebras():
    """returns dict with g2, su3, u2, u1 (centre, list of 1), su2, b (each a list of orthonormal 7x7 matrices)."""
    ders = [derivation_matrix(a, b) for a in range(7) for b in range(a + 1, 7)]
    g2 = orthonormal_span(ders)
    su3 = null_combinations(g2, lambda D: D[:, 2])                         # D e3 = 0
    u2 = null_combinations(su3, lambda D: D[3:, 0:2])                      # D e1, D e2 in span(e1, e2, e3)
    # broken set: complement of u2 in su3 (trace form)
    proj = lambda M: M - sum(tform(M, U) * U for U in u2)
    b = orthonormal_span([proj(M) for M in su3])
    # centre of u2: coefficient vectors c with [sum c_i U_i, U_j] = 0 for all j
    u1 = null_combinations(u2, lambda D: np.concatenate([(D @ U - U @ D).ravel() for U in u2]))
    projc = lambda M: M - sum(tform(M, U) * U for U in u1)
    su2 = orthonormal_span([projc(M) for M in u2])
    return {"g2": g2, "su3": su3, "u2": u2, "u1": u1, "su2": su2, "b": b}


def derivation_error(mats):
    """max |D(xy) - D(x) y - x D(y)| over all octonion basis pairs (D acts as 0 on the real unit)."""
    err = 0.0
    for M in mats:
        D8 = np.zeros((8, 8)); D8[1:, 1:] = M
        for i in range(8):
            for j in range(8):
                x, y = unit(i), unit(j)
                lhs = D8 @ cd_mul(x, y); rhs = cd_mul(D8 @ x, y) + cd_mul(x, D8 @ y)
                err = max(err, float(np.abs(lhs - rhs).max()))
    return err


def antisym_err(mats):
    return max(float(np.abs(M + M.T).max()) for M in mats)


def unit_broken_X(alg=None):
    """V12's rotation generator: the broken basis element with the largest e1 -> meat component, scaled so that its
    nonzero eigenvalues are +-i. Returns (X, info)."""
    alg = alg or algebras()
    b = alg["b"]
    k = int(np.argmax([np.linalg.norm(M[3:, 0]) for M in b]))
    X = b[k] / np.abs(np.linalg.eigvals(b[k]).imag).max()
    X3 = X @ X @ X
    return X, {"index": k, "X3_plus_X": float(np.abs(X3 + X).max()), "eig_abs": sorted(np.abs(np.linalg.eigvals(X).imag).round(12).tolist())}


def rotation(X, theta):
    """exp(theta X) for X^3 = -X."""
    return np.eye(7) + np.sin(theta) * X + (1.0 - np.cos(theta)) * (X @ X)


if __name__ == "__main__":
    import json
    al = algebras()
    X, info = unit_broken_X(al)
    from scipy.linalg import expm
    out = {k: len(v) for k, v in al.items()}
    out["derivation_err"] = derivation_error(al["g2"]); out["antisym"] = antisym_err(al["g2"])
    out["X"] = info; out["rot_vs_expm"] = max(float(np.abs(rotation(X, t) - expm(t * X)).max()) for t in (0.3, np.pi / 4, np.pi / 2))
    R = rotation(X, np.pi / 2)
    out["core_plane_to_meat"] = float(np.abs(R[:3, :2]).max()); out["e3_fixed"] = float(np.abs(R[:, 2] - unit(2, 7)).max())
    print(json.dumps(out, indent=1))
