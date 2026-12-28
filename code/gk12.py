"""GK12 with S12's own code: rebuild the kit's deterministic test fields (same RNG draws, same order) and compute the
quantities listed in gk12_expected.json. Returns a dict of the same shape."""
import numpy as np
import s12


def fields():
    N, h = 24, 0.1
    c = s12.coords(N, h); X, Y, Z = np.meshgrid(c, c, c, indexing="ij"); env = np.exp(-(X ** 2 + Y ** 2 + Z ** 2) / 0.5)
    fx = s12.fixed_mask(N)
    rng = np.random.default_rng(2028)
    n7 = 0.6 * env * rng.normal(size=(7, N, N, N)); n7[2] += 1.0; n7 /= np.sqrt((n7 * n7).sum(0)); n7[:, fx] = s12.E3[:, None]
    v7 = env * rng.normal(size=(7, N, N, N)); v7[:, fx] = 0.0
    n3 = 0.8 * env * rng.normal(size=(3, N, N, N)); n3[2] += 1.0; n3 /= np.sqrt((n3 * n3).sum(0))
    n3[:, fx] = np.array([0.0, 0.0, 1.0])[:, None]
    return N, h, n7, v7, s12.embed7(n3)


def compute(X=None):
    N, h, n7, v7, n1 = fields()
    if X is None:
        X = s12.unit_rotation_generator(s12.algebras()["b"][0])
    out = {"X_eigs_abs": sorted(np.abs(np.linalg.eigvals(X).imag).round(12).tolist())}
    for var, gm in (("0", 0.0), ("A", 4.0)):
        K = s12.Kernel(N, h, 1.0, gm, var)
        E, g = K.eg(n7)
        out[f"S6-{var}_g{gm:g}"] = {"energy7(n7)": E, "grad7(n7).v7": float((g * v7).sum())}
    K = s12.Kernel(N, h, 1.0, 4.0, "A")
    for th in (0.0, np.pi / 4, np.pi / 2):
        out[f"ansatz_d0.6_theta{th:.6f}_E"] = K.eg(s12.product_ansatz(n1, h, 0.6, s12.rotation(X, th)), grad=False)
    return out


def compare(exp, got):
    """max relative difference over all numbers (lists: absolute)."""
    if isinstance(exp, dict):
        return max(compare(exp[k], got[k]) for k in exp)
    if isinstance(exp, list):
        return max([abs(a - b) for a, b in zip(exp, got)] + [0.0])
    return abs(exp - got) / max(abs(exp), 1e-300)
