"""ctypes wrapper for libk12.so: energy and gradient of the Round 11 S6 energy (variants "0", "A")."""
import os, sys, ctypes, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lane_a_ref as R
_lib = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libk12.so"))
_P = ctypes.POINTER(ctypes.c_double)
_lib.k12_eg.restype = ctypes.c_double
_lib.k12_eg.argtypes = [_P, _P, ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int, _P]
_lib.k12_set_cross.argtypes = [_P]
_C = np.ascontiguousarray(R.CROSS.ravel()); _lib.k12_set_cross(_C.ctypes.data_as(_P))
_work = {}
def _w(N):
    if N not in _work: _work.clear(); _work[N] = np.empty(42 * N ** 3)
    return _work[N]
def eg(n, h, mu=1.0, gamma=4.0, variant="A", grad=True):
    n = np.ascontiguousarray(n, dtype=np.float64); N = n.shape[1]
    g = np.empty_like(n) if grad else None
    E = _lib.k12_eg(n.ctypes.data_as(_P), g.ctypes.data_as(_P) if grad else None, N, h, mu, gamma,
                    1 if variant == "A" else 0, _w(N).ctypes.data_as(_P))
    return (E, g) if grad else E
