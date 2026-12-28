"""Standalone NumPy/ctypes wrappers for the three CPU power and timing kernels."""
import ctypes as _c
import os as _os
from pathlib import Path as _Path
import numpy as _np

__all__ = ("optimize", "pitched", "reconstruct")
_dll = _c.CDLL(str(_Path(__file__).resolve().with_suffix(".dll" if _os.name == "nt" else ".so")))
_i = _c.c_int
_f = _c.c_double
def _ptr(dtype, ndim):
    return _np.ctypeslib.ndpointer(dtype=dtype, ndim=ndim, flags=("ALIGNED", "C_CONTIGUOUS"))
_t = _ptr(_np.int64, 1)
_b = _ptr(_np.bool_, 1)
_bm = _ptr(_np.bool_, 2)
_u = _ptr(_np.uint8, 2)
_v = _ptr(_np.float64, 1)
_m = _ptr(_np.float64, 2)
_opt = _dll.pulse_optimize
_opt.argtypes, _opt.restype = [_t, _b, _bm, _i, _i, _u, _t], None
_pit = _dll.pulse_pitched
_pit.argtypes, _pit.restype = [_m, _m, _v, _m, _f, _f, _i, _i, _i, _i, _m], _i
_rec = _dll.pulse_reconstruct
_rec.argtypes, _rec.restype = [_m, _m, _i, _i, _v, _m], _i

def _dims(*sizes):
    size = 1
    for dim in sizes:
        if dim < 0 or dim >= 2**31:
            raise ValueError("bad array dimension")
        size *= int(dim)
    if size >= 2**31:
        raise ValueError("control array too large")

def _input(x, ndim, dtype, kinds):
    a = _np.asarray(x)
    if a.ndim != ndim:
        raise ValueError("wrong array rank")
    _dims(*a.shape)
    if a.dtype.kind not in kinds:
        raise TypeError("invalid array dtype")
    if dtype is _np.bool_ and a.dtype.kind != "b" and a.size:
        if a.min() < 0 or a.max() > 1:
            raise ValueError("invalid binary control")
    if dtype is _np.int64 and a.size:
        bound = 2**62 - 4
        if int(a.min()) < -bound or int(a.max()) > bound:
            raise ValueError("clock offset outside safe range")
    a = _np.require(a, dtype=dtype, requirements=("C", "A"))
    if dtype is _np.float64 and not _np.isfinite(a).all():
        raise ValueError("non-finite control")
    return a

def _real(x):
    a = _np.asarray(x)
    if a.ndim != 0 or a.dtype.kind not in "iuf":
        raise TypeError("real scalar required")
    return float(a)

def optimize(t, cut, allowed, continuous):
    """Return int64 sample positions with the same first-minimum rule as halfclock."""
    t = _input(t, 1, _np.int64, "iu")
    cut = _input(cut, 1, _np.bool_, "biu")
    allowed = _input(allowed, 2, _np.bool_, "biu")
    flag = _input(continuous, 0, _np.bool_, "biu")
    n = len(t)
    if cut.shape != (n,) or allowed.shape != (n, 5):
        raise ValueError("incompatible clock shapes")
    _dims(n, 6)
    back = _np.empty((n, 6), _np.uint8)
    out = _np.empty(n, _np.int64)
    _opt(t, cut, allowed, int(flag.item()), n, back, out)
    return out

def pitched(src, firm, hz, resp, step, limit):
    """Harmonic quadrature using 60 Hz input spacing and interpolated line responses."""
    src = _input(src, 2, _np.float64, "iuf")
    firm = _input(firm, 2, _np.float64, "iuf")
    hz = _input(hz, 1, _np.float64, "iuf")
    resp = _input(resp, 2, _np.float64, "iuf")
    step, limit = _real(step), _real(limit)
    n, m = src.shape
    rows, bands = resp.shape
    _dims(n, bands)
    if m < 2 or rows < 2 or firm.shape != src.shape or hz.shape != (n,):
        raise ValueError("incompatible harmonic grid")
    if not (0. < step < _np.inf and 0. <= limit < 40.*(2**31-1)):
        raise ValueError("invalid harmonic spacing or bound")
    active = hz[(hz >= 40.) & (hz <= 756.)]
    if active.size:
        far = float((_np.floor(limit/active)*active).max())
        if far/60. >= m-1 or far/step >= rows-1:
            raise ValueError("harmonic extends beyond interpolation support")
    out = _np.zeros((n, bands), _np.float64)
    if _pit(src, firm, hz, resp, step, limit, n, m, rows, bands, out):
        raise ValueError("harmonic extends beyond interpolation support")
    if not _np.isfinite(out).all():
        raise FloatingPointError("harmonic power out of range")
    return out

def reconstruct(log_c, d):
    """Return natural-log narrow powers and the greatest zero-based Newton iteration."""
    log_c = _input(log_c, 2, _np.float64, "iuf")
    d = _input(d, 2, _np.float64, "iuf")
    n, m = log_c.shape
    if m < 1 or d.shape != (n, m-1):
        raise ValueError("incompatible nested powers")
    _dims(n, 2*m-1)
    _dims(4*m)
    work = _np.empty(4*m, _np.float64)
    out = _np.empty((n, 2*m-1), _np.float64)
    it = _rec(log_c, d, n, m, work, out)
    if it < 0:
        raise RuntimeError("Power constraints failed to converge")
    return out, it
