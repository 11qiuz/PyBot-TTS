"""A pitch-dependent spectral code with explicit scalar count.

For a voiced frame the original peak analyzer interpolates between integer
harmonics in log magnitude. Use this family as a linear spline space.
The grid is derived only from pitch and budget, never from a stored list
of peak locations. The unvoiced path uses real cosine coefficients.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import dct, idct
from scipy.linalg import solve_banded

from .control import SR, level, compose
from .excitation import HZ


def knots(f0, width):
    if not (55.0 <= f0 <= 900.0 and 4 <= width <= 256):
        raise ValueError("Unsupported pitch or dimension")
    n = int((0.49 * SR) // f0)
    m = min(n, width)
    orders = np.arange(1, m + 1)
    if m < n:
        # Preserve early partials individually. Use fewer knots per kHz above them.
        shoulder = min(int(width * 0.65), max(2, int(3350.0 / f0)))
        u = np.maximum(0.0, (orders - shoulder) / (m - shoulder))
        orders = orders + np.rint((n - m) * u**1.55).astype(int)
    return f0 * orders


def design(f0, width):
    """Two adjacent cardinal weights and the fixed DC boundary term."""
    freq = knots(f0, width)
    u = np.interp(HZ, freq, np.arange(len(freq)))
    left = np.minimum(u.astype(int), len(freq) - 2)
    w = u - left
    bias = np.log(0.15) * np.maximum(0.0, 1.0 - HZ / f0)
    return left, w, bias, len(freq)


def project(x, f0, width):
    """Tridiagonal log-domain least squares. Discard the common offset."""
    j, b, bias, n = design(f0, width)
    a = 1.0 - b
    wt = 1.0 / (1.0 + HZ / 1100.0)
    y = x - bias

    def scatter(u, v):
        return np.bincount(j, weights=wt * u, minlength=n) + np.bincount(
            j + 1, weights=wt * v, minlength=n
        )

    mat = np.zeros((3, n))
    mat[1] = scatter(a * a, b * b)
    mat[0, 1:] = mat[2, :-1] = np.bincount(j, weights=wt * a * b, minlength=n - 1)
    rhs = scatter(y * a, y * b)
    fitted = solve_banded((1, 1), mat, rhs, check_finite=False)
    return fitted[1:] - fitted[0]


def encode(c, width):
    if not isinstance(width, int) or not 4 <= width <= 256:
        raise ValueError("Bad budget")
    code = np.zeros((len(c.voiced), width))
    code[:, 0] = level(c.log_env)
    if np.any(~c.voiced):
        spec = c.log_env[~c.voiced]
        code[~c.voiced, 1:] = dct(spec, type=2, norm="ortho", axis=1)[:, 1:width]
    for i in np.flatnonzero(c.voiced):
        y = project(c.log_env[i], c.f0_hz[i], width)
        code[i, 1 : 1 + len(y)] = y
    return code


def decode(code, voiced, f0):
    """Rebuild from only the scalar code, voicing flag and F0."""
    if (
        code.ndim != 2
        or code.shape[0] != len(voiced)
        or not 4 <= code.shape[1] <= 256
        or not np.isfinite(code).all()
        or voiced.shape != f0.shape
    ):
        raise ValueError("Invalid control dimensions")
    z = np.zeros((len(voiced), len(HZ)))
    if np.any(~voiced):
        z[~voiced, 1 : code.shape[1]] = code[~voiced, 1:]
        z[~voiced] = idct(z[~voiced], type=2, norm="ortho", axis=1)
    for i in np.flatnonzero(voiced):
        j, b, bias, n = design(f0[i], code.shape[1])
        coeff = np.r_[0.0, code[i, 1:n]]
        z[i] = bias + (1.0 - b) * coeff[j] + b * coeff[j + 1]
    return compose(code[:, 0], z)


def approximate(c, width):
    ctrl = c.copy()
    ctrl.log_env = decode(encode(c, width), ctrl.voiced, ctrl.f0_hz)
    return ctrl
