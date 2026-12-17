"""W41d. Pressure and adjacent increments from relative band levels alone.

At inference take only relative levels and voicing. No corpus lookup,
gain observation, text, alignment, f0 estimate, residual, phase or AP.
"""

from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d, maximum_filter1d
from . import workform as wf

SPECTRAL = ("static", "context", "central", "states", "floor")
METHODS = (*SPECTRAL, *["edge" + str(k) for k in wf.STEPS])


def bands(x, key):
    z = 13 * x[:, :-1] - 25.0
    if key == "central":
        # 180 to 4070 Hz. Renormalize after excluding the outer bands.
        z = z[:, 1:14]
        z = z - 10 * np.log10(np.sum(10 ** (0.1 * z), axis=1, keepdims=True))
    if key == "floor":
        z = z.clip(-30.0, 0.0)
    return np.column_stack((z / 10.0, x[:, -1]))


def context(x, key):
    if key == "states":
        u = x[:, -1:]
    else:
        z = bands(x, key)
        a = z[:, :-1]
        u = np.column_stack(
            (
                z,
                np.std(a, axis=1),
                np.max(a, axis=1),
                np.median(a, axis=1),
                np.min(a, axis=1),
                np.mean(abs(np.diff(a, axis=1)), axis=1),
            )
        )
    if key == "static":
        return u
    out = [u]
    for k in (2.0, 7.0, 18.0):
        g = gaussian_filter1d(u, k, axis=0, mode="nearest")
        r = u - g
        # Compact temporal distribution of pressure-free shape and voicing.
        out.extend((g, r, np.linalg.norm(r, axis=1)))
        if k in (2.0, 7.0):
            out.append(gaussian_filter1d(u, k, axis=0, order=1, mode="nearest"))
        if key == "states":
            out.extend(
                (
                    minimum_filter1d(u[:, 0], int(k * 3 + 1)),
                    maximum_filter1d(u[:, 0], int(k * 3 + 1)),
                )
            )
    return np.column_stack(out)


def chord(p, q):
    d = q - p
    a = np.column_stack(
        (
            p,
            q,
            d,
            np.mean(abs(d), axis=1),
            np.min(d, axis=1),
            np.max(d, axis=1),
            np.std(d, axis=1),
            np.quantile(d, [0.1, 0.5, 0.9], axis=1).T,
        )
    )
    return a


def frames(x, y, key):
    if key in SPECTRAL:
        return context(x, key), y
    k = int(key[4:])
    u = context(x, "static")
    x1 = chord(u[:-k], u[k:])
    x2 = chord(u[k:], u[:-k])
    d = y[k:] - y[:-k]
    return np.vstack((x1, x2)), np.r_[d, -d]


def changes(x, model):
    u = context(x, "static")
    out = []
    for k in wf.STEPS:
        predict = model["edge" + str(k)]
        a, b = u[:-k], u[k:]
        out.append(0.5 * (predict(chord(a, b)) - predict(chord(b, a))))
    return out


def respect(x, model):
    h = model["context"](context(x, "context"))
    a = changes(x, model)
    return h, a, wf.integrate(h, a, 0.13)


def readings(x, model):
    h, a, y = respect(x, model)
    g = gaussian_filter1d(h, 1.0, mode="nearest")
    out = {key: model[key](context(x, key)) for key in SPECTRAL if key != "context"}
    out.update(context=h, integral=y, smooth=g, opposite=wf.integrate(h, [-d for d in a], 0.13))
    # Constant filter over the entire line, and a fixed per-frame relative floor.
    f = x.copy()
    f[:, :-1] = np.maximum(f[:, :-1], (-30 + 25) / 13.0)
    out["clipped"] = respect(f, model)[2]
    f = x.copy()
    z = 13 * x[:, :-1] - 25.0 + np.linspace(-3.0, 3.0, wf.BANDS)
    z -= 10 * np.log10(np.sum(10 ** (0.1 * z), axis=1, keepdims=True))
    f[:, :-1] = (z.clip(-48.0, 0.0) + 25.0) / 13.0
    out["colored"] = respect(f, model)[2]
    out["shifted"] = np.roll(y, 13)
    return out
