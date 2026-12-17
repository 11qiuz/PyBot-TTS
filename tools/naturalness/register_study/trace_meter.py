"""W16. Relate timing discontinuities of both retrieval paths to local acoustic motion."""

from __future__ import annotations
import numpy as np
from scipy.spatial.distance import cdist
from ..c0_dynamics.control import split, level, DB
from . import together, tracer, interruption, readout, cadence, lingual, body


def groups(t):
    idx, base, a, b = together.boundaries(t)
    src = t.aligned.control
    db = level(src.log_env) / DB
    e = db - np.percentile(db, 90.0)
    f = 12 * np.log2(np.maximum(src.f0_hz, 55.0) / 103.0)
    x = src.log_env[:, 6:135] / DB
    shift = np.diff(x, axis=0)
    covar = np.column_stack(
        [
            np.diff(e)[idx] / 1.4,
            e[idx] / 6.0,
            np.std(shift[idx], 1) / 1.55,
            np.diff(f)[idx] / 0.48,
            f[idx] / 3.0,
            np.minimum(1.0, idx / len(e)),
        ]
    )
    near = np.flatnonzero((a | b))
    away = np.flatnonzero(base & ~(a | b))
    if not len(near) or len(away) < 5 or min(a.sum(), b.sum()) == 0:
        raise ValueError("Not enough path changes")
    d = cdist(covar[near], covar[away])
    best = np.argmin(d, axis=1)
    stats = tracer.events(t)
    stats.update(
        n_switch=int(len(near)),
        n_full=int(a.sum()),
        n_vowel=int(b.sum()),
        eligible=int(base.sum()),
        matched=len(np.unique(best)),
        dist=float(np.mean(d.min(1))),
    )
    return dict(switch=idx[near], control=idx[away[best]], vowel=idx[b], full=idx[a]), stats


def signals(level_db, h, ap=None, f=None):
    out = dict(shape=np.std(np.diff(h, axis=0), axis=1), level=abs(np.diff(level_db)))
    if ap is not None:
        out.update(
            ap=np.linalg.norm(np.diff(ap, axis=0), axis=1),
            pitch=12.0 * abs(np.diff(np.log2(np.maximum(55, f)))),
        )
    return out


def control(c):
    lv, h = split(c.log_env)
    return signals(lv / DB, h[:, 3:165] / DB, c.bap, c.f0_hz)


def motion(x, index):
    out = {}
    for k, u in x.items():
        for name, i in index.items():
            a = u[i]
            out[k + "_" + name] = float(np.mean(a))
        out[k + "_diff"] = out[k + "_switch"] - out[k + "_control"]
    return out


def warp(t, c):
    from pybot_cyber_larynx._release import _phrasing
    from pybot_cyber_larynx._contour import suffix_timing

    n = len(t.full)
    flow = _phrasing(t.reading, n, t.rate, t.ref.breath)[3]
    d = (1.0 + 0.78 * (t.aligned.duration - 1.0)) * (1.0 + 0.27 * (t.steps - 1.0))
    dt = suffix_timing(t.reading, d * flow)
    ends = np.cumsum(dt)
    if max(1, round(ends[-1])) != len(c.voiced):
        raise ValueError("New release clock")
    centers = ends - 0.5 * dt
    x = cadence.grid(lingual.base_clock(c), c.voiced)
    return np.interp(x + 0.5, centers, np.arange(n))


def pre_post(t, c, pre, y, groups):
    p = motion(control(pre), groups)
    u = body.control(c, "welt")
    pos = warp(t, c)
    if len(pos) != len(u.voiced):
        raise ValueError("Different cadence")
    mid = 0.5 * (pos[1:] + pos[:-1])
    out = {}
    for k, i in groups.items():
        # Mean step within +-5ms of nearest output boundary. Keep all branches.
        ptr = np.rint(np.interp(i + 0.5, mid, np.arange(len(mid)))).astype(int)
        out[k] = (ptr[:, None] + np.arange(-1, 2)).clip(0, len(mid) - 1)
    lv, h = interruption.profile(y, len(u.voiced))
    q = motion(signals(lv, h[:, readout.MIDS < 4100]), out)
    return {**{"pre_" + k: v for k, v in p.items()}, **{"wav_" + k: v for k, v in q.items()}}


def dynamics(y):
    # Independent of commanded pitch, alignment, and reference phone positions.
    n = len(y) // 120
    lv, h = interruption.profile(y, n)
    h = h[:, (readout.MIDS > 130.0) & (readout.MIDS < 4110.0)]
    h = h - h.mean(1, keepdims=True)
    active = lv > -20.0
    out = {}
    for step in (1, 3, 6, 12):
        valid = active[step:] & active[:-step]
        energy = abs(lv[step:] - lv[:-step])
        tone = readout_shape(h[step:] - h[:-step])
        for key, d in (("shape", tone), ("level", energy)):
            out[key + "_" + str(step)] = np.quantile(d[valid], [0.20, 0.50, 0.80, 0.95])
    return out


def readout_shape(d):
    return np.sqrt(np.mean(d * d, axis=1))


def compare(a, b):
    out = {}
    for k in a:
        out["err_" + k] = readout.rms(a[k] - b[k])
        out["p95_" + k] = float(b[k][-1])
    for m in ("shape", "level"):
        out["err_" + m] = readout.rms([a[k] - b[k] for k in a if k.startswith(m)])
    return out
