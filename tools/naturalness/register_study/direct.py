"""W5. A single map from the non-target reader to the enrolled voice."""

from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import DB, split, compose, validate, level
from ..c0_dynamics.excitation import HZ
from . import allocation, body, cadence, channels, register, source, mass

MODES = ("level", "axis", "global", "moving", "reverse")
FIELDS = ("mu", "sd", "mean", "m")


def baseline(c):
    return allocation.warp(c, cadence.load("welt"), body.load("welt").bonus)


def pitch_stats(c):
    db = level(c.log_env) / DB
    keep = c.voiced & (db > np.percentile(db, 92.0) - 20.0)
    if not keep.any():
        raise ValueError("No usable pitch")
    f = c.f0_hz[keep]
    lo, center, hi = np.percentile(f, [10.0, 50.0, 90.0])
    return np.array([center, 12 * np.log2(hi / lo)])


def start(c, model):
    # Preserve intonation from native reading. Calibrate its center and dynamic range.
    z = c.copy()
    v = z.voiced
    a = pitch_stats(c)[0]
    st = 12.0 * np.log2(np.maximum(c.f0_hz, 60.0) / a)
    f = channels.within(st, v, 1.1)
    z.f0_hz[v] = np.clip(
        float(model["hz"]) * np.exp2(f[v] * float(model["scale"]) / 12.0), 62.0, 190.0
    )
    z.rd[:] = 1.0
    z.jitter_frac[:] = 0.0055
    z.shimmer_frac[:] = 0.025
    z.glottal_tilt_db_per_oct[:] = 0.0
    z.bap[v] = np.clip(c.bap[v] + model["noise"], 0.005, 0.76)
    return validate(z)


def field(c, model, mode):
    if mode not in MODES:
        raise ValueError("Invalid model variant")
    n = len(c.voiced)
    if mode == "level":
        return np.broadcast_to(HZ, (n, len(HZ)))
    if mode == "axis":
        from pybot_cyber_larynx._alignment import _axis

        v = gaussian_filter1d(c.voiced.astype(float), 1.1, mode="nearest")[:, None]
        return HZ + (0.52 + 0.48 * v) * (_axis(float(model["hz"])) - HZ)
    f = mass.predictors(c)
    z = np.empty((n, mass.N))
    for flag in (True, False):
        m = {k: model[f"{k}{int(flag)}"] for k in FIELDS}
        use = c.voiced == flag
        z[use] = m["mean"]
        if mode != "global":
            z[use] += mass.predict(m, f[use])
        z = channels.within(z, use, 2.0)
        if mode == "reverse":
            for a, b in np.flatnonzero(np.diff(np.r_[False, use, False])).reshape(-1, 2):
                z[a:b] = z[a:b][::-1].copy()
    return mass.velocity_map(z)


def transform(c, model, mode="moving", *, color=True):
    z = start(c, model)
    mapping = field(c, model, mode)
    lv, src = split(c.log_env)
    shifted = mass.sample(src, mapping)
    a = shifted.copy()
    if color:
        key = "moving" if mode == "reverse" else mode
        for flag in (True, False):
            use = c.voiced == flag
            center = model[f"{key}_center{int(flag)}"]
            bias = model[f"{key}_bias{int(flag)}"]
            ratio = model[f"{key}_ratio{int(flag)}"]
            a[use] = shifted[use] + bias + (ratio - 1.0) * (shifted[use] - center)
    db = lv / DB
    db = db - np.percentile(db, 90.0)
    active = channels.fade((db + 47.0) / 16.0)
    shape = src + active[:, None] * (a - src)
    # Only a small change of voiceless level. Inactive intervals pass through.
    u = gaussian_filter1d((~c.voiced).astype(float), 1.5, mode="nearest")
    z.log_env = compose(lv + DB * model["air_gain"] * active * u, shape)
    return validate(z)


def sound(z, seed, profile, mode="register"):
    if mode not in ("register", "neutral", "guard"):
        raise ValueError("Bad source setting")
    s = source.prepare(z, seed)
    if mode == "register":
        s = register.apply(s, profile)
    elif mode == "guard":
        s = channels.compensate(s)
    return source.render(s).normalized
