"""W51. Predict relative frequency gains with a separate utterance mean.

The directed terms switch sign under reversal of the acoustic trajectory.
The phonological clock is held fixed for the input control in that comparison.
"""

from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy.fft import dct, idct
from scipy.ndimage import gaussian_filter1d
from ..register_study import channels, pressure, pronunciation
from . import facets as fc, study as st, performance as pf, gesture as gs

WEIGHTS = st.DOCS / "flow.npz"
SCALE = np.sqrt(fc.COUNT)
RANK = 12
MODES = ("phone", "even", "linear", "oriented")
ARMS = (
    "plan",
    "average",
    "opposite",
    "phone",
    "even",
    "linear",
    "oriented",
    "mirror",
    "tilt",
    "core",
    "moving",
    "vivid",
)


def analysis(field):
    return dct(field, norm="ortho", axis=-1)[..., 1 : 1 + RANK] / SCALE


def spectrum(notes):
    if notes.ndim != 2 or notes.shape[1] != RANK or not np.isfinite(notes).all():
        raise ValueError("Invalid coordinates")
    spec = np.zeros((len(notes), fc.COUNT))
    spec[:, 1 : RANK + 1] = notes * SCALE
    return idct(spec, norm="ortho", axis=-1)


def average(x, w):
    if w.shape != (len(x),) or not np.isfinite(x).all() or w.min() < 0.0 or w.sum() < 1e-8:
        raise ValueError("Bad gesture statistic")
    return np.average(x, axis=0, weights=w)


def source_mask(a):
    db = pressure.db(a.want)
    weight = channels.fade((db - np.percentile(db, 90.0) + 34.0) / 18.0)
    v = a.plan.control.voiced
    return v * gaussian_filter1d(weight**2 * v, 1.15, mode="nearest")


def stage(a):
    p = a.plan
    c = p.control
    db = pressure.db(a.want)
    raw = analysis(fc.shape(p))
    pitch = 12.0 * np.log2(pf.interpolate_missing(c.f0_hz, c.voiced) / 105.0)
    z = np.c_[
        (db - np.percentile(db, 90.0) + 6.0).clip(-27.0, 13.0) / 10.0,
        (pitch / 4.0).clip(-2.5, 2.5),
        (gs.radius(p) - 0.46) * 1.4,
        c.voiced.astype(float) - 0.75,
        (raw / 3.8).clip(-3.0, 3.0),
    ]
    return gaussian_filter1d(z, 0.91, axis=0, mode="nearest")


def flow(x):
    if x.shape[1] != 16 or not np.isfinite(x).all():
        raise ValueError("Bad state")
    i = np.arange(len(x))
    env = []
    vel = []
    area = []
    # Lags are 10 ms and 35 ms. Use endpoint replication, symmetric for time reversal.
    for k in (2, 7):
        left = x[(i - k).clip(min=0)]
        right = x[(i + k).clip(max=len(x) - 1)]
        mid = (left + right) * 0.5
        v = (right - left) * 0.5
        env.append(0.54 * (mid - x))
        vel.append(0.72 * v)
        # A finite signed area, computed about the centre point, independent of translation.
        dl = left[:, :10] - x[:, :10]
        dr = right[:, :10] - x[:, :10]
        u, w = np.triu_indices(10, k=1)
        area.append(0.28 * (dl[:, u] * dr[:, w] - dr[:, u] * dl[:, w]))
    u, w = np.triu_indices(10)
    energy = 0.18 * x[:, u] * x[:, w]
    return np.column_stack((x * 0.67, *env, energy)), np.column_stack(vel), np.column_stack(area)


def design(a):
    phone = pronunciation.features(a.words, a.stage.t, a.plan.control.voiced)[:, 1:]
    energy, velocity, areas = flow(stage(a))
    parts = (phone, energy, velocity, areas)
    cuts = np.cumsum([z.shape[1] for z in parts])
    return np.column_stack(parts), cuts


@lru_cache(maxsize=1)
def load():
    with np.load(WEIGHTS, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def predict(a, which, model=None, features=None):
    if which not in ARMS:
        raise ValueError("Unknown variation")
    mask = source_mask(a)
    if which == "plan" or (mask**2).sum() < 1e-6:
        return np.zeros((len(a.want), fc.COUNT)), mask
    model = load() if model is None else model
    mean = np.broadcast_to(model["mean"], (len(a.want), fc.COUNT))
    if which in ("average", "opposite"):
        return (mean if which == "average" else -mean), mask
    mode = which if which in MODES else "oriented"
    x, cuts = design(a) if features is None else features
    if not np.array_equal(cuts, model["cuts"]):
        raise ValueError("Changed acoustic design")
    x = x[:, : cuts[MODES.index(mode)]]
    if which == "mirror":
        x = x.copy()
        x[:, cuts[1] :] *= -1.0
    delta = x @ model[mode]
    # The adjustable mean must never change when a local trend is added.
    delta = gaussian_filter1d(delta, 1.16, axis=0, mode="nearest")
    delta -= average(delta, mask**2)
    if which == "tilt":
        delta[:, 3:] = 0.0
    if which == "core":
        delta[:, :3] = 0.0
    field = spectrum(delta)
    if which == "moving":
        return field, mask
    if which == "vivid":
        field *= 1.55
    return mean + field, mask


def voice(a, which="oriented", source=None, features=None):
    field, mask = predict(a, which, features=features)
    return fc.apply(a.plan if source is None else source, field, mask)
