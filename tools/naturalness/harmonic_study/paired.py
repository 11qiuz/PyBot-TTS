"""Open material only. Correspondence for W44 diagnostics and training labels.

No reference waveform is used by a renderer. These routines are prohibited at
plain-text inference. For the second measurement use a different DTW criterion.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.excitation import prepare
from ..register_study import (
    corpus,
    extended,
    open_controls,
    cadence,
    body,
    lingual,
    shadows,
    path_fit,
    oracle,
    channels,
)
from . import study as st, landmarks as lm, checks


@dataclass(frozen=True)
class Pair:
    primary: np.ndarray
    alt: np.ndarray
    delta: np.ndarray
    weight: np.ndarray
    count: int
    method: str


def project(c, scale, where):
    base = cadence.grid(lingual.base_clock(c), c.voiced)
    p = cadence.grid(scale, c.voiced)
    if len(base) != len(where) or np.min(np.diff(where)) < 0 or np.min(np.diff(base)) < 0:
        raise ValueError("Incompatible alignment")
    return np.interp(p, base, where)


def align(ref, text, key):
    i, j = shadows.path(shadows.costs(ref, text, key))
    return np.bincount(j, weights=i) / np.bincount(j)


def sample(x, p):
    pos = p.clip(0.0, len(x) - 1)
    i = pos.astype(int)
    j = np.minimum(i + 1, len(x) - 1)
    a = pos - i
    if x.ndim == 2:
        a = a[:, None]
    return x[i] + a * (x[j] - x[i])


def pair(r, a, c, *, secondary=True):
    if r not in st.panel():
        raise ValueError("Closed utterance")
    probe = r["part"] == "probe"
    ref = open_controls.load(r) if probe else extended.labels(r)
    u = body.control(c, "welt")
    main = align(ref, u, "bands") if probe else path_fit.load(r).ref_at
    primary = project(c, a.stage.scale, main)
    alt = project(c, a.stage.scale, align(ref, u, "events")) if secondary else primary
    x = lm.representation(a.plan)
    y = lm.representation(prepare(ref, r["seed"]))
    target = sample(y, primary)
    delta = target - x
    weight = 0.3 + 0.7 * channels.fade((np.maximum(x[:, 0], target[:, 0]) + 36.0) / 19.0)
    weight *= np.where(
        ref.voiced[np.rint(primary).astype(int).clip(0, len(y) - 1)] == a.plan.control.voiced,
        1.0,
        0.65,
    )
    if not np.isfinite(delta).all() or len(delta) != len(a.want):
        raise ValueError("Invalid alignment")
    return Pair(primary, alt, delta, weight, len(ref.voiced), "bands" if probe else "soft")


def dense(z):
    return gaussian_filter1d(z.delta, 0.9, axis=0, mode="nearest")


@dataclass(frozen=True)
class Readout:
    primary: np.ndarray
    alt: np.ndarray
    windows: checks.Windows


def observed(r, info, a, z):
    """Read only for comparing emitted speech. The target is never passed to synthesis."""
    if r not in st.panel():
        raise ValueError("Closed utterance")
    y = corpus.reference(r)
    levels, shape = oracle.analysis(y, z.count, True)
    values = np.c_[levels, shape]
    idx = np.arange(len(z.primary))
    u = np.rint(np.interp(a.stage.t - 0.5, idx, z.primary) + 0.5).astype(int).clip(0, z.count)
    windows = checks.parts(checks.power(y, z.count, True), info[2], u)
    return Readout(
        sample(values, z.primary[::2] * 0.5), sample(values, z.alt[::2] * 0.5), windows
    )


def spectrum(ref, obs):
    active = ref[:, 0] > -32.0
    delta = obs - ref
    db = delta[:, 0]
    joint = delta[:, 1:] + db[:, None]
    valid = active[2:] & active[:-2]
    change = joint[2:] - joint[:-2]
    return dict(
        joint=checks.rmse(joint[active]),
        color=checks.rmse(delta[active, 1:]),
        level=checks.rmse(db[active]),
        speed=checks.rmse(change[valid]),
        low_color=checks.rmse(delta[active, 1:8]),
        low=checks.rmse(joint[active, :7]),
        high=checks.rmse(joint[active, 7:]),
        notch=float(np.quantile(abs(np.diff(db))[active[1:] & active[:-1]], 0.95)),
    )


def evaluate(y, a, ref):
    c = a.plan.control
    actual = np.column_stack(oracle.analysis(y, len(c.voiced)))
    main = spectrum(ref.primary, actual)
    alt = spectrum(ref.alt, actual)
    words = checks.word_test(y, c, a.words, a.stage.t, ref.windows)
    return {**main, **{"alt_" + k: v for k, v in alt.items()}, **words}
