"""Text-time design and trajectory decoding for sparse acoustic landmarks.

No matching, labels, recordings, neural inference or lookup of examples here.
"""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.linalg import solveh_banded
from ..register_study import pronunciation
from . import landmarks as lm, study as st

WEIGHTS = st.DOCS / "directions.npz"
BLOCKS = ("phone", "acoustic", "joint", "context")
NUM = 31
SCALE = 1.3


@dataclass(frozen=True)
class Design:
    phone: np.ndarray
    acoustic: np.ndarray
    context: np.ndarray
    const: np.ndarray
    shift: np.ndarray
    edges: np.ndarray

    def matrix(self, k):
        if k not in BLOCKS:
            raise ValueError("Unknown cues")
        d = [self.const]
        if k != "acoustic":
            d.append(self.phone)
        if k != "phone":
            d.append(self.acoustic)
        if k == "context":
            d.append(self.context)
        return np.column_stack(d)


def design(a, g):
    p = a.plan
    c = p.control
    t = g.t
    v = c.voiced
    lev = lm.representation(p)
    x = lm.fit(g, lev, np.ones(len(v)), 0.22)
    db = x[:, 0] / 14.0
    sp = x[:, 1:] / 26.0
    f = np.where(v, np.log2(c.f0_hz.clip(55.0) / 105.0), 0.0)
    scalar = np.c_[v.astype(float), f, c.bap * 0.36]
    voice = lm.fit(g, scalar, np.ones(len(v)), 0.22)
    # The laryngeal state, not an inferred recording clock.
    local = np.c_[db, sp, voice]
    smooth = gaussian_filter1d(local, 1.5, axis=0, mode="nearest")
    contrast = local - smooth
    center = np.arange(len(t))
    prev = np.r_[0, center[:-1]]
    nxt = np.r_[center[1:], len(t) - 1]
    before = np.exp(-np.maximum(t - t[prev] - 12.0, 0.0) / 6.0)
    after = np.exp(-np.maximum(t[nxt] - t - 12.0, 0.0) / 6.0)
    acc = np.c_[
        0.68 * local,
        0.36 * contrast,
        0.26 * (local - local[prev]) * before[:, None],
        0.26 * (local[nxt] - local) * after[:, None],
    ]
    labels = pronunciation.features(a.words, a.stage.t, v)
    # Remove timing features computed from voicing from the phone-only ablation.
    code = lm.fit(g, labels[:, 8:], np.ones(len(v)), 0.2)
    vowel = g.sector.astype(float)
    form = 2.0 * g.phase - 1.0
    const = np.c_[np.ones(len(t)), vowel * 0.7, form * 0.35]
    phi = np.c_[
        0.55 * (vowel - 0.5),
        0.40 * form,
        0.30 * (voice[:, 0] - 0.5),
        0.16 * np.clip(db + 0.65, -1.0, 1.0),
    ]
    context = (local[:, None, :] * phi[:, :, None]).reshape(len(t), -1)
    # Taper links across long gaps. Never use another utterance as a neighbour.
    dt = np.diff(t)
    weight = np.exp(-np.maximum(dt - 10.0, 0.0) / 5.0)
    linked = g.syllable[1:] == g.syllable[:-1]
    shift = np.c_[
        np.diff(code, axis=0) * 0.68,
        np.diff(acc, axis=0) * 0.57,
        (local[1:] + local[:-1]) * 0.18,
        linked * 0.69,
        (np.diff(vowel)) * 0.68,
        voice[:-1, 0] * 0.36,
        voice[1:, 0] * 0.36,
        form[:-1] * 0.3,
        form[1:] * 0.3,
        np.log(dt.clip(1.0) / 7.0) * 0.26,
        np.ones(len(dt)),
    ]
    return Design(code, acc, context, const, shift, weight)


def integrate(position, steps, w, scale=SCALE):
    n = len(position)
    if (
        steps.shape != (n - 1, position.shape[1])
        or w.shape != (n - 1,)
        or np.min(w) < 0.0
        or scale < 0.0
    ):
        raise ValueError("Invalid connection")
    z = scale * w
    off = np.r_[-z, 0.0]
    diag = 1.0 + np.r_[z, 0.0] + np.r_[0.0, z]
    rhs = position.copy()
    rhs[:-1] -= z[:, None] * steps
    rhs[1:] += z[:, None] * steps
    return solveh_banded(np.stack([diag, off]), rhs, lower=True)


@lru_cache(maxsize=1)
def load():
    with np.load(WEIGHTS, allow_pickle=False) as z:
        if set(z.files) != set(BLOCKS) | {"step"}:
            raise ValueError("Model format")
        out = {k: z[k] for k in z.files}
    if any(a.shape[1] != NUM or not np.isfinite(a).all() for a in out.values()):
        raise ValueError("Invalid model")
    return out


def estimate(d, mode="path", model=None):
    p = load() if model is None else model
    if mode in BLOCKS:
        return d.matrix(mode) @ p[mode]
    base = d.matrix("context") @ p["context"]
    if mode == "path":
        diff = d.shift @ p["step"]
    elif mode == "smooth":
        diff = np.zeros_like(base[1:])
    elif mode == "back":
        diff = -(d.shift @ p["step"])
    else:
        raise ValueError(mode)
    return integrate(base, diff, d.edges)


def predict(a, mode="path", model=None):
    g = lm.grid(a.stage.t, len(a.want))
    d = design(a, g)
    y = estimate(d, mode, model)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite prediction")
    return g, y


def update(a, mode="path", model=None, volume=1.0, color=1.0, flip=False):
    g, y = predict(a, mode, model)
    if flip:
        y = lm.reverse(g, y)
    return lm.apply(
        a.plan, lm.expand(g, y), lm.support(a.plan, a.stage.t), volume=volume, color=color
    )
