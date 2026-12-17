"""W47. Syllable actions with separate uncertainty for weak / unpitched vowels."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ..c0_dynamics.control import DB, SR
from ..c0_dynamics.excitation import HZ
from ..register_study import channels, coherent, gestures as gs, pressure
from . import mixture as m, performance as pf, landmarks as lm

N = 14
DURATION = slice(0, 2)
PITCH = slice(2, 5)
LEVEL = slice(5, 8)
OPEN = slice(8, 11)
TONE = slice(11, 14)
GROUPS = (DURATION, PITCH, LEVEL, OPEN, TONE)
LABELS = ("duration", "pitch", "level", "air", "body")
SCALE = np.repeat([0.36, 2.75, 5.0, 0.48, 6.5], [2, 3, 3, 3, 3])
OFFSET = np.repeat([0.0, 0.0, -6.0, 0.48, 6.0], [2, 3, 3, 3, 3])
PHASE = np.array([1.0 / 6, 0.5, 5.0 / 6])


@dataclass(frozen=True)
class Actions:
    native: np.ndarray
    weight: np.ndarray
    context: np.ndarray
    phone: np.ndarray
    start: np.ndarray

    def features(self):
        """Inputs for the conditional model. A separate block estimates phone nuisance means."""
        x = self.native
        confidence = self.weight[:, 2:]
        v = np.c_[x, confidence - 0.5]
        left = np.roll(v, 1, axis=0)
        right = np.roll(v, -1, axis=0)
        left[self.start] = 0.0
        right[np.r_[self.start[1:], True]] = 0.0
        return np.c_[self.context, 0.22 * v, 0.12 * left, 0.12 * right]


def radius(src):
    """Angle of the global quasi-static harmonic/air power partition."""
    gain = np.exp(-DB * channels.loss(src, np.clip(HZ, 1.0, SR / 2.0 - 0.1)))
    gain[0] = 0.0
    noise = pressure.integral((src.magnitude_n * gain) ** 2)
    total = m.power(src)
    return np.arcsin(np.sqrt((noise / total.clip(1.0e-28)).clip(0.0, 1.0)))


def describe(src, spans):
    c = src.control
    f = c.f0_hz
    good = c.voiced & (f >= 58.0) & (f <= 210.0)
    hz = 12.0 * np.log2(pf.interpolate_missing(f, good) / 102.0)
    data = lm.representation(src)
    i = lm.FREQUENCIES

    # A broad relative contrast after removing absolute gain.
    def band(a, b):
        z = data[:, 1:][:, (i >= a) & (i < b)]
        return 10.0 * np.log10(np.mean(10.0 ** (0.1 * z), axis=1))

    body = band(55.0, 490.0) - band(1200.0, 3600.0)
    level = data[:, 0]
    angle = radius(src)
    out = []
    reliability = []
    for a, middle, b in spans:
        ids = np.arange(middle, b)
        if not len(ids):
            ids = np.array([min(middle, len(f) - 1)])
        u = (np.arange(len(ids)) + 0.5) / len(ids)
        kernel = np.exp(-0.5 * ((u[None, :] - PHASE[:, None]) / 0.195) ** 2)
        kernel /= kernel.sum(1, keepdims=True)
        belief = kernel @ good[ids].astype(float)
        use = kernel * (0.045 + 0.955 * good[ids])
        use /= use.sum(1, keepdims=True)
        pitch = use @ hz[ids]
        loud = kernel @ level[ids]
        air = kernel @ angle[ids]
        shade = kernel @ body[ids]
        length = np.log((np.array([middle - a, b - middle]) + 5.0) / np.array([17.0, 26.0]))
        values = np.r_[length, pitch, loud, air, shade]
        out.append(((values - OFFSET) / SCALE).clip(-3.8, 3.8))
        support = channels.fade((loud + 37.0) / 18.0) * min(1.0, (b - middle) / 6.0)
        reliability.append(
            np.r_[0.4 + 0.6 * (middle > a), 1.0, support * belief, support, support, support]
        )
    return np.asarray(out), np.asarray(reliability)


def inputs(a):
    w = a.words
    x, weight = describe(a.plan, a.stage.t)
    codes = gs.design(w)
    pre, post = coherent.numbering(w)
    before = pre == 0
    after = post == 0
    # Voicing and source features are intentionally absent here.
    phone = np.c_[codes["intercept"], codes["phone"]]
    dots = np.array(
        [
            [
                d["punctuation"] in ("？", "?"),
                d["punctuation"] in ("，", ","),
                d["light"],
                d["strength"],
                d["word_end"],
                d["pause"] >= 35.0,
                d["pause"] > 220.0,
            ]
            for d in w
        ],
        float,
    )
    tone = codes["tone"]

    def prior(x):
        return np.where(before[:, None], 0.0, np.roll(x, 1, axis=0))

    def next_(x):
        return np.where(after[:, None], 0.0, np.roll(x, -1, axis=0))

    context = np.c_[
        phone * 0.57,
        tone,
        0.58 * prior(tone),
        0.52 * next_(tone),
        0.32 * codes["adjacent"],
        0.54 * codes["position"],
        0.48 * dots,
        0.32 * next_(dots),
        0.26 * prior(dots),
        tone * (np.exp(-post / 2.0))[:, None],
        0.84 * tone * np.exp(-pre / 2.0)[:, None],
        np.exp(-pre / 4.0),
        np.exp(-post / 4.0),
        np.log1p(pre + post) * 0.24,
    ]
    return Actions(x, weight, context, phone, before)
