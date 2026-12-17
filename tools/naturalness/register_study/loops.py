"""Geometry of joint speech paths, invariant to a common reparametrization of a polygon."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.fft import rfft
from ..c0_dynamics.control import SR, HOP
from . import coherent, tailmeter

EDGES = np.array([60.0, 245.0, 510.0, 980.0, 1630.0, 2620.0, 3860.0, 5490.0, 8620.0])
OTHER = np.array([52.0, 217.0, 465.0, 1080.0, 1790.0, 2750.0, 4080.0, 5900.0, 8150.0])
LABELS = ("bass", "low", "first", "lower", "front", "mid", "upper", "air", "pressure", "period")
WIDTH = len(LABELS)
K = len(EDGES) - 1
LEFT, RIGHT = np.triu_indices(WIDTH, 1)
COUNT = len(LEFT)


@dataclass(frozen=True)
class Reading:
    curve: np.ndarray
    span: np.ndarray


def observe(y, n, real=False, other=False):
    """Eight band levels, their total and a pitch-agnostic repeatability score."""
    edges = OTHER if other else EDGES
    w = np.blackman(1104) if other else np.hanning(672)
    p = np.arange(n) * HOP + (0 if real else HOP // 2)
    p = p.clip(0, len(y) - 1)
    z = np.pad(y, len(w) // 2)[p[:, None] + np.arange(len(w))]
    q = abs(rfft(z * w, n=2048, axis=1)) ** 2
    f = np.fft.rfftfreq(2048, 1 / SR)
    energy = np.add.reduceat(q, np.searchsorted(f, edges), axis=1)[:, :-1]
    energy = np.maximum(energy, 0.0)
    total = energy.sum(axis=1)
    a = np.percentile(total, 90)
    if not np.isfinite(a) or a < 1.0e-14:
        raise ValueError("Silent signal")
    # One spatial unit corresponds to 10 dB. The soft floor applies at -48 dB.
    db = np.log10(np.column_stack((energy, total)) / a + 10**-4.8)
    periodic = tailmeter.regularity(y, p)[1] if other else coherent.repeated(y, p)
    out = np.column_stack((db, 3.3 * periodic))
    if out.shape != (n, WIDTH) or not np.isfinite(out).all():
        raise ValueError("Invalid acoustic observations")
    return out


def area(curve):
    """Area of each planar projection, closed by a straight chord."""
    if curve.ndim != 2 or len(curve) < 2:
        raise ValueError("Incomplete trace")
    x = curve - curve[0]
    y = x[:-1].T @ x[1:]
    return (y - y.T) * 0.5


def table(x):
    """All pairwise edge integrals. Arbitrary segments cost just two lookups."""
    d = np.column_stack(
        (
            x[:-1, LEFT] * x[1:, RIGHT] - x[1:, LEFT] * x[:-1, RIGHT],
            np.linalg.norm(np.diff(x, axis=0), axis=1),
        )
    )
    return np.vstack((np.zeros((1, COUNT + 1)), np.cumsum(d, axis=0)))


def segments(x, a, b, cache=None):
    """Inclusive endpoints. Zero-length segments are allowed and have zero area."""
    if (
        len(x) < 1
        or x.shape[1:] != (WIDTH,)
        or len(a) != len(b)
        or np.any((a < 0) | (b >= len(x)) | (a > b))
    ):
        raise ValueError("Invalid interval")
    if cache is None:
        cache = table(x)
    d = cache[b] - cache[a]
    y = x[a]
    z = x[b]
    signed = 0.5 * (d[:, :COUNT] + z[:, LEFT] * y[:, RIGHT] - z[:, RIGHT] * y[:, LEFT])
    return signed, d[:, -1], z - y


def runs(w, t, n):
    """Center of one rime to the center of the next within a punctuation group."""
    if t.shape != (len(w), 3) or np.min(np.diff(t.ravel())) < 0:
        raise ValueError("Expected ordered syllables")
    pre, post = coherent.numbering(w)
    mark = ((t[:, 1] + t[:, 2]) // 2).clip(0, n - 1)
    return np.flatnonzero(post > 0), mark


def family(w):
    categories = {
        "stop": "b d g".split(),
        "aspirated": "p t k".split(),
        "friction": "f h".split(),
        "sibilant": "zh ch sh z c s j q x".split(),
        "sonorant": "m n l r".split(),
        "vowel": [""],
    }
    tag = {k: name for name, vs in categories.items() for k in vs}
    return np.array([tag.get(q["onset"], "other") for q in w])


def example():
    # Inserting more points along the line segments changes speed, not the signed area.
    a = np.array([[0.1, 0.3], [0.4, 1.2], [1.7, 1.3], [2.0, 0.2], [1.3, -0.2], [0.2, 0.0]])
    dense = np.concatenate(
        [
            np.linspace(x, y, n, endpoint=False)
            for n, x, y in zip((1, 21, 3, 13, 9), a[:-1], a[1:], strict=True)
        ]
    )
    dense = np.vstack((dense, a[-1]))
    moved = dense.copy()
    moved[:, 1] = np.interp(np.arange(len(dense)) - 13, np.arange(len(dense)), dense[:, 1])
    moved[-1] = dense[-1]
    return {
        k: float(area(x)[0, 1])
        for k, x in [("simple", a), ("common", dense), ("separate", moved), ("reverse", a[::-1])]
    }
