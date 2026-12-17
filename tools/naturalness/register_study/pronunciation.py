"""A finite set of contextual spline features for Mandarin onset and rime positions."""

from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter1d, distance_transform_edt
from . import channels

INITIALS = tuple("_ b p m f d t n l g k h j q x zh ch sh r z c s".split())
FINALS = tuple(
    "a o e i u v ai ei ao ou ia ie ua uo ve iao iou uai uei an en ang eng ong er ian in iang ing iong uan uen uang ueng van vn iz ir".split()
)
MANNERS = ("_", "bdg", "ptk", "mn", "l", "fh", "z", "c", "s", "zh", "ch", "sh", "r", "j", "q", "x")
TONE = (1, 2, 3, 4, 5)
INITIAL_LOOKUP = {
    k: next(i for i, s in enumerate(MANNERS) if (k in s if i in (1, 2, 3, 5) else k == s))
    for k in INITIALS
}


def index(pool, v):
    return pool.index(v) if v in pool else len(pool)


def onehot(n, j):
    return np.eye(n + 1)[j]


def features(w, spans, v):
    """Context depends on the requested text and its synthesis clock, not an alignment."""
    if not w or np.shape(spans) != (len(w), 3) or len(v) < 1:
        raise ValueError("Bad syllables")
    sp = np.clip(np.asarray(spans, int), 0, len(v))
    if np.min(np.diff(sp.ravel())) < 0:
        raise ValueError("Overlapping speech units")
    t = np.arange(len(v)) + 0.5
    border = 0.5 * (sp[:-1, 2] + sp[1:, 0])
    ix = np.searchsorted(border, t, side="right")
    a, m, b = sp[ix].T
    vpart = t >= m
    # Suppress word identity in an intentional break, but let boundary features act at its sides.
    gap = np.maximum(0.0, np.maximum(a - t, t - b))
    support = channels.fade(1.0 - gap / 5.0)
    p = np.where(vpart, (t - m) / np.maximum(1, b - m), (t - a) / np.maximum(1, m - a)).clip(
        0.0, 1.0
    )
    f = np.clip((t - a) / np.maximum(1, b - a), 0.0, 1.0)

    def basis(u, k):
        q = np.exp(-0.5 * ((k - 1) * u[:, None] - np.arange(k)) ** 2 / 0.66**2)
        return q / np.sqrt((q * q).sum(1, keepdims=True))

    def block(feat, weight):
        return (feat[:, :, None] * weight[:, None, :]).reshape(len(v), -1)

    initial = np.array([index(INITIALS, z["onset"] or "_") for z in w])
    manner = np.array([INITIAL_LOOKUP.get(z["onset"] or "_", len(MANNERS)) for z in w])
    final = np.array([index(FINALS, z["rime"]) for z in w])
    tone = np.array([index(TONE, int(z["tone"])) for z in w])

    def h(x, k):
        return onehot(len(x), k)

    A = h(INITIALS, initial[ix])
    B = h(FINALS, final[ix])
    C = h(TONE, tone[ix])
    prev = h(FINALS, np.r_[len(FINALS), final][ix])
    nxt = h(MANNERS, np.r_[manner, len(MANNERS)][ix + 1])
    vpart = vpart.astype(float)
    flags = np.array(
        [
            [
                float(z["light"]),
                float(z["word_end"]),
                float(z["strength"]),
                float(z["boundary"] >= 2),
                float(z["boundary"] >= 3),
                float(z["pause"] >= 100.0),
                float(i == len(w) - 1),
                float(i == 0),
            ]
            for i, z in enumerate(w)
        ]
    )
    dur = np.column_stack(
        (
            np.log(np.maximum(1, b - a) / 32.0).clip(-1.5, 1.5),
            np.log(np.maximum(1, b - m) / 21.0).clip(-1.5, 1.5),
            np.log(np.maximum(1, m - a) / 14.0).clip(-1.5, 1.5),
        )
    )
    vec = np.column_stack(
        (
            block(A, basis(p, 3) * (1.0 - vpart)[:, None]),
            block(B, basis(p, 5) * vpart[:, None]),
            0.54 * A * np.exp(-np.maximum(t - m, 0.0)[:, None] / 8.0),
            0.49 * B * np.exp(-np.maximum(m - t, 0.0)[:, None] / 9.0),
            0.43 * prev * np.exp(-np.maximum(t - a, 0.0)[:, None] / 9.0),
            0.48 * nxt * np.exp(-np.maximum(b - t, 0.0)[:, None] / 9.0),
            0.49 * block(C, basis(f, 4)),
            0.34 * block(flags[ix], basis(f, 3)),
            0.27 * block(dur, basis(f, 3)),
            basis(p, 4) * (1.0 - vpart)[:, None],
            basis(p, 5) * vpart[:, None],
        )
    )
    vec = gaussian_filter1d(vec * support[:, None], 1.32, axis=0, mode="nearest")
    # Slowly approaching the start or end of an actual voicing run is an additional clock.
    d = np.where(v, distance_transform_edt(v), distance_transform_edt(~v))
    prev = np.r_[True, np.diff(v) != 0]
    nxt = np.r_[prev[1:], True]
    left = t - np.maximum.accumulate(np.where(prev, t, 0.0))
    right = np.minimum.accumulate(np.where(nxt, t, np.inf)[::-1])[::-1] - t
    edge = np.column_stack([np.exp(-x / j) for j in (2.0, 6.0) for x in (left, right, d)])
    out = np.column_stack((np.ones(len(t)), support, 0.65 * edge, vec))
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite features")
    return out
