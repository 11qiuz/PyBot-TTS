"""W63. Time-local acoustic measurements and out-of-speaker transfer tests."""

from __future__ import annotations
import numpy as np
from ..source_study import ear
from . import lines, study as st


def windows(spans, n, center):
    """No timing label from a speaking action. The lexical target is shared."""
    t = (np.arange(n) + 0.5) * 5.0
    b, e = 5.0 * spans[center, 1:]
    u = b + min(112.0, 0.45 * (e - b))
    last = 5.0 * spans[-1, 2]
    z = np.array(
        [u - 170.0, b + 20.0, u, u + 80.0, u + 190.0, last - 160.0, last - 63.0, last - 24.0]
    )
    w = np.array([71.0, 40.0, 47.0, 57.0, 76.0, 70.0, 46.0, 39.0])
    return np.exp(-0.5 * ((t[:, None] - z) / w) ** 2)


def readout(x, ref, g):
    voiced = ref.voice & (ref.level > -26.0)
    good = voiced & (ref.pitch > 0.0) & (x.pitch > 0.0)
    pitch = (ear.st(x.pitch) - ear.st(ref.pitch)).clip(-6.0, 6.0)
    raw = np.column_stack(
        (pitch, x.level - ref.level, x.brightness - ref.brightness, x.strength - ref.strength)
    )
    # Missing pitch observations give zero difference. Report their number
    # separately and never substitute the requested trajectory.
    w = g * voiced[:, None]
    p = g * good[:, None]
    values = w.T @ raw / np.maximum(0.85, w.sum(0))[:, None]
    values[:, 0] = p.T @ pitch / np.maximum(0.85, p.sum(0))
    return values


def patterns(data, method, family):
    x = np.array([[r["sound"][method][k] for k in lines.ACTS] for r in data])
    if family == "flat":
        x = x.mean(2, keepdims=True)
    elif family == "shape":
        x -= x.mean(2, keepdims=True)
    elif family != "full":
        raise ValueError("Unknown classifier")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite readout")
    return x


def predict(train, test):
    # One mean template per instruction. The scale floor keeps numerical
    # fluctuations below a fixed size from dominating a small training set.
    ridge = np.array([0.32, 0.48, 0.72, 0.044])
    norm = np.hypot(train.std((0, 1)), ridge)
    templates = train.mean(0)
    d = (test[:, :, None] - templates) / norm
    return np.argmin((d * d).sum((-2, -1)), axis=-1)


def transfer(rows, known, test=None, family="full", fold="new"):
    if fold not in ("new", "old"):
        raise ValueError("Bad fold")
    a, b = (lines.PRIOR, lines.NEW) if fold == "new" else (lines.NEW, lines.PRIOR)
    train = patterns(rows, known, family)
    data = patterns(rows, test or known, family)
    matrix = np.zeros((len(lines.ACTS),) * 2, dtype=int)
    by_actor = {}
    for sp in st.SP:
        u = [i for i, r in enumerate(rows) if r["sp"] != sp and r["uid"] in a]
        v = [i for i, r in enumerate(rows) if r["sp"] == sp and r["uid"] in b]
        if len(u) != 12 or len(v) != 6:
            raise ValueError("Unbalanced transfer")
        y = predict(train[u], data[v])
        np.add.at(matrix, (np.broadcast_to(np.arange(len(lines.ACTS)), y.shape), y), 1)
        by_actor[sp] = [int(z) for z in (y == np.arange(len(lines.ACTS))).sum(1)]
    return dict(
        correct=int(matrix.trace()),
        total=int(matrix.sum()),
        by_actor=by_actor,
        confusion=matrix.tolist(),
    )
