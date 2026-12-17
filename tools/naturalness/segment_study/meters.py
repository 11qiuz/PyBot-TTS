"""Read articulation cues from a newly generated signal, without a neural recognizer."""

from __future__ import annotations

import numpy as np
from ..c0_dynamics.control import HOP, SR
from ..source_study import ear, rests
from ..articulation_study import axis
from ..phrase_study import probe
from ..register_study import playlist


def db(x):
    return 10.0 * np.log10(np.maximum(x, 1.0e-18))


def repeat(y, ids, hz):
    """Normalized correlation at the commanded period inside a 35 ms Hann window."""
    x = np.asarray(y, dtype=float)
    f = np.asarray(hz)
    if len(ids) != len(f) or np.any(f <= 55.0):
        raise ValueError("Need voiced targets")
    offset = 1152
    pad = np.pad(x, offset)
    times = offset + HOP * (ids[:, None] + 0.5) + np.arange(-420, 420)[None, :]
    w = np.hanning(times.shape[1])

    def corr(lag):
        def at(t):
            lo = t.astype(int)
            d = t - lo
            return pad[lo] * (1.0 - d) + pad[lo + 1] * d

        a, b = at(times - lag), at(times + lag)
        num = np.sum(a * b * w, axis=1)
        den = np.sqrt(np.sum(a * a * w, axis=1) * np.sum(b * b * w, axis=1))
        return num / den.clip(1.0e-16)

    return corr(0.5 * SR / f[:, None])


def measure(t, y, k, hz):
    q = t.src.control
    a, m, b = map(int, t.spans[k])
    if not (0 <= a < m < b <= len(q.voiced)) or len(y) != q.n_samples:
        raise ValueError("Missing onset or rime")
    v = np.flatnonzero(q.voiced[m:b]) + m
    if len(v) < 4:
        raise ValueError("No nucleus")
    f = ear.pitch(y, len(q.voiced), hz)
    p = q.f0_hz[v]
    onset = y[a * HOP : m * HOP].astype(float)
    rime = y[m * HOP : b * HOP].astype(float)
    power = np.mean(rime**2)
    level = playlist.active(y)
    win = rests.frame_rms(y, len(q.voiced))[m:b]
    threshold = db((win / level) ** 2)
    weight = np.r_[onset, rime] ** 2
    observed = f[v] > 0
    right = observed & (np.abs(ear.st(p) - ear.st(f[v])) < 1.5)
    h, n, _ = probe.shares(t.src)
    rep = repeat(y, v, p)
    split = max(2, len(v) // 5)
    scores = axis.measure(y, t.spans[k])
    z = dict(
        duration_ms=(b - a) * 5,
        voiced_ms=len(v) * 5,
        initial_ms=(m - a) * 5,
        detected_ms=int(np.sum(f[m:b] > 0)) * 5,
        active_ms=5 * int(np.sum(threshold >= -18.0)),
        pitch=float(np.median(ear.st(p) - ear.st(hz))),
        slope=float(ear.st(np.median(p[-split:])) - ear.st(np.median(p[:split]))),
        periodic=float(np.mean(observed)),
        accurate=float(np.mean(right)),
        correlation=float(np.mean(rep)),
        end_correlation=float(np.mean(rep[-split:])),
        ratio=float(db(np.sum(h[v])) - db(np.sum(n[v]))),
        initial_db=float(db(np.mean(onset**2) / level**2)),
        rime_db=float(db(power / level**2)),
        contrast_db=float(db(power) - db(np.mean(onset**2))),
        end_db=float(db(np.mean(rime[len(rime) * 2 // 3 :] ** 2) / level**2)),
        center_ms=float(np.average(np.arange(len(weight)) + 0.5, weights=weight) / 24),
        **scores,
    )
    if not np.all(np.isfinite(list(z.values()))):
        raise ValueError("Bad acoustic readout")
    return z
