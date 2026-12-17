"""Short closure and release controls for deficient voiced-through stops.

No recorded release or residual, no new oscillator: this only shapes the
ordinary generated air of the current syllable, on its existing clock.
"""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from ..c0_dynamics.excitation import HZ
from ..c0_dynamics.control import DB
from ..harmonic_study import mixture as mix
from ..register_study import channels

BAND = (0, 160, 360, 840, 1700, 2500, 3150, 3950, 5400, 7200, 8800, 10020, 12000)
ALVEOLAR = (-70, -26, -13, -18, -9, -1, -3, -1, 0, -2, -7, -12, -38)
DULL = (-70, -3, 0, 0, -2, -6, -9, -12, -14, -19, -23, -28, -44)


def shape(color=ALVEOLAR):
    return np.exp(DB * np.interp(HZ, BAND, color))


def status(p, a, b, e):
    if not 0 <= a < b < e <= len(p):
        raise ValueError("Invalid onset")
    if b - a < 3:
        return None
    target = max(
        float(np.percentile(p, 90)) * 0.23, float(np.percentile(p[b : min(b + 13, e)], 75))
    )
    floor = np.percentile(p[a : b - 2].clip(1.0e-16), 20)
    depth = float(10 * np.log10(max(target, 1.0e-16) / floor))
    return target, depth, float(channels.fade((29.0 - depth) / 10.0))


def articulate(item, ids, *, seal=1.0, jet=1.0, spectrum=None):
    """IDs refer to phonetic d locations preselected by the language front end."""
    ids = tuple(ids)
    if not (0 <= seal <= 1 and 0 <= jet <= 1 and len(set(ids)) == len(ids)):
        raise ValueError("Bad release control")
    if any(not isinstance(k, (int, np.integer)) or not 0 <= k < len(item.spans) for k in ids):
        raise ValueError("Bad event")
    if not ids or (seal == 0 and jet == 0):
        return item, []
    spec = shape() if spectrum is None else np.asarray(spectrum, dtype=float)
    if (
        spec.shape != HZ.shape
        or np.any(spec < 0)
        or not np.isfinite(spec).all()
        or not np.any(spec > 0)
    ):
        raise ValueError("Bad release shape")
    spec = spec / np.sqrt(np.mean(spec**2))
    s = item.src
    p = mix.power(s)
    h, n = s.magnitude_h.copy(), s.magnitude_n.copy()
    excitation = np.zeros_like(n)
    active = []
    data = []
    if np.any(np.diff(item.spans.ravel()) < 0):
        raise ValueError("Overlapping stops")
    for k in ids:
        a, b, e = map(int, item.spans[k])
        stat = status(p, a, b, e)
        if stat is None:
            continue
        ref, db, strength = stat
        if not strength or ref <= 1.0e-16:
            continue
        i = np.arange(a, b)
        tail = b - 1 - i
        # The closure has an attack shoulder and lifts before the release maximum.
        taper = channels.fade((i - a + 0.68) / 1.65) * channels.fade((tail - 0.9) / 1.8)
        cut = min(24.0, 36.0 - db) * strength * seal
        gain = np.exp(-DB * cut * taper)
        h[i] *= gain[:, None]
        n[i] *= gain[:, None]
        if jet:
            window = np.exp(-0.5 * ((tail - 0.7) / 0.825) ** 2)
            window[tail >= min(b - a - 1, 3)] = 0.0
            excitation[i] = window[:, None] * spec
        active.append((i, ref, strength))
        data.append(
            dict(
                unit=int(k) + 1,
                depth_db=db,
                gate=strength,
                seal_db=cut,
                release=float(strength * jet),
                frames=b - a,
            )
        )
    if not active:
        return item, []
    if jet:
        raw = mix.power(replace(s, magnitude_h=np.zeros_like(h), magnitude_n=excitation))
        for i, target, g in active:
            # Normalize the added air's own pressure estimate, not the vowel or its F0.
            scale = np.sqrt(target / raw[i].max()) * np.exp(-15.0 * DB) * jet * g
            n[i] = np.hypot(n[i], scale * excitation[i])
    if not np.isfinite(n).all() or not np.isfinite(h).all():
        raise ValueError("Nonfinite release")
    return replace(item, src=replace(s, magnitude_h=h, magnitude_n=n)), data
