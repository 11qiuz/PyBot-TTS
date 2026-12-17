"""Retain vowel detail, including modulation lost during re-timing."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.special import expit

from pybot_singer.performance.source import predicted_db
from .._alignment import power
from .._contour import DB, at_level, curve, limit, rms_db
from .._path import continuous
from ._detail import detail, variation

_FOCUS = (
    curve(
        [0, 150, 420, 970, 1850, 2600, 3700, 5800, 7100, 12000],
        [0.1, 0.08, -0.51, -0.43, 0.15, 0.91, 1.21, 0.61, 0.31, 0.12],
    )
    * DB
)


def restore_vowels(control):
    """Adjust voiced frames, preserving aspiration during consonants and voice release."""
    ix = np.flatnonzero(control.voiced)
    if len(ix) < 4:
        return
    x = power(control.log_env[ix])
    level = rms_db(control.log_env[ix])
    initial = predicted_db(control, wide_glottal=True)[ix]
    local, speed = detail(x, ix)
    rapid, movement = variation(level, ix, 1.26, 3.76)
    gain = 0.6 * limit(0.77 * rapid + 0.22 * movement, 2.3)
    control.log_env[ix] = at_level(x + 0.92 * local + 0.86 * speed + 0.7 * _FOCUS, level + gain)
    strong = expit((level - np.percentile(level, 73) + 14.0) / 2.86)
    center = np.clip(distance_transform_edt(control.voiced)[ix] / 5.0, 0, 1) * strong
    amount = 0.43 * center
    noise = control.bap[ix]
    control.bap[ix] = np.clip(noise * (1.0 - amount[:, None] * (1.0 - noise)), 0.004, 0.987)
    control.rd[ix] = np.clip(control.rd[ix] - 0.084 * amount, 0.51, 1.87)
    control.shimmer_frac[ix] *= 1.0 - 0.27 * amount
    # Check the actual LF source gain as well as the contour envelope.
    deficit = initial + gain - predicted_db(control, wide_glottal=True)[ix]
    control.log_env[ix] += DB * 0.61 * continuous(limit(deficit, 2.81), ix, 1.18)[:, None]
