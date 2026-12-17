"""Lower speaking register for the studio narrator, applied to controls before synthesis."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth

from tools.naturalness.zh_p9_trajectory_match import DB, FREQ, interp, rms_db, shape

from .core import LarynxControl


def _level(env, db):
    return env + DB * (db - rms_db(env))[:, None]


def _pitch(c):
    frames = np.flatnonzero(c.voiced)
    return np.interp(np.arange(len(c.voiced)), frames, 12.0 * np.log2(c.f0_hz[frames] / 238.0))


def lower_register(source: LarynxControl) -> LarynxControl:
    """Lengthen the tract, lower the glottal rate and rebalance the pressure together.

    This is a different register of one narrator. The processed voice has no
    enrollment, extra speech bank or audio-domain pitch shifting.
    """
    from pybot_singer.performance.source import predicted_db

    c = source.copy()
    voice = source.voiced
    if not voice.any():
        return c
    level = rms_db(source.log_env)
    active = voice & (level > np.percentile(level, 92) - 36)
    if not active.any():
        active = voice
    pitch = 132.0
    scale = 0.877
    # Low resonances follow the longer tract. Preserve more of the absolute
    # frequency of teeth and tongue noise than of the vowel formants.
    freq = np.array([0, 220, 550, 910, 1800, 3010, 4750, 6700, 9100, 12000.0])
    dest = freq * [
        1.0,
        pitch / 242.0,
        0.76 * scale + 0.24 * pitch / 242.0,
        scale,
        scale,
        scale,
        0.23 + 0.77 * scale,
        0.47 + 0.53 * scale,
        0.74 + 0.26 * scale,
        1.0,
    ]
    warp = np.interp(FREQ, dest, freq)
    vowels = interp(source.log_env, FREQ, warp)
    consonants = interp(source.log_env, FREQ, (FREQ + warp) * 0.5)
    w = smooth(voice.astype(float), 1.4)[:, None]
    base = shape(w * vowels + (1.0 - w) * consonants)
    tilt = np.interp(
        FREQ,
        [0, 90, 230, 390, 680, 1090, 2040, 2800, 3470, 5150, 6700, 9800, 12000],
        [0, 0, 1.22, 0.10, -0.3, -0.8, -0.7, -1.1, -0.8, -0.85, -0.77, -1.71, -2.0],
    )
    base += DB * (0.46 + 0.54 * w) * tilt
    c.log_env[:] = _level(base, level)
    contour = _pitch(source)
    slow = smooth(contour, 1.1)
    st = 0.88 * slow + 0.86 * (contour - slow)
    st -= 0.33 * np.median(st[active])
    c.f0_hz[voice] = (pitch * np.exp2(st[voice] / 12)).clip(63, 340)
    c.rd[voice] = np.clip(1.06 + 0.65 * (source.rd[voice] - np.median(source.rd[active])), 0.70, 1.28)
    c.bap[voice] = np.clip(
        source.bap[voice] + 0.8 * np.array([0.011, 0.023, 0.024, 0.035, 0.04, 0.03]), 0.006, 0.91
    )
    c.jitter_frac[voice] *= 1.3

    # Increase fold tension with vocal effort. Weaker endings get a little
    # more aspiration and less high-frequency power.
    db = rms_db(c.log_env)
    st = _pitch(c)
    st -= np.median(st[voice])
    relative = ((db - np.percentile(db[voice], 86)) / 14).clip(-1.42, 0.52)
    effort = smooth(relative * 0.66 + st / 13, 3.7)
    effort -= np.median(effort[voice])
    c.rd[voice] = np.clip(c.rd[voice] - 0.152 * effort[voice], 0.75, 1.42)
    c.shimmer_frac[voice] = np.clip(c.shimmer_frac[voice] - 0.013 * effort[voice], 0.015, 0.06)
    c.jitter_frac[voice] = np.clip(c.jitter_frac[voice] - 0.0013 * effort[voice], 0.003, 0.01)
    c.bap[voice] = np.clip(
        c.bap[voice] - effort[voice, None] * np.array([0.011, 0.033, 0.059, 0.06, 0.06, 0.08]), 0.004, 0.9
    )
    accent = np.clip(smooth(st, 2.0) - smooth(st, 23), -3, 3)
    delta = np.clip(
        0.096 * accent - 0.26 * (st - smooth(st, 1.8)) + 0.075 * (smooth(st, 10) - smooth(st, 35)),
        -0.64,
        0.6,
    )
    c.f0_hz[voice] *= np.exp2(delta[voice] / 12)
    band = np.interp(
        FREQ, [0, 300, 605, 1250, 2400, 4700, 6000, 9550], [0, -0.08, 0.0, 0.27, 0.7, 1.0, 1.0, 1.0]
    )
    c.log_env[:] = _level(c.log_env + DB * (effort * 1.25)[:, None] * band, db)
    # Compensate for different harmonic sampling of the same moving vowel.
    diff = predicted_db(source, wide_glottal=True) - predicted_db(c, wide_glottal=True)
    pressure = smooth(np.clip(diff, -2.5, 2.5), 2.0)
    gain = np.clip(0.58 * (0.68 * pressure + 0.66 * effort + 0.12 * accent), -2.0, 1.8)
    c.log_env[:] = _level(c.log_env, db + gain * smooth(voice.astype(float), 1.6))
    return c
