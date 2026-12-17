"""Airflow around phrase edges in the optional expressive readings.

The spectral and level curves below summarize 1,570 quiet unvoiced intervals
in the Mandarin TRAIN bank. They have no words, phase or waveform information.
The noise itself is generated in the cycle renderer.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth

from tools.naturalness.zh_p9_trajectory_match import DB, rms_db
from ._contour import at_level, curve

_BANDS = np.array(
    [
        0.0,
        90.0,
        180.0,
        350.0,
        590.0,
        830.0,
        1140.0,
        1570.0,
        1920.0,
        2370.0,
        2840.0,
        3390.0,
        3960.0,
        4620.0,
        5400.0,
        6250.0,
        7230.0,
        8410.0,
        9600.0,
        10750.0,
        11950.0,
    ]
)
_INNER = np.array(
    [
        -0.8,
        0.6,
        1.8,
        2.1,
        2.7,
        -1.2,
        -1.6,
        -1.4,
        5.7,
        1.3,
        -2.5,
        -0.1,
        -4.9,
        -10.1,
        -12.7,
        -15.7,
        -19.3,
        -21.0,
        -20.4,
        -24.1,
        -29.3,
    ]
)
_OUTER = np.array(
    [
        6.4,
        7.4,
        7.5,
        4.5,
        1.6,
        -2.0,
        -1.9,
        -4.5,
        -2.4,
        -8.2,
        -10.7,
        -9.0,
        -12.7,
        -15.3,
        -18.3,
        -19.6,
        -23.1,
        -22.5,
        -22.2,
        -24.9,
        -29.9,
    ]
)
_PROFILE = np.array(
    [
        -28.0,
        -17.0,
        -12.0,
        -9.0,
        -4.2,
        -2.0,
        -1.1,
        -0.8,
        -0.6,
        -0.4,
        -0.1,
        0.0,
        -0.3,
        -0.6,
        -1.6,
        -3.5,
        -6.1,
        -10.0,
        -12.1,
        -14.8,
        -25.0,
    ]
)


def phrases(u):
    first = 0
    for j, (a, s, b) in enumerate(u.spans):
        if j + 1 == len(u.spans) or u.spans[j + 1][0] - b > 2:
            yield first, j
            first = j + 1


def _intake(c, begin, end, level, form, rng):
    """Fill only quiet unvoiced frames. Level is relative to the local register."""
    m = end - begin
    if m < 19:
        return
    t = (np.arange(m) + 0.5) / m
    pulse = np.clip(t + rng.uniform(-0.17, 0.17) * np.sin(t * np.pi), 0, 1)
    phase = np.interp(pulse, np.linspace(0, 1, len(_PROFILE)), _PROFILE)
    pressure = level + phase + smooth(rng.normal(size=m), 1.4) * 2.5
    central = np.sin(np.pi * pulse) ** 1.5
    ratio = np.clip(form + rng.uniform(-0.067, 0.067), 0.78, 1.17)
    mod = smooth(rng.normal(size=len(_BANDS)), 1.1) * 3.5
    hi = curve(_BANDS * ratio, _INNER + mod)
    low = curve(_BANDS * ratio, _OUTER + mod)
    coeff = at_level(DB * (low + central[:, None] * (hi - low)), pressure)
    ix = np.arange(begin, end)
    silent = (rms_db(c.log_env[ix]) < pressure) & (~c.voiced[ix])
    c.log_env[ix[silent]] = coeff[silent]
    c.bap[ix[silent]] = 1.0


def airflow(u, c, form, seed, *, intake=None, release=0.75, opening=0.80):
    """Soften entries and releases, optionally admitting a little breath in a long gap."""
    rng = np.random.default_rng(seed + 4423)
    v = c.voiced
    lv = rms_db(c.log_env)
    ref = np.percentile(lv[v], 84)
    last = -640
    for i, j in phrases(u):
        s = u.spans[i][0]
        b = u.spans[j][2]
        ln = j - i + 1
        mark = u.units[j]["punct_after"]
        sent = j + 1 == len(u.units) or mark in ("。", "？", "！", "?", "!", ".", "；", ";")
        nxt = u.spans[j + 1][0] if j + 1 < len(u.units) else len(v)
        if release:
            # Retain a decaying aperiodic resonance immediately after the pressure subsides.
            ix = np.flatnonzero(v[s:b] & (lv[s:b] > ref - 17.0)) + s
            if len(ix):
                z = ix[-1]
                if b - 1 - z < 24:
                    w = min(nxt, b + 9)
                    end = min(w, z + 25)
                    front = max(z - 12, s)
                    rg = np.arange(front, end)
                    fade = np.clip((rg - z + 11.0) / 15.0, 0.0, 1.0)
                    c.bap[rg] = np.clip(
                        c.bap[rg] + release * fade[:, None] * np.array([0.12, 0.22, 0.27, 0.26, 0.2, 0.1]),
                        0.003,
                        1.0,
                    )
                    fall = ref - 16.0 - np.maximum(rg - z, 0.0) * 1.85 + 0.85 * release
                    echo = smooth(c.log_env[max(s, z - 2)], 4.1)
                    tilt = curve(
                        [0, 190, 670, 1400, 2400, 3800, 6400, 10100],
                        [0, 0.23, 0.67, 4.0, 5.7, 6.7, 6.3, 4.5],
                    )
                    extra = at_level((echo + DB * tilt)[None, :], fall)
                    amount = release * fade * np.minimum(0.88, np.maximum(0.0, (fall - lv[rg]) / 9.0))
                    c.log_env[rg] = 0.5 * np.logaddexp(
                        2 * c.log_env[rg], 2 * extra + np.log(np.maximum(1e-15, amount[:, None]))
                    )
        if opening and s > 0:
            ix = np.flatnonzero(v[s:b] & (lv[s:b] > ref - 18.0)) + s
            if len(ix):
                k = ix[0]
                if k - s < 15:
                    rg = np.arange(max(0, s - 7), min(k + 16, b))
                    weight = np.clip((k + 14 - rg) / 15.0, 0.0, 1.0) * opening
                    c.bap[rg] = np.minimum(
                        1.0, c.bap[rg] + weight[:, None] * np.array([0.109, 0.2, 0.28, 0.19, 0.12, 0.08])
                    )
                    c.log_env[rg] -= DB * (1.4 * weight)[:, None]
                    if k - s < 6:
                        jj = rg[rg < k]
                        env = smooth(c.log_env[min(b - 1, k + 3)], 5.2)
                        color = DB * curve([0, 230, 840, 1800, 3300, 7000], [0, 0, 1, 4.0, 7.0, 6.7])
                        extra = at_level((env + color)[None, :], ref - 25.0 - (k - jj) * 2.4)
                        c.log_env[jj] = 0.5 * np.logaddexp(2 * c.log_env[jj], 2 * extra + np.log(opening))
        gap = nxt - b
        if intake is None or gap < 35 or j + 1 == len(u.units):
            continue
        # Skip interjections. Leave breathing room before a following stop.
        if ln <= 2 or b - last < 410 or (not sent and (gap < 45 or ln < 6 or b - last < 525)):
            continue
        count = gap - 7
        m = min(count, int(rng.uniform(45.0, 69.0)))
        end = nxt - max(3, int((count - m) * rng.uniform(0.24, 0.59) + 3.0))
        level = ref + intake + (1.7 if ln >= 8 else -1.5) + rng.uniform(-2.5, 1.5)
        _intake(c, end - m, end, level, form, rng)
        last = nxt
