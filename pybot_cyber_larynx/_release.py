"""Speaker-dependent weak syllables and phrase release for connected speech."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter1d as smooth,
    maximum_filter1d,
    minimum_filter1d,
)
from scipy.special import expit

from pybot_singer.performance.source import predicted_db

from ._alignment import power
from ._contour import at_level, limit, rms_db, semitones

_AIR = 0.65
_ROUGHNESS = 0.67 * _AIR


def _phrasing(u, n, rate, breath):
    """Within a phrase, shorten unstressed syllables more than their onsets."""
    speed = np.clip((rate - 3.55) / 1.38, -1.0, 1.0)
    end = np.zeros(n)
    reduced = np.zeros(n)
    mute = np.zeros(n)
    flow = np.ones(n)
    for i, (word, (a, m, b)) in enumerate(zip(u.units, u.spans, strict=True)):
        final = i + 1 == len(u.spans) or u.spans[i + 1][0] > b + 4
        soft = (
            word["tone"] == 5
            or word["is_func_word"]
            or word["hanzi"] in "了着的地得是吧呢吗呀啊和在你把给就"
        )
        sonorant = word["onset"] in ("l", "n", "m", "r", "")
        if final:
            end[m:b] = np.linspace(0.0, 1.0, b - m) ** 2
        elif not word["is_word_final"]:
            reduced[m:b] = 0.31
        if soft:
            reduced[a:b] = 0.58 if final else 0.91
        if sonorant:
            mute[a:m] = 1.0
        weight = (0.62 if final else 1.0) * (0.81 + 0.19 * (b - a > 32))
        offset = 0.048 - 0.091 * speed - 0.12 * breath - 0.105 * reduced[a:b] + 0.037 * final
        flow[a:b] = 1.0 + 0.26 * offset * weight
        if not sonorant:
            flow[a:m] += 0.36 * (1.0 - flow[a:m])
    return end, smooth(reduced, 2.5), mute, smooth(flow, 3.0)


def _soften(c, weight, reduced, end, level):
    """Fade voicing continuously. Allow a full release only in a quiet run."""
    v = c.voiced
    soft = smooth(expit((weight + 0.18 * reduced + 0.24 * end - 0.72) / 0.173), 1.2)
    amount = np.clip(_AIR * soft[v], 0.0, 0.96)[:, None]
    base = c.bap[v]
    noise = (0.97 - base) * np.array([0.91, 0.9, 0.86, 0.76, 0.61, 0.45])
    c.bap[v] = np.minimum(0.975, base + amount * noise)
    weak = smooth(weight + 0.12 * end + 0.077 * reduced, 1.3) > 1.43 - 0.40 * _AIR
    quiet = minimum_filter1d(weak & v & (level < -4.3), 3)
    silent = maximum_filter1d(quiet, 3) & v
    if not (v & ~silent).any():
        return
    c.voiced[silent] = False
    c.f0_hz[silent] = 0.0
    c.bap[silent] = 1.0


def release(c, reading, dt, hz, rate, breath, spread, seed):
    """Modulate the control in place and return a corrected duration curve."""
    v = c.voiced
    db = rms_db(c.log_env)
    pitch = semitones(c, hz)
    level = smooth(db - np.percentile(db[v], 80), 1.3)
    pressure = np.clip(0.12 * level + pitch / 9.0, -1.6, 0.72)
    deep = np.clip(np.log2(210.0 / hz) / 0.98, 0.0, 1.0)
    edge = np.clip((10.0 - distance_transform_edt(v)) / 9.0, 0.0, 1.0)
    beat = (maximum_filter1d(level, 19) - level).clip(0.0, 12.0) / 9.0
    hiss = (np.mean(c.bap[:, 1:3], axis=1) - 0.37).clip(-0.2, 0.49)
    weak = expit((-level - 6.0) / 2.3)
    low = expit((-pitch - 0.92) / 1.24)
    ease = 0.42 * beat + 0.35 * edge + 0.38 * weak + 0.32 * low + 0.52 * hiss
    weight = (0.22 + 0.74 * breath + 0.18 * deep) * smooth(np.clip(ease, 0.05, 1.42), 1.5)
    end, reduced, mute, flow = _phrasing(reading, len(v), rate, breath)
    width = np.ptp(np.percentile(pitch[v], [20, 80]))
    ratio = np.clip(spread / max(0.8, width), 0.78, 1.33)
    accent = smooth(pitch, 3.1) - smooth(pitch, 14.6)
    pitch += 0.39 * (
        (ratio - 1.0) * 0.43 * (pitch - np.median(pitch[v]))
        + 0.26 * accent
        + 0.32 * (pitch - smooth(pitch, 2.71))
        - 0.61 * end
        + 0.23 * pressure
    )
    drop = 0.36 * reduced * weak + 1.32 * end + 0.27 * mute
    lift = (smooth(db, 1.8) - smooth(db, 6.3)).clip(-6.0, 4.0)
    db += 0.16 * (0.19 * lift - drop) * smooth(v.astype(float), 0.96)
    # Common variations of F0, amplitude and glottal shape at low pressure.
    rng = np.random.default_rng(seed + 219)
    fast = smooth(rng.normal(size=len(v)), 0.86)
    slow = smooth(rng.normal(size=len(v)), 1.41)
    pitch += _ROUGHNESS * (0.11 + 0.45 * weight) * (fast + 1.15 * slow)
    db += _ROUGHNESS * (slow * 1.15 + smooth(fast, 1.27) * 0.91) * weight
    c.f0_hz[v] = np.clip(hz * np.exp2(pitch[v] / 12.0), 62.0, 480.0)
    c.jitter_frac[v] += _ROUGHNESS * (0.003 + 0.022 * weight[v])
    c.shimmer_frac[v] += _ROUGHNESS * (0.012 + 0.042 * weight[v])
    c.rd[v] = (c.rd[v] + _ROUGHNESS * (-0.055 * pressure[v] + 0.047 * drop[v])).clip(0.71, 1.79)
    _soften(c, weight, reduced, end, level)
    shape = power(c.log_env)
    c.log_env[:] = at_level(shape, db)
    error = db - predicted_db(c, wide_glottal=True)
    error -= np.median(error[v])
    db += 0.42 * smooth(limit(error, 3.14) * v, 1.51)
    c.log_env[:] = at_level(shape, db)
    return dt * flow
