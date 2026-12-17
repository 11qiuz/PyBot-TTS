"""An opt-in conversational register for the Mandarin TRAIN reader."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.special import expit

from pybot_singer.performance.source import predicted_db

from ._alignment import power
from ._breathing import airflow, phrases
from ._contour import DB, at_level, curve, limit, reflow, rms_db, semitones, shape_voice, suffix_timing
from ._expression import Delivery, _targets
from ._path import continuous
from ._speech_detail import gestures, smooth

_VOICE = Delivery(
    hz=199.0,
    form=0.957,
    pace=1.0,
    spread=1.0,
    anchor=0.21,
    tail=0.91,
    timing=1.14,
    mark=1.03,
    intimate=0.93,
    correct=0.0,
    decl=0.98,
    lift=1.1,
    response=1.0,
    pause=1.07,
    lead=1.02,
)
_MOTION = curve(
    [0, 200, 380, 720, 1500, 3500, 6900, 9600, 12000],
    [0.04, 0.15, 0.41, 0.63, 0.77, 0.97, 1.0, 0.67, 0.37],
)
_FOCUS = curve(
    [0, 200, 520, 1100, 1900, 3550, 8100, 12000],
    [0.06, 0.14, 0.24, 0.22, 0.26, 0.18, 0.09, 0.03],
)
_SHADE = DB * curve(
    [0, 210, 380, 910, 1700, 3500, 5200, 8200, 11000],
    [0.0, 0.68, 0.61, 0.18, -0.22, -0.51, -0.86, -1.35, -1.94],
)


def _beats(u):
    """Shorten preparatory glides. Let a new foot restart after a dip in energy."""
    shape = np.zeros((len(u.control.voiced), 5))
    for start, stop in phrases(u):
        count = stop - start + 1
        left = u.spans[start][0]
        end = u.spans[stop][2]
        for i in range(start, stop + 1):
            word = u.units[i]
            a, m, b = u.spans[i]
            final = i == stop
            t = np.clip((np.arange(a, b) + 0.5 - m) / max(b - m, 1), 0.0, 1.0)
            if word["tone"] == 5:
                weak = 1.0
            elif word["is_func_word"]:
                weak = 0.58
            else:
                weak = 0.31 if word["hanzi"] in "我你他她它有是要在这那都也还" else 0.0
            stress = np.clip(word["prominence"][0] - 0.6 * weak, -1.0, 0.96)
            if count < 3:
                weak *= 0.4
                stress *= 0.4
            reduce = weak * (0.29 if final else 0.74 if i == start else 1.0)
            weight = 0.42 + 0.58 * np.sin(np.pi * t)
            shape[a:b, 0] += weight * (0.56 * stress - 0.41 * reduce)
            shape[a:b, 1] += weight * (0.71 * stress - 0.91 * reduce)
            shape[a:b, 2] += (0.42 + 0.58 * (t > 0)) * (
                0.089 * stress
                - 0.113 * reduce
                - 0.039 * (not word["is_word_final"])
                + 0.043 * (i == start)
            )
            shape[a:b, 3] += weak * (0.38 + 0.31 * t)
            if final:
                shape[a:b, 4] += t**1.62
            if (
                count > 5
                and i > start
                and i < stop - 1
                and word["is_word_final"]
                and not word["is_func_word"]
                and b - left >= 83
                and end - b >= 55
                and (word["prosodic_break"] >= 2 or b - left > 158)
            ):
                x = np.arange(-38, 43)
                dip = np.exp(-(((x + 4) / 11.0) ** 2))
                rise = np.exp(-(((x - 23) / 19.0) ** 2))
                shape[b + x, 0] += 1.04 * rise - 0.83 * dip
                shape[b + x, 1] += 0.92 * rise - 1.61 * dip
                shape[b + x, 2] += 0.23 * dip - 0.09 * rise
                shape[b + x, 3] += 0.34 * dip
                left = b
    return smooth(shape, 2.8).T


def _texture(c):
    """Keep local vowel motion after retiming, separately within voiced islands."""
    idx = np.flatnonzero(c.voiced)
    if not len(idx):
        return
    env = power(c.log_env[idx])
    level = rms_db(c.log_env[idx])
    fast = continuous(env, idx, 1.42)
    change = env - fast + 0.26 * (fast - continuous(env, idx, 4.54))
    env += 0.94 * _MOTION * limit(change, 1.21)
    env += _FOCUS * limit(env - gaussian_filter1d(env, 8.4, axis=1), 1.0)
    level += limit(0.51 * (level - continuous(level, idx, 1.41)), 2.98)
    c.log_env[idx] = at_level(env + 0.93 * _SHADE, level)
    err = level - predicted_db(c, wide_glottal=True)[idx]
    error = continuous(limit(err - np.median(err), 4.0), idx, 1.34)
    c.log_env[idx] += 0.48 * DB * error[:, None]


def casual_controls(events, u, rate, seed):
    p = _VOICE
    base = shape_voice(u, hz=p.hz, form=p.form, depth=p.intimate, focus=1.0, release=0.86)
    v = base.voiced
    if not v.any():
        return base
    detail = gestures(events, u, rate)
    c, dt = _targets(u, base.copy(), p)
    accent, gain, timing, light, tail = _beats(u)
    pitch = 0.09 * semitones(base, p.hz) + 0.91 * semitones(c, p.hz) + 0.38 * accent
    level = 0.09 * rms_db(base.log_env) + 0.91 * rms_db(c.log_env) + 0.42 * gain
    orig = rms_db(u.control.log_env)

    slow = smooth(pitch, 10.5)
    pitch += 0.45 * (smooth(pitch, 2.66) - slow) + 0.21 * (slow - smooth(pitch, 28.0))
    pitch += 0.95 * detail.bend
    pressure = smooth(((orig - np.percentile(orig[v], 78)) / 11).clip(-1.28, 0.54) + pitch / 14, 1.23)
    edge = np.clip((8.0 - distance_transform_edt(v)) / 8.0, 0.0, 1.0)
    weak = smooth(
        (
            0.17
            + 0.43 * expit(-pitch - 1.0)
            + 0.31 * np.clip(-pressure, 0, 1)
            + 0.32 * light
            + 0.21 * tail
        )
        * (0.74 + 0.26 * edge),
        1.46,
    )
    rng = np.random.default_rng(seed + 137)
    drift = smooth(rng.normal(size=len(v)), 1.11)
    pitch += 0.14 * limit(pitch - smooth(pitch, 2.18), 0.88)
    pitch += weak * (0.17 * drift + 0.21 * smooth(rng.normal(size=len(v)), 2.04))

    live = orig > np.percentile(orig[v], 91.0) - 34.0
    restore = smooth(limit(detail.energy - orig, 5.35) * live, 1.16)
    # Preserve short attacks while avoiding a separate gain swell on each word.
    level += live * (
        0.43 * limit(smooth(level, 32) - smooth(level, 12.7), 4.74)
        + 0.21 * limit(smooth(level, 64) - smooth(level, 31), 4.32)
        + 0.39 * limit(orig - smooth(orig, 1.61), 4.08)
    )
    level += 0.41 * restore + 0.37 * drift * weak * v
    c.f0_hz[v] = np.clip(p.hz * np.exp2(pitch[v] / 12.0), 61.0, 480.0)
    ap = c.bap[v] + 0.39 * (detail.noise[v] - c.bap[v])
    release = smooth(detail.breath * v * expit(-3.0 * (pressure + 0.29)), 1.38)
    amount = 0.59 * release + 0.12 * weak * light + 0.19 * tail
    c.bap[v] = np.clip(ap + amount[v, None] * (0.985 - ap), 0.005, 0.984)
    c.shimmer_frac[v] += 0.017 * weak[v]
    c.jitter_frac[v] += 0.0052 * weak[v]
    c.rd[v] = np.clip(c.rd[v] - 0.188 - 0.086 * pressure[v], 0.71, 1.71)
    c.log_env[:] = at_level(c.log_env, level)
    dt = (1 + 0.47 * (dt - 1)) * (1 + 0.27 * smooth(detail.duration - 1, 3.5))
    dt *= (1.0 + 0.42 * timing) / 1.035
    airflow(u, c, p.form, seed, intake=-43.0, release=0.62, opening=0.74)
    c = reflow(c, suffix_timing(u, dt).clip(0.31, 1.9))
    _texture(c)
    return c
