"""Bring enrollment-colored speech and the TRAIN articulation onto one clock.

Durations and voicing come from the new reading. Each onset and rime has
its own time map, so a long vowel cannot move a consonant. Only acoustic
controls are interpolated. There is no resampling of recorded speech.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth

from tools.naturalness.zh_p9_trajectory_match import DB, FREQ, rms_db
from ._contour import at_level, limit, semitones, shape_voice, warp
from ._cycles import _sample
from ._path import standard
from .core import LarynxControl


def power(x):
    """Log spectral shape, normalized to unit mean-square power."""
    return x - DB * rms_db(x)[:, None]


def ltas(x):
    return 0.5 * np.log(np.maximum(1.0e-10, np.mean(np.exp(2.0 * x), axis=0)))


def _axis(hz):
    ratio = np.clip(hz / 241.0, 0.39, 1.25)
    form = np.clip(ratio**0.24, 0.796, 1.065)
    src = np.array([0, 220, 550, 910, 1800, 3010, 4750, 6700, 9100, 12000.0])
    dest = src * [
        1.0,
        ratio,
        0.76 * form + 0.24 * ratio,
        form,
        form,
        form,
        0.23 + 0.77 * form,
        0.47 + 0.53 * form,
        0.74 + 0.26 * form,
        1.0,
    ]
    return np.interp(FREQ, dest, src)


def _phase(db):
    # A soft time coordinate that assigns a little more space to louder frames.
    density = 0.55 + 0.45 * np.exp(np.clip((db - np.percentile(db, 80)) * 0.116, -3, 0.39))
    return (np.cumsum(density) - density * 0.5) / density.sum()


def _align(c, spans, colored, other_spans, stretch):
    lv = rms_db(c.log_env)
    other = rms_db(colored.log_env)
    t = np.full(len(lv), np.nan)
    pace = np.ones(len(t))
    vowel = np.ones(len(t))
    vf = smooth(c.voiced.astype(float), 1.36)
    for (a, s, b), (left, r, h) in zip(spans, other_spans, strict=True):
        for start, stop, j, k in ((a, s, left, r), (s, b, r, h)):
            if start >= stop or j >= k:
                continue
            t[start:stop] = np.interp(_phase(lv[start:stop]), _phase(other[j:k]), np.arange(j, k))
        ratio = np.clip((h - left) / max(b - a, 1), 0.67, 1.45)
        pace[a:b] = 1.0 + 0.37 * (ratio - 1.0) * (0.36 + 0.64 * vf[a:b])
        vowel[a:b] = 1.0 + (stretch - 1.0) * (0.23 + 0.77 * vf[a:b])
    inside = np.isfinite(t)
    valid = np.flatnonzero(inside)
    if not len(valid):
        return None
    t = np.interp(np.arange(len(t)), valid, t[valid])
    # Interpolate voiced controls only on voiced frames. Reduce their influence
    # if mapping from a different articulation skipped over a glottal boundary.
    v = _sample(colored.voiced.astype(float), t)
    known = np.flatnonzero(colored.voiced)
    pos = np.interp(t, known, np.arange(len(known)))
    j = np.searchsorted(known, t)
    distance = np.minimum(
        abs(t - known[j.clip(0, len(known) - 1)]), abs(t - known[(j - 1).clip(0, len(known) - 1)])
    )
    confidence = (0.52 + 0.48 * v) * np.exp(-0.14 * np.maximum(distance - 1.0, 0))
    trust = inside * np.where(c.voiced, confidence, 1.0 - v * 0.86)
    duration = smooth(pace, 4.0) * smooth(vowel, 1.35)
    return t, pos, known, smooth(trust, 0.95).clip(0, 1), duration


def _condition(source, target, src_level, src_pitch, tgt_level, tgt_pitch):
    """Fit the pressure and pitch effects separately from phone variation."""

    def residual(env, level, pitch):
        x = np.column_stack([standard(level), standard(pitch)])
        mu = env.mean(0)
        centered = env - mu
        beta = np.linalg.solve(x.T @ x + np.eye(2) * 0.047 * len(x), x.T @ centered)
        return mu, centered - x @ beta, x, beta

    _, src, x, src_beta = residual(source, src_level, src_pitch)
    mu, dst, _, dst_beta = residual(target, tgt_level, tgt_pitch)
    scale = smooth(((dst.std(0) + 0.001) / (0.009 + src.std(0))).clip(0.65, 1.55), 2.0)
    return power(src * (0.32 + 0.68 * scale) + mu + x @ (0.23 * src_beta + 0.77 * dst_beta))


@dataclass
class Aligned:
    control: LarynxControl
    duration: np.ndarray
    # The remaining vectors contain voiced frames only.
    frames: np.ndarray
    trust: np.ndarray
    source: np.ndarray
    target: np.ndarray
    pitch: np.ndarray
    color_pitch: np.ndarray
    level: np.ndarray
    color_level: np.ndarray


def neutral_reading(reading):
    return shape_voice(reading, hz=238.0, form=1.0, depth=0.52, focus=1.0, release=0.9)


def articulate(reading, colored, spans, hz, stretch, *, native=None):
    """Coordinate two Mandarin plans, or signal a structurally incompatible pair."""
    if (
        not len(spans)
        or len(reading.spans) != len(spans)
        or not colored.voiced.any()
        or not reading.control.voiced.any()
    ):
        return None
    c = neutral_reading(reading) if native is None else native.copy()
    alignment = _align(c, reading.spans, colored, spans, stretch)
    if alignment is None:
        return None
    t, pos, known, trust, dt = alignment
    v = c.voiced
    lv = rms_db(c.log_env)
    other = rms_db(colored.log_env)
    axis = _axis(hz)
    mix = smooth(v.astype(float), 1.1)[:, None]
    base = power(mix * warp(c.log_env, axis) + (1.0 - mix) * warp(c.log_env, 0.52 * axis + 0.48 * FREQ))
    f = semitones(c)[v]
    ft = semitones(colored, hz)[known]
    spread = np.ptp(np.percentile(ft, [16, 84])) / max(np.ptp(np.percentile(f, [16, 84])), 2.0)
    pitch = (f - np.median(f)) * np.clip(spread, 0.54, 1.14)
    color_pitch = _sample(ft, pos[v])
    color_level = _sample(other[known], pos[v])
    energy = (other[known].std() + 0.001) / (lv[v].std() + 0.001)
    level = np.median(other[known]) + np.clip(energy, 0.78, 1.16) * (lv[v] - np.median(lv[v]))
    target = power(_sample(power(colored.log_env[known]), pos[v]))
    source = _condition(base[v], target, lv[v], f, color_level, color_pitch)
    c.log_env[v] = at_level(source, level)
    c.f0_hz[v] = np.clip(hz * np.exp2(pitch / 12.0), 63.0, 484.0)
    c.bap[v] = _sample(colored.bap[known], pos[v])
    c.rd[v] = _sample(colored.rd[known], pos[v])

    # Consonants use the full clock, even when the closest voiced frame is distant.
    unvoiced = ~v
    colored_env = power(_sample(power(colored.log_env), t))
    active = unvoiced & (lv > np.percentile(lv, 90) - 28.0)
    reliable = active & (trust > 0.65)
    if reliable.sum() > 10:
        shift = smooth(ltas(colored_env[reliable]) - ltas(base[reliable]), 12.0)
        base[unvoiced] += 0.63 * shift.clip(-0.9, 0.86)
    c.log_env[unvoiced] = at_level(base[unvoiced], lv[unvoiced])
    if active.any():
        w = 0.58 * trust[active]
        start = power(c.log_env[active])
        goal = _sample(other, t[active])
        c.log_env[active] = at_level(
            start + w[:, None] * limit(colored_env[active] - start, 2.3),
            lv[active] + w * limit(goal - lv[active], 8.8),
        )
    return Aligned(
        c,
        dt,
        np.flatnonzero(v),
        trust[v],
        power(source),
        power(target),
        pitch,
        color_pitch,
        level,
        color_level,
    )
