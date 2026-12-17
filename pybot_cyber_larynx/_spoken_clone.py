"""R5 speech conversion. The prosody and articulation clock stays with the text.

An R4 conversion locates the speaker's resonances. Incoming and outgoing
phonetic motion come from the TRAIN reading. The final search and banded
solve use only the enrollment's spectral, energy, pitch and noise controls.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth

from ._alignment import Aligned, articulate, ltas, power
from ._contour import at_level, curve, limit, reflow, suffix_timing
from ._path import continuous, select_path, trajectory

# Relative influence of a clean articulation on central vowel resonances.
_RIME = curve(
    [0, 195, 330, 460, 700, 1500, 2100, 2820, 3590, 4800, 6600, 8750, 12000],
    [0.10, 0.15, 0.35, 0.62, 0.84, 0.93, 0.86, 0.68, 0.38, 0.11, 0.06, 0.02, 0.0],
)
_MOTION = curve(
    [0, 220, 500, 1000, 2100, 2800, 3750, 6200, 8900, 12000],
    [0.33, 0.42, 0.80, 0.87, 0.80, 0.65, 0.48, 0.33, 0.21, 0.2],
)


def _center(x):
    return x - np.median(x)


def _match_shape(x, reference, shift=0.71, spread=0.56):
    a = power(x)
    b = power(reference)
    scale = smooth((b.std(0) / (0.006 + a.std(0))).clip(0.86, 1.36), 2.35)
    x = x + spread * (a - a.mean(0)) * (scale - 1.0)
    return x + shift * smooth(ltas(b) - ltas(power(x)), 2.0).clip(-0.88, 0.88)


@dataclass(frozen=True)
class Balance:
    """How far to follow the reference at each stage of the voiced path."""

    query_rime: float = 0.44
    query_prosody: float = 0.61
    motion: float = 0.56
    uncertain: float = 0.10
    rime: float = 0.43
    color: float = 0.69
    protect: float = 0.59
    shift: float = 0.71
    level: float = 0.46
    pitch: float = 0.61
    melody: float = 0.08


def resonance(a: Aligned, ref, level, st, times, balance=Balance()):
    """Project voiced resonances without changing the articulation clock."""
    trust = a.trust[:, None]
    source = a.source
    target = source + (0.37 + 0.63 * trust) * (a.target - source)
    offset = target - source
    # Rapid changes of the articulators should survive slowly varying timbre.
    correction = _MOTION * limit(continuous(offset, a.frames, 4.8) - offset, 2.3)
    query = target + balance.query_rime * _RIME * (source - target) + 0.42 * correction
    diff = a.color_level - a.level
    delta = a.color_pitch - a.pitch
    path, d1, d2 = select_path(
        query,
        a.level + balance.query_prosody * diff,
        a.pitch + balance.query_prosody * delta,
        a.frames,
        ref,
        level,
        st,
        times,
    )

    base = target + balance.motion * correction
    base += balance.uncertain * (1.0 - trust) * (source - base)
    base += balance.rime * _RIME * limit(source - base, 2.3)
    prior = base + 0.68 * _RIME * (source - base)
    dest = trajectory(ref[path], prior, 1.97 * d1, 0.31 * d2)
    shape = _match_shape(
        base + balance.color * (1.0 - balance.protect * _RIME) * (dest - base), a.target, balance.shift
    )

    lv = a.level + balance.level * a.trust * limit(diff, 8.5)
    pressure = trajectory(_center(level[path]) + np.median(lv), lv, 2.0 * d1, 0.56 * d2)
    lv += 0.41 * limit(pressure - lv, 6.8)
    f = a.pitch + balance.pitch * a.trust * limit(delta, 5.7)
    guide = trajectory(_center(st[path]), f, 4.4 * d1, 2.1 * d2)
    f += balance.melody * limit(guide - f, 3.9)
    return shape, lv, f, path


def _color(a: Aligned, ref, level, st, noise, times, hz):
    shape, lv, f, path = resonance(a, ref, level, st, times)
    c = a.control
    i = a.frames
    c.log_env[i] = at_level(shape, lv)
    c.bap[i] = np.clip(c.bap[i] + 0.55 * (noise[path] - c.bap[i]), 0.004, 0.92)
    c.f0_hz[i] = np.clip(hz * np.exp2(f / 12.0), 62.0, 480.0)
    return c


def convert(reading, colored, spans, hz, profile, stretch):
    """Return controls and a reason on an explicit fallback to R4."""
    m = profile.m30
    if len(m.ti) < 26:
        return None, "sparse_enrollment"
    aligned = articulate(reading, colored, spans, hz, stretch)
    if aligned is None or len(aligned.frames) < 4:
        return None, "incompatible_articulation"
    env = power(np.asarray(profile.env_513_raw, dtype=np.float64))
    level = np.asarray(m.lvl_pool, dtype=np.float64)
    pitch = 12 * np.log2(np.maximum(m.f0_pool, 55.0) / hz)
    c = _color(aligned, env, level, pitch, profile.bap_d4c_pool, m.ti, hz)
    dt = suffix_timing(reading, 1.0 + 0.78 * (aligned.duration - 1.0))
    return reflow(c, dt), None
