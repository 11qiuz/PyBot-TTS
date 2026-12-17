"""A continuous articulatory context for the optional R5.1 voice converter.

The enrollment contains pitch, energy, six noise measures and a compressed
log spectrum per frame. A separate high-resolution spectrum is available on
voiced frames. Neither the search nor its result contains a waveform or phase.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, sqrt

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth

from tools.naturalness.zh_p9_trajectory_match import FREQ, interp

from ._alignment import power
from ._contour import limit, rms_db, semitones
from ._spoken_clone import _RIME

_MEL = 680 * np.expm1(np.linspace(np.log1p(85 / 680), np.log1p(10300 / 680), 64))
_PLACE = np.interp(
    _MEL,
    [0, 120, 260, 420, 640, 1100, 1600, 2230, 2750, 3500, 4900, 7800, 9950],
    [0.09, 0.17, 0.58, 1.12, 1.33, 1.42, 1.36, 1.21, 1.0, 0.81, 0.68, 0.61, 0.42],
)


def bands(x):
    return interp(x, FREQ, _MEL).astype(float)


def expand(x):
    return interp(x, _MEL, FREQ).astype(float)


def _relative(level, voiced):
    return level - np.percentile(level[voiced], 76.0)


def _landmarks(shape, level, pitch, voiced):
    x = bands(shape)
    features = x - 0.63 * smooth(x, 7.0, axis=1)
    active = features[level > -26.0]
    peaks = (features - active.mean(0)) / (0.44 + 0.53 * active.std(0))
    fine = x - smooth(x, 4.0, axis=1)
    gate = smooth(voiced.astype(float), 1.35)
    force = np.maximum(level / 6.6, -5.5)
    height = gate * np.clip(pitch / 3.0, -2.6, 2.6)
    base = np.column_stack([peaks * _PLACE, 0.43 * fine, 3.15 * force, 2.64 * height, 5.5 * gate])
    wide = smooth(base[:, ::2], 2.86, axis=0)
    local = smooth(base, 1.21, axis=0)
    slope = smooth(base[:, ::2], 2.6, order=1, axis=0)
    return np.column_stack([0.72 * base, 0.52 * local, 0.69 * wide, 2.2 * slope]).astype(np.float32)


def _decode(query, keys, active, penalty=3.6, *, memory=12 << 20):
    """Minimum-cost timing path with free restarts at silence.

    Advancing one frame is free. Staying or advancing twice costs 0.24.
    An arbitrary jump has a fixed cost, so only the previous minimum is
    needed. Store the four possible actions as bytes. For long utterances
    keep costs at checkpoints and recompute each traceback block once.
    """
    n, m = len(query), len(keys)
    if not n or not m or len(active) != n:
        raise ValueError("Expected nonempty queries, keys and a matching activity mask")
    span = min(n, max(ceil(sqrt(4 * n)), memory // m))
    back = np.empty((span, m), np.uint8)
    best = np.empty(n, np.intp)
    scale = (keys * keys).sum(1)
    width = max(1, min(128, (4 << 20) // m))

    def forward(start, stop, previous, trace):
        for lo in range(start, stop, width):
            hi = min(lo + width, stop)
            cost = scale - 2.0 * query[lo:hi] @ keys.T
            cost -= cost.min(1, keepdims=True)
            for i, loss in enumerate(cost / 32.0, lo):
                if i and active[i] and active[i - 1]:
                    walk = np.roll(previous, 1)
                    walk[0] = np.inf
                    skip = np.roll(walk, 1) + 0.24
                    skip[0] = np.inf
                    local = np.minimum(np.minimum(walk, skip), previous + 0.24)
                    if trace:
                        back[i - start] = np.where(
                            local > penalty, 3, np.where(local == walk, 1, np.where(local == skip, 2, 0))
                        )
                    loss = loss + np.minimum(local, penalty)
                elif trace:
                    back[i - start].fill(3)
                best[i] = loss.argmin()
                previous = loss - loss[best[i]]
        return previous

    checkpoints = []
    previous = None
    for start in range(0, n, span):
        checkpoints.append(previous)
        previous = forward(start, min(n, start + span), previous, span == n)
    path = np.empty(n, np.intp)
    path[-1] = best[-1]
    for j in reversed(range(len(checkpoints))):
        start, stop = j * span, min(n, (j + 1) * span)
        if span != n:
            forward(start, stop, checkpoints[j], True)
        for i in range(stop - 1, max(0, start - 1), -1):
            action = int(back[i - start, path[i]])
            path[i - 1] = best[i - 1] if action == 3 else path[i] - action
    return path


@dataclass(frozen=True)
class Context:
    shape: np.ndarray
    pitch: np.ndarray
    level: np.ndarray
    noise: np.ndarray
    voiced: np.ndarray
    keys: np.ndarray

    @classmethod
    def from_profile(cls, profile, hz):
        from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env

        frames = np.asarray(profile.voice.handle["base_h"]["enrollment"].frames, dtype=float)
        voiced = frames[:, 0] > 55.0
        selected = profile.m30.ti
        level = _relative(frames[:, 1], voiced)
        shape = power(mel_dct_to_log_env(frames[:, 8:]))
        shape[selected] = power(np.asarray(profile.env_513_raw, dtype=float))
        noise = frames[:, 2:8].copy()
        noise[selected] = profile.bap_d4c_pool
        pitch = np.interp(
            np.arange(len(frames)), np.flatnonzero(voiced), 12.0 * np.log2(frames[voiced, 0] / hz)
        )
        keys = _landmarks(shape, level, pitch, voiced)
        return cls(shape, pitch, level, noise, voiced, keys)


@dataclass(frozen=True)
class Track:
    base: np.ndarray
    shape: np.ndarray
    pitch: np.ndarray
    level: np.ndarray
    noise: np.ndarray
    confidence: np.ndarray
    active: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray


def track(aligned, context, hz):
    """Follow changes of voicing across consonants on the new reading's clock."""
    a = aligned
    c = a.control
    v = c.voiced
    gate = smooth(v.astype(float), 1.3)
    base = power(c.log_env)
    weight = 0.62 * (1.0 - gate[v, None] * _RIME * 0.71) * a.trust[:, None]
    base[v] = power(a.source + weight * limit(a.target - a.source, 2.58))
    level = rms_db(c.log_env)
    level[v] = a.level + 0.51 * a.trust * limit(a.color_level - a.level, 9.8)
    pitch = semitones(c, hz)
    pitch[v] = a.pitch + 0.37 * a.trust * limit(a.color_pitch - a.pitch, 4.7)
    level = _relative(level, v)
    active = level > -30.0
    path = _decode(_landmarks(base, level, pitch, v), context.keys, active)
    step = np.diff(path)
    jump = (step < 0) | (step > 2)
    cut = ~(active[1:] & active[:-1])
    velocity = np.where(cut, 0.0, 1.0 + 7.0 * jump)
    acceleration = np.where(cut[1:] | cut[:-1], 0.0, 1.0 + 6.0 * (jump[1:] | jump[:-1]))
    return Track(
        base,
        context.shape[path],
        context.pitch[path],
        context.level[path],
        smooth(context.noise[path], 0.83, axis=0),
        smooth(context.voiced[path].astype(float), 1.38),
        active,
        velocity,
        acceleration,
    )
