"""Connected speech for an enrolled voice.

Use two estimates on the same Mandarin clock. The high-resolution path
preserves vocal resonances. The full path also sees stops, weak vowels and
fricatives. Let it govern how energy and voicing change at the joins, while
limiting its influence on the centers of the vowel formants.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth

from ._alignment import Aligned, articulate, neutral_reading, power
from ._contour import at_level, curve, limit, reflow, rms_db, semitones, suffix_timing
from ._expression import _DELIVERY, _targets
from ._path import continuous, trajectory
from ._release import release
from ._speaker_motion import reference_motion, restore
from ._speech_path import Context, Track, _relative, track
from ._spoken_clone import Balance, _RIME, _center, _match_shape, resonance


_BALANCE = Balance(
    query_rime=0.81,
    query_prosody=0.33,
    motion=0.86,
    uncertain=0.36,
    rime=0.86 * 0.85,
    color=0.63,
    protect=0.86,
    shift=0.49,
    level=0.67,
    pitch=0.45,
    melody=0.04,
)
_ACCENT = replace(
    _DELIVERY["lively"],
    hz=238.0,
    form=1.0,
    pace=1.0,
    pause=1.03,
    anchor=0.42,
    intimate=0.36,
    correct=0.0,
)
_PRESENCE = curve(
    [0, 220, 390, 700, 1400, 2850, 4800, 8600, 11300],
    [0.04, 0.05, 0.2, 0.4, 0.41, 0.53, 0.41, 0.08, 0.0],
)


@dataclass(frozen=True)
class Reference:
    """Utterance-independent controls, owned by one in-memory enrollment."""

    context: Context
    shape: np.ndarray
    level: np.ndarray
    pitch: np.ndarray
    frames: np.ndarray
    noise: np.ndarray
    motion: tuple[np.ndarray, ...]
    breath: float
    pitch_range: float

    @classmethod
    def from_profile(cls, profile, hz):
        m = profile.m30
        context = Context.from_profile(profile, hz)
        level = np.asarray(m.lvl_pool, dtype=float)
        pitch = 12.0 * np.log2(np.maximum(m.f0_pool, 55.0) / hz)
        shape = context.shape[m.ti]
        motion = reference_motion(shape, level, m.ti)
        # Voicing density above the recording's noise floor, excluding pauses.
        active = context.level > np.percentile(context.level, 92) - 26.0
        fraction = context.voiced[active].mean()
        breath = float(np.clip((0.824 - fraction) / 0.28, 0.01, 1.0))
        spread = float(np.ptp(np.percentile(pitch, [20, 80])))
        return cls(context, shape, level, pitch, m.ti, profile.bap_d4c_pool, motion, breath, spread)


def _spectral(x, width):
    return smooth(x, width, axis=1, mode="nearest")


def _vowels(a: Aligned, ref: Reference):
    """Keep changes that follow the articulation, suppress stray narrow peaks."""
    env, level, pitch, path = resonance(a, ref.shape, ref.level, ref.pitch, ref.frames, _BALANCE)
    ix = a.frames
    delta, pressure = restore(env, level, ix, ref.motion)
    env = _match_shape(env + delta, ref.shape, 0.47, 0.47 * 0.81)
    offset = env - a.source
    local = offset - _spectral(offset, 4.6)
    env += 0.71 * limit(continuous(local, ix, 1.5) - local, 0.75)
    detail = 0.51 * (env - _spectral(env, 10.0)) + 0.49 * (_spectral(env, 3.0) - _spectral(env, 12.6))
    env += 0.73 * _PRESENCE * limit(detail, 0.86)
    level += 0.56 * pressure
    spread = np.clip(ref.level.std() / (0.001 + level.std()), 0.8, 1.33)
    level += 0.37 * limit((a.color_level - level) * a.trust, 6.8) + 0.56 * _center(level) * (
        spread - 1.0
    )
    pitch += 0.23 * a.trust * limit(a.color_pitch - pitch, 4.1)
    ratio = np.clip(ref.pitch.std() / (0.001 + pitch.std()), 0.77, 1.27)
    pitch += 0.79 * ((ratio - 1.0) * _center(pitch) + 0.51 * (continuous(pitch, ix, 2.4) - pitch))
    c = a.control
    c.bap[ix] += 0.55 * (ref.noise[path] - c.bap[ix])
    c.log_env[ix] = at_level(env, level)
    return pitch


def _blend(c, ref, t: Track):
    """Combine the paths in log magnitude. Never move a pause or copy phase."""
    v = c.voiced
    shape = power(c.log_env)
    guide = power(t.base + 0.35 * (shape - t.base))
    target = power(trajectory(t.shape, guide, 0.61 * t.velocity, 0.134 * t.acceleration))
    delta = target - guide
    color = power(guide + 0.32 * delta + 0.65 * (1.0 - 0.32) * smooth(delta, 3.6, axis=0))
    color[v] = _match_shape(color[v], ref.shape, 0.58, 0.58 * 0.72)
    weight = np.where(v, 0.34 * (0.35 + 0.65 * t.confidence), 0.52 * (1.0 - 0.65 * t.confidence))
    protection = 1.0 - 0.78 * _RIME * smooth(v.astype(float), 1.27)[:, None]
    offset = color - shape
    change = (weight * t.active)[:, None] * protection * (0.76 * limit(offset, 2.82) + 0.24 * offset)
    shape += change
    shape[v] += 0.42 * limit(change[v] - _spectral(change[v], 6.1), 0.86)
    return shape


def _connect(a: Aligned, t: Track, ref: Reference, hz, accent, stress):
    pitch = _vowels(a, ref)
    c = a.control
    v = c.voiced
    shape = _blend(c, ref, t)
    level = rms_db(c.log_env)
    level[~v & t.active] -= 0.94
    base = _relative(level, v)
    alt = trajectory(t.level, base, 1.63 * t.velocity, 0.62 * t.acceleration)
    level += np.where(v, 0.45, 0.52) * limit(alt - base, 6.72) * t.active
    contour = np.interp(np.arange(len(v)), a.frames, pitch)
    goal = t.pitch - np.median(t.pitch[v]) + np.median(pitch)
    alt = trajectory(goal, contour, 3.46 * t.velocity, 1.27 * t.acceleration)
    contour += 0.16 * t.confidence * limit(alt - contour, 4.46)
    contour += 0.27 * (accent - np.median(accent[v])) * np.clip(a.pitch.std() / 2.55, 0.62, 1.23)
    level += 0.27 * (stress - np.median(stress[v]))
    c.f0_hz[v] = np.clip(hz * np.exp2(contour[v] / 12.0), 62.0, 480.0)
    c.log_env[:] = at_level(shape, level)
    c.bap[v] += 0.87 * (t.noise[v] - c.bap[v])
    weak = smooth((1.0 - t.confidence) * np.clip((-base - 2.2) / 7.8, 0.0, 1.0), 1.63)
    c.bap[v] += 0.74 * weak[v, None] * (0.98 - c.bap[v])
    np.clip(c.bap, 0.005, 1.0, out=c.bap)
    return c


def convert(reading, colored, spans, hz, profile, stretch, *, sig, seed):
    """Return connected speech controls or an explicit R4 fallback reason."""
    if len(profile.m30.ti) < 26:
        return None, "sparse_enrollment"
    if not reading.control.voiced.any():
        return None, "incompatible_articulation"
    native = neutral_reading(reading)
    a = articulate(reading, colored, spans, hz, stretch, native=native)
    if a is None or len(a.frames) < 4:
        return None, "incompatible_articulation"
    ref = profile.connected
    t = track(a, ref.context, hz)
    stressed, steps = _targets(reading, native.copy(), _ACCENT)
    accent = semitones(stressed) - semitones(native)
    stress = rms_db(stressed.log_env) - rms_db(native.log_env)
    c = _connect(a, t, ref, hz, accent, stress)
    dt = (1.0 + 0.78 * (a.duration - 1.0)) * (1.0 + 0.27 * (steps - 1.0))
    dt = release(c, reading, dt, hz, sig["syl_rate"], ref.breath, ref.pitch_range, seed)
    return reflow(c, suffix_timing(reading, dt)), None
