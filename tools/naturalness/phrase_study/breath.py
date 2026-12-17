"""Independent air, voiced and mixed events for a clocked actor.

The calibration extracts only pooled spectral shapes and a median register
from the same *text generator* as speech. Every event is emitted afresh
with the W61 LF, aspiration and vocal-tract pole model.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import SR, HOP, DB
from ..c0_dynamics import excitation as exc
from ..harmonic_study import performance as pf
from ..source_study import local_engine, room, event_noise

CARRIER = "阿姨和妈妈饿了吗？你慢慢呼吸，试着说话。"
# Default, minimum and maximum durations, and 40 ms peak RMS relative to
# the speech calibration. Each event has a separate random address.
SPEC = {
    "breath": (265, 95, 755, -17.0),
    "refill": (325, 145, 860, -15.5),
    "gasp": (210, 90, 695, -11.2),
    "catch": (270, 135, 680, -10.5),
    "sob": (770, 430, 1790, -9.8),
    "whimper": (1350, 690, 3150, -10.6),
    "sigh": (725, 345, 1850, -10.5),
    "exhale": (395, 145, 1090, -16.0),
    "pant": (410, 210, 1180, -11.2),
    "laugh": (970, 575, 2580, -5.7),
    "chuckle": (455, 245, 1230, -9.2),
}


@dataclass(frozen=True)
class Cue:
    kind: str
    ms: int
    strength: float = 1.0

    def __post_init__(self):
        if self.kind not in SPEC:
            raise ValueError("未知发声事件")
        _, lo, hi, _ = SPEC[self.kind]
        if type(self.ms) is not int or self.ms % 5 or not lo <= self.ms <= hi:
            raise ValueError(f"该事件时长应为 {lo} 至 {hi} 毫秒内的 5 毫秒倍数")
        if not 0.0 <= self.strength <= 1.5:
            raise ValueError("发声事件强度应为 0 至 1.5")


def calibration(a):
    """Pool several generated vowels and onsets into one tract description."""
    from exp_20_pybot_larynx.expressive.acting import events as ev

    if "".join(w["hanzi"] for w in a.words) != CARRIER.translate(str.maketrans("", "", "？，。")):
        raise ValueError("Calibration requires the neutral carrier")
    c = a.plan.control
    env = ev._normalize(c.log_env)

    def slice_at(i, onset):
        lo, split, end = a.stage.t[i]
        u, w = (lo, split) if onset else (split, end)
        if w - u < 2:
            raise ValueError("Carrier too short")
        p = np.linspace(0.12, 0.88, 11) * (w - u - 1) + u
        return pf.interp(env, p)

    def curve(words, onset=False):
        rows = [slice_at(i, onset) for i in words]
        return np.median(rows, axis=0)

    def shape(k, onset=False):
        return np.median(curve(k, onset)[2:-2], axis=0)

    open_path = curve([0, 3, 4, 7])
    ah = np.median(open_path[2:-2], axis=0)
    eh = shape([2, 5, 6, 14])
    ee = shape([1, 8, 12])
    round_mouth = shape([11, 15])
    hum = shape([3, 4, 7, 9, 10], True)
    relaxed = 0.45 * eh + 0.28 * ah + 0.27 * round_mouth
    closed = 0.43 * hum + 0.27 * ee + 0.30 * relaxed
    turbulence = gaussian_filter1d(0.52 * shape([2, 11, 16], True) + 0.48 * relaxed, 5.0)
    friction = gaussian_filter1d(shape([12, 13, 15], True), 3.0)
    shape_path = np.clip(open_path - ah, -7.5 * DB, 7.5 * DB)
    pitch = float(np.median(c.f0_hz[c.voiced]))
    return ev.Resonances(
        pitch,
        relaxed,
        0.85 * ah + 0.15 * relaxed,
        0.42 * ee + 0.43 * ah + 0.15 * eh,
        closed,
        turbulence,
        shape_path,
        hum,
        friction,
    )


def address(seed, after, k, kind):
    return int(
        np.random.SeedSequence([seed, 6801, after, k, tuple(SPEC).index(kind)]).generate_state(1)[
            0
        ]
    )


def control(voice, cue, seed):
    from exp_20_pybot_larynx.expressive.acting import events as ev

    c = ev.event_control(cue.kind, voice, seed=seed, intensity=cue.strength, duration_ms=cue.ms)
    if len(c.voiced) * HOP != cue.ms * 24 or c.n_samples != cue.ms * 24:
        raise ValueError("Event time mismatch")
    return c


def sound(src):
    c = src.control
    count = len(c.voiced)
    item = pf.Reading(src, np.asarray([[0, 0, count]], int), np.arange(count, dtype=float))
    if c.voiced.any() and np.any(src.magnitude_h):
        z = local_engine.build(item, item, "both")
        y = room.before_room(z)
    else:
        cells = event_noise.Cells.make(item, item)
        gate = np.ones(count * HOP)
        y = event_noise.aspiration(src, gate, cells)[: c.n_samples]
        if src.cfg.f0_adaptive_hpf:
            y = room.high(y, src.highpass, 4)
    if src.cfg.room_air_hpf_hz > 0:
        y = room.high(y, src.cfg.room_air_hpf_hz, 2)
    return y


def emit(voice, cue, seed, rms):
    if cue.strength == 0.0:
        return np.zeros(cue.ms * 24)
    c = control(voice, cue, seed)
    return scale(sound(exc.prepare(c, seed)), cue, rms)


def scale(y, cue, rms):
    n = len(y)
    edge = min(n // 4, round(0.010 * SR))
    fade = np.sin(np.linspace(0.0, np.pi / 2, edge)) ** 2
    y[:edge] *= fade
    y[-edge:] *= fade[::-1]
    y[-1] = y[0] = 0.0
    level = np.mean(y.reshape(-1, HOP) ** 2, axis=1)
    maximum = float(np.sqrt(np.max(np.convolve(level, np.ones(8) / 8, mode="valid"))))
    if maximum <= 1.0e-9 or not np.isfinite(maximum) or not 0.0 < rms < 1.0:
        raise ValueError("Invalid event drive")
    target = rms * np.exp(DB * SPEC[cue.kind][-1]) * cue.strength
    return y * min(target / maximum, 0.87 / np.max(abs(y)))
