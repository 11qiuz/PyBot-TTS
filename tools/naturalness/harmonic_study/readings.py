"""Clock-aware waveform measures with identical criteria for generated and recorded speech."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ..c0_dynamics.control import HOP
from ..c0_prediction.pitch_readout import alternate
from . import performance as pf, checks


@dataclass(frozen=True)
class Prosody:
    position: np.ndarray
    pitch: np.ndarray
    confidence: np.ndarray
    reliable: np.ndarray
    words: checks.Windows
    dwell: np.ndarray


def observe(y, w, t, n, real=False):
    p = checks.power(y, n, real)
    win = checks.parts(p, w, t)
    centers = np.arange(n) * HOP + (0 if real else HOP // 2)
    # Use the same estimator on both sides. No command pitch at measurement.
    sel = np.arange(0, n, 2)
    freq = alternate(y, centers[sel].clip(0, len(y) - 1))
    ok = (freq.pitch >= 58.0) & (freq.pitch <= 220.0) & (p.sum(1)[sel] > 0.001)
    f = 12.0 * np.log2(pf.interpolate_missing(freq.pitch, ok) / 102.0)
    level = p[:, :10].sum(1) ** 0.45
    pos = []
    dwell = []
    pitch = []
    conf = []
    valid = []
    strength = np.interp(np.arange(n), sel, freq.strength)
    notes = np.interp(np.arange(n), sel, f)
    reliable = np.interp(np.arange(n), sel, ok.astype(float))
    for a, m, b in t:
        start, stop = min(m, n - 1), min(n, max(m + 1, b))
        ids = np.arange(start, stop)
        mass = level[ids] + 1.0e-6
        s = np.sum(mass)
        position = np.sum(mass * ids) / s
        pos.append(position)
        dwell.append(np.sqrt(np.sum(mass * (ids - position) ** 2) / s))
        z = np.array_split(ids, 3)
        ix = [part if len(part) else ids[-1:] for part in z]
        pitch.append(
            [float(np.average(notes[part], weights=level[part] + 1.0e-6)) for part in ix]
        )
        conf.append([float(np.mean(strength[part])) for part in ix])
        valid.append([np.mean(reliable[part]) > 0.52 and len(part) >= 2 for part in ix])
    return Prosody(
        np.array(pos) * 5.0,
        np.array(pitch),
        np.array(conf),
        np.array(valid),
        win,
        np.array(dwell) * 5.0,
    )


def compare(ref, obs):
    use = ref.reliable
    vowels = ref.words.times[1::2] >= 3
    full = ref.reliable[:, 0] & ref.reliable[:, 2]
    if not full.any():
        full = ref.reliable.any(1)
    if not use.any() or len(vowels) < 2:
        raise ValueError("No matched vowel measurements")
    d = obs.pitch - ref.pitch
    step = obs.position - ref.position
    ok = vowels[1:] & vowels[:-1]
    if not ok.any():
        ok[:] = True
    return dict(
        pitch=checks.rmse(d[use]),
        rise=checks.rmse((d[full, 2] - d[full, 0])),
        corr=checks.rmse((obs.confidence - ref.confidence)[vowels]),
        lost=float(np.mean(~obs.reliable[use])),
        reliable=float(np.mean(obs.reliable[vowels])),
        ref_reliable=float(np.mean(ref.reliable[vowels])),
        interval=float(np.mean(np.abs(np.diff(step)[ok]))),
        spacing=float(np.mean(np.abs(np.diff(step)[ok]).clip(0.0, 180.0))),
        length=float(np.mean(abs(obs.dwell[vowels] - ref.dwell[vowels]))),
        span=float(np.std(obs.pitch[use])),
        ref_span=float(np.std(ref.pitch[use])),
        **checks.scores(obs.words, ref.words),
    )
