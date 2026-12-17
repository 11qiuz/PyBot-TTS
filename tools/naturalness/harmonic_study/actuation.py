"""W47c. An explicit decoder for bounded syllable actions.

It moves power between generated noise and harmonics analytically, allowing
only the low/mid noise to return to periodic radiation. All fields come from
the text engine or from aggregate statistics.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import DB, SR
from ..c0_dynamics.excitation import HZ
from ..register_study import pressure, channels, legato, coherent
from . import gesture as gs, chain, mixture as m, performance as pf

TO_H = 1.0 - channels.fade((HZ - 2500.0) / 1450.0)
COLOR = np.interp(
    HZ,
    [0.0, 425.0, 840.0, 1370.0, 3300.0, 6500.0, 9600.0],
    [0.53, 0.53, 0.04, -0.47, -0.47, -0.22, 0.0],
)


@dataclass(frozen=True)
class Gains:
    duration: float = 0.91
    pitch: float = 0.89
    level: float = 0.79
    air: float = 0.84
    body: float = 0.78

    def __post_init__(self):
        if not all(0.0 <= v <= 2.0 for v in vars(self).values()):
            raise ValueError("Oversized action")


NORMAL = Gains()
STRONG = Gains(1.10, 1.28, 1.14, 1.08, 1.04)


def power_move(src, request):
    """Apply a desired turbulent power fraction while preserving expected radiation."""
    h = src.magnitude_h
    n = src.magnitude_n
    if request.shape != src.control.voiced.shape or not np.all(
        (request >= 0.0) & (request <= 1.0)
    ):
        raise ValueError("Invalid turbulent fraction")
    hp = np.exp(-DB * channels.loss(src, np.clip(HZ, 1.0, SR / 2.0 - 0.1)))
    hp[0] = 0.0
    noise = pressure.integral((n * hp) ** 2)
    total = m.power(src)
    harm = (total - noise).clip(min=0.0)
    can = src.control.voiced & (harm > 1.0e-20)
    diff = np.where(can, request * total - noise, 0.0)
    # Turbulence added with a fresh carrier and the present harmonic envelope.
    reference = pressure.integral((h * hp) ** 2)
    added = np.maximum(diff, 0.0)
    w = np.divide(added, reference, out=np.zeros_like(diff), where=reference > 0.0)
    # When closing, leave upper frication and at least 8% of the low noise intact.
    # Also cap harmonic power increase at a factor of four.
    low = pressure.integral((n * hp) ** 2 * TO_H)
    remove = np.minimum(np.minimum(np.maximum(-diff, 0.0), 0.92 * low), 3.0 * harm)
    used = np.divide(remove, low, out=np.zeros_like(low), where=low > 0.0)
    amt = added - remove
    scale = np.sqrt(
        np.divide((harm - amt).clip(min=0.0), harm, out=np.ones_like(harm), where=can)
    )
    air = np.sqrt(n**2 * (1.0 - used[:, None] * TO_H) + w[:, None] * h * h)
    out = replace(src, magnitude_h=h * scale[:, None], magnitude_n=air)
    measured = pressure.integral((air * hp) ** 2)
    if not np.allclose(noise + amt, measured, rtol=1.0e-10, atol=2.0e-17) or not np.allclose(
        m.power(out), total, rtol=1.0e-9, atol=1.0e-16
    ):
        raise ValueError("Acoustic power constraint not met")
    return out


def timing(a, d, amount):
    if not amount:
        return np.ones(len(a.want))
    scale = np.ones(len(a.want))
    for j, (u, middle, end) in enumerate(a.stage.t):
        final = j == len(a.words) - 1 or bool(a.words[j]["punctuation"])
        for k, (lo, hi) in enumerate(((u, middle), (middle, end))):
            n = hi - lo
            if n <= 0:
                continue
            goal = (n + 5.0) * np.exp(np.clip(amount * d[j, k], -0.47, 0.52)) - 5.0
            lower = 1.0
            if k == 1:
                lower = min(n, 16.0 if final else 9.0)
            elif a.words[j]["onset"] in ("t", "k", "p", "ch", "c", "q"):
                lower = n
            scale[lo:hi] = np.clip(max(lower, goal) / n, 0.76, 1.46)
    # Smooth small changes. Preserve planned pauses and the lower bound on vowel tails.
    smooth = gaussian_filter1d(scale, 1.25, mode="nearest")
    out = np.ones_like(scale)
    for j, (u, middle, end) in enumerate(a.stage.t):
        for lo, hi in ((u, middle), (middle, end)):
            if hi <= lo:
                continue
            x = smooth[lo:hi]
            out[lo:hi] = x * (scale[lo] / x.mean())
    return out.clip(0.56, 1.75)


def curves(a, delta, gains=NORMAL):
    if delta.shape != (len(a.words), gs.N) or not np.isfinite(delta).all():
        raise ValueError("Invalid actions")
    c = a.plan.control
    d = delta * gs.SCALE
    n = len(c.voiced)
    t = a.stage.t
    knots = []
    values = []
    ids = np.arange(n)
    prot = np.zeros(n)
    strength = np.zeros(n)
    for j, (u, middle, end) in enumerate(t):
        if end <= middle:
            continue
        pos = middle + gs.PHASE * (end - middle) - 0.5
        knots.extend(pos)
        values.extend(np.column_stack([d[j, b] for b in gs.GROUPS[1:]]))
        strength[middle:end] = 1.0
        strength[u:middle] = np.where(c.voiced[u:middle], 0.71, 0.17)
        if j == len(t) - 1 or a.words[j]["punctuation"]:
            prot[middle:end] = 1.0
    if not values:
        raise ValueError("No vowel targets")
    data = np.asarray(values)
    control = np.column_stack([np.interp(ids, knots, col) for col in data.T])
    active = channels.fade(
        (pressure.db(a.want) - np.percentile(pressure.db(a.want), 90) + 42.0) / 20.0
    )
    weight = gaussian_filter1d(strength, 1.75, mode="nearest") * active
    safe = gaussian_filter1d(prot, 1.4, mode="nearest")
    pitch, level, air, body = gaussian_filter1d(control, 1.25, axis=0, mode="nearest").T
    bend = pf.smooth_v(
        5.5 * np.tanh(gains.pitch * pitch / 5.5) * (0.55 + 0.45 * weight), c.voiced
    )
    loud = weight * 7.0 * np.tanh(gains.level * level / 7.0)
    # Bound reductions in weak final syllables and never turn off remaining pulses here.
    loud = np.maximum(loud, -6.5 + 3.5 * safe)
    drift = weight * c.voiced * 0.61 * np.tanh(gains.air * air / 0.61)
    tone = weight * c.voiced * 6.0 * np.tanh(gains.body * body / 6.0)
    return timing(a, d, gains.duration), bend, loud, drift, tone


def execute(a, delta, gains=NORMAL, source=None):
    src = a.plan if source is None else source
    scale, bend, loud, air, tone = curves(a, delta, gains)
    if np.any(bend):
        src = pf.repitch(src, bend)
    if np.any(tone):
        g = np.exp(DB * tone[:, None] * COLOR)
        src = legato.power(
            replace(src, magnitude_h=src.magnitude_h * g, magnitude_n=src.magnitude_n * g),
            m.power(src),
        )
    if np.any(air):
        before = gs.radius(src)
        # Only new breath can be capped here. Existing aspiration must be preserved.
        goal = np.clip(before + air, 0.025, np.maximum(before, 1.19))
        goal = np.where(air != 0.0, goal, before)
        src = power_move(src, np.sin(goal) ** 2)
    if np.any(loud):
        src = coherent.change(src, loud)
    return pf.time(src, a.stage.t, scale if gains.duration else None)


def voice(a, mode="mode", gains=NORMAL, source=None):
    delta = chain.infer(gs.inputs(a), mode, seed=a.plan.seed)
    return execute(a, delta, gains, source)
