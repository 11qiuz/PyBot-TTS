"""Model the occlusion, release and noisy span separately on a text-only /t/ onset."""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from ..c0_dynamics.control import HOP, DB, validate
from ..c0_dynamics.public import FIELDS
from ..c0_dynamics.excitation import HZ
from . import cadence, channels, pressure, budget_test


@dataclass(frozen=True)
class Gate:
    letter: int
    first: int
    rise: int
    last: int
    loud: float
    level: float


@dataclass(frozen=True)
class Cue:
    advance: int = 0
    extend: int = 0
    close: int = 0
    drive: float = 0.0
    seal: float = 0.0
    color: float = 0.0
    reverse: bool = False
    match: bool = False
    aim: int = 0

    def __post_init__(self):
        if not (
            -15 <= self.advance <= 12
            and 0 <= self.extend <= 18
            and 0 <= self.close <= 18
            and 0 <= self.aim <= 26
            and 0 <= self.drive <= 1.6
            and 0 <= self.seal <= 18
            and abs(self.color) <= 4.0
        ):
            raise ValueError("Unsafe stop")


PROPOSED = Cue(advance=3, extend=7, drive=0.93, seal=11.0, color=1.25, aim=18)
TRIALS = dict(
    base=Cue(),
    short=Cue(advance=-12),
    early=Cue(advance=5),
    time=Cue(advance=3, extend=7, aim=18),
    wait=Cue(close=7),
    press=Cue(drive=1.0, seal=11.0, color=1.25),
    seal=Cue(seal=11.0),
    breath=Cue(drive=1.0, color=1.25),
    held=Cue(advance=6, drive=0.98, seal=11.0, color=1.25),
    full=PROPOSED,
    backward=replace(PROPOSED, reverse=True),
    power=replace(PROPOSED, match=True),
    soft=Cue(advance=2, extend=4, drive=0.71, seal=7.0, color=0.85, aim=15),
)


def locate(src, w, t, index, letters=("t",)):
    a, m, b = map(int, t[index])
    if w[index]["onset"] not in letters or b - a < 5:
        return None
    v = src.control.voiced
    blocks = []
    for u, e in cadence.runs(~v):
        lo, hi = max(a - 2, int(u), 0), min(int(e), m + 6, b)
        overlap = min(m + 3, hi) - max(a, lo)
        if hi - lo >= 6 and overlap >= 4:
            blocks.append((overlap, lo, hi))
    if not blocks:
        return None
    _, lo, hi = max(blocks)
    # Ignore long pauses outside the syllable.
    lo = max(hi - 42, lo)
    field = src.magnitude_n[lo:hi]
    area = (HZ >= 1580.0) & (HZ < 7850.0)
    raw = 10 * np.log10(np.mean(field[:, area] ** 2, axis=1).clip(1e-22))
    strength = 10 * np.log10(np.mean(field**2, axis=1).clip(1e-22))
    # Use the steepest high-band rise into a sustained release.
    vel = raw - np.r_[raw[0], raw[:-1]]
    up = np.maximum(raw, np.r_[raw[1:], raw[-1]])
    score = 0.53 * raw + 0.35 * up + vel.clip(-13.0, 18.0)
    k = int(np.argmax(score[2:-2])) + 2
    while k > 2 and raw[k - 1] > raw[max(0, k - 1) :].max() - 9.0:
        k -= 1
    if raw[k] < max(raw[k:]) - 14.0 and k < hi - lo - 3:
        k += 1
    if hi - lo - k < 3:
        return None
    p = 10 * np.log10(pressure.predict(src)["comb"].clip(1e-20))
    level = max(
        float(np.percentile(p[max(0, m - 1) : max(m, b) + 1], 77)),
        float(np.percentile(p, 90)) - 9.0,
    )
    return Gate(index, lo, lo + k, hi, level, float(np.percentile(strength[k:], 65)))


def positions(site, p):
    n1 = site.rise - site.first
    n2 = site.last - site.rise
    u = int(np.clip(p.advance, -(n2 - 2), max(0, n1 - 3)))
    stretch = p.extend
    if p.aim:
        u = min(u, max(0, p.aim - n2))
        stretch = min(stretch, max(0, p.aim - n2 - u))

    def grid(a, b, n):
        # Keep the release discontinuity sharp by never interpolating across it.
        return np.linspace(a, b - 1, n)

    left = grid(site.first, site.rise, n1 - u + p.close)
    right = grid(site.rise, site.last, n2 + u + stretch)
    return left, right


def proposal(site, key):
    p = TRIALS[key] if isinstance(key, str) else key
    if key == "wait" and site is not None:
        left, right = positions(site, TRIALS["time"])
        return Cue(close=len(left) + len(right) - (site.last - site.first))
    return p


def sample(x, at):
    i = at.astype(int)
    j = np.minimum(i + 1, len(x) - 1)
    k = at - i
    if x.ndim == 2:
        k = k[:, None]
    if x.dtype == bool:
        return x[i]
    return x[i] + k * (x[j] - x[i])


def apply(src, t, site, p):
    if site is None or p == Cue():
        return src, t
    u = site
    a, b = u.first, u.last
    if np.any(src.control.voiced[a:b]) or t[u.letter, 0] > u.rise:
        raise ValueError("Unsafe region")
    left, right = positions(u, p)
    at = np.r_[np.arange(a), left, right, np.arange(b, len(src.control.voiced))]
    extra = len(at) - len(src.control.voiced)
    # Retime only the unvoiced block. A matched control inserts the same time in the occlusion.
    c = src.control.copy()
    for name in FIELDS:
        setattr(c, name, sample(getattr(src.control, name), at))
    c.n_samples += HOP * extra
    validate(c)
    n = sample(src.magnitude_n, at)
    h = sample(src.magnitude_h, at)
    # Smooth attenuation of closure and a late crescendo in the high-band stream.
    seal = channels.fade((np.arange(len(left)) + 0.35) / max(1.5, len(left) * 0.70))
    n[a : a + len(left)] *= np.exp(-DB * p.seal * seal[:, None])
    steps = (np.arange(len(right)) + 0.5) / len(right)
    loc = steps if not p.reverse else 1.0 - steps
    phase = 0.46 + 0.68 * np.exp(-0.5 * ((loc - 0.59) / 0.25) ** 2)
    end = channels.fade((1.0 - steps) / 0.27)
    aim = u.loud - u.level - 1.35
    increase = float(np.clip(aim, 0.0, 11.8)) * p.drive
    freq = channels.fade((HZ - 330.0) / 1460.0) * (1.0 - channels.fade((HZ - 7460.0) / 1650.0))
    up = 0.22 + 0.78 * freq
    envelope = end * phase
    gain = envelope[:, None] * (increase * up + p.color * (freq - 0.27))
    sl = slice(a + len(left), b + extra)
    n[sl] *= np.exp(DB * gain)
    if p.match:
        target = float(np.sum(src.magnitude_n[a:b] ** 2))
        now = float(np.sum(n[a : b + extra] ** 2))
        n[a : b + extra] *= np.sqrt(target / max(1e-24, now))
    out = replace(src, control=c, magnitude_h=h, magnitude_n=n)
    spans = t.copy()
    spans[u.letter, 1:] += extra
    spans[u.letter + 1 :] += extra
    if (
        not np.array_equal(src.control.voiced[b:], out.control.voiced[b + extra :])
        or np.max(abs(gain)) > 24.0
    ):
        raise ValueError("Changed suffix or excessive level")
    return out, spans


def render(src, t, site, key):
    p = proposal(site, key)
    x, k = apply(src, t, site, p)
    return budget_test.render(x, "bands"), k
