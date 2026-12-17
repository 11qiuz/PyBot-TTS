"""Transient drives for crying, restraint, anger and calling out.

The actor supplies intent independently. A deterministic pressure and
adduction model carries an expressive drive over the existing time grid.
No gap or new consonant is introduced. It consumes no reference audio.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import DB, validate
from ..c0_dynamics.excitation import HZ
from ..register_study import channels, legato, pressure, cadence
from ..harmonic_study import mixture as m, performance as pf
from ..source_study import acting, ear, intonation
from . import carry, constraints


@dataclass(frozen=True)
class Break:
    unit: int
    at: int
    width: float
    depth: float


@dataclass(frozen=True)
class Motion:
    pitch: np.ndarray
    level: np.ndarray
    press: np.ndarray
    leak: np.ndarray
    ring: np.ndarray
    strain: np.ndarray
    shut: np.ndarray
    events: tuple


def follow(drive, rise, fall):
    """Two time constants, specified in ms. State is continuous at changes."""
    out = np.zeros_like(drive)
    k1, k2 = np.exp(-5.0 / np.array([rise, fall]))
    x = 0.0
    for i, d in enumerate(drive):
        k = k1 if d > x else k2
        x = k * x + (1.0 - k) * d
        out[i] = x
    return out


def events(item, words, beats, dose):
    """One interruption at most per phrase. Phrase peaks compete for it."""
    c = item.src.control
    db = pressure.db(m.power(item.src))
    nominal = np.percentile(db, 90.0)
    last = -500
    for a, b in carry.pieces(words):
        choices = []
        for i in range(a, b):
            _, u, w = item.spans[i]
            beat = beats[i]
            if dose[i] < 0.20 or beat.truncate:
                continue
            for j, k in cadence.runs(c.voiced[u:w]):
                ids = np.arange(u + j, u + k)
                n = len(ids)
                if n < 19 or 0.005 * c.f0_hz[ids].sum() < 7.4:
                    continue
                center = int(ids[int(0.49 * n)])
                if center - last < 125:
                    continue
                prominence = (
                    0.48 + 0.36 * beat.accent + 0.27 * beat.focus + 0.11 * float(i + 2 >= b)
                )
                power = np.clip((np.median(db[ids]) - nominal + 22.0) / 16.0, 0.2, 1.0)
                width = np.clip((n - 10) * 0.19, 2.45, 5.6)
                size = np.clip((n - 12.0) / 13.0, 0.52, 1.0)
                score = dose[i] * prominence * power * size
                choices.append((score, Break(i + 1, center, float(width), float(dose[i] * size))))
        if choices:
            score, event = max(choices, key=lambda x: x[0])
            if score >= 0.255:
                yield event
                last = event.at


def motion(s, item, words, *, interrupt=True):
    """Build drives once, independent of requested output intensity."""
    p = s.score.beats
    c = item.src.control
    n = len(c.voiced)
    t = np.arange(n, dtype=float)
    aim = np.zeros((n, 6))
    attack = np.zeros(n)
    weight = np.zeros(n)
    landmark = np.zeros(n)
    catch = []
    for b, (i, u, w), mark in zip(p, item.spans, s.parsed.marks, strict=True):
        cry = b.weight("cry")
        choke = b.weight("choked")
        resist = b.weight("restrained")
        angry = b.weight("angry")
        shout = b.weight("shout") + 0.51 * b.weight("loud")
        low = b.weight("suppressed")
        a = 0.0 if b.truncate else np.clip(mark.direction.weight, 0.0, 1.25)
        drive = np.array([cry, choke, resist, angry, shout, low]) * a
        aim[i:w] = drive
        catch.append(float((0.95 * cry + 1.04 * choke + 0.57 * resist) * a))
        loc = (t[i:w] + 0.5 - u) / max(1, w - u)
        body = np.exp(-0.5 * ((loc - 0.44) / 0.34) ** 2)
        attack[i:w] = np.exp(-0.5 * ((loc - 0.12) / 0.22) ** 2)
        weight[i:w] = (0.42 + 0.58 * body) * (0.62 + 0.45 * b.accent + 0.15 * b.focus)
        landmark[i:w] = (0.63 + float(b.head) * 0.51) * (0.36 + 0.64 * body)
    use = np.any(aim > 0, axis=1)
    if not use.any():
        return Motion(*np.zeros((7, n)), ())
    y = gaussian_filter1d(aim, 2.45, axis=0, mode="constant")
    cry, choke, resist, angry, shout, low = y.T
    urge = cry + 0.74 * choke + 0.37 * resist
    pressure_in = follow(
        (shout + 0.52 * angry) * (0.68 + 0.55 * weight + 0.31 * attack), 22.0, 61.0
    )
    pressed = follow(0.77 * low + 0.66 * angry + 0.58 * shout + 0.36 * resist, 11.0, 38.0)
    release = follow(
        (0.66 * cry + 0.48 * choke + 0.24 * resist) * (0.84 + 0.29 * weight), 33.0, 95.0
    )
    catches = tuple(events(item, words, p, catch)) if interrupt else ()
    close = np.zeros(n)
    approach = np.zeros(n)
    escape = np.zeros(n)
    for event in catches:
        d = t - event.at
        k = event.width
        force = event.depth
        close += force * np.exp(-0.5 * (d / np.where(d < 0, 0.81 * k, 1.21 * k)) ** 2)
        approach += force * np.exp(-0.5 * ((d + 1.63 * k) / (1.4 * k)) ** 2)
        escape += force * np.exp(-0.5 * ((d - 1.91 * k) / (1.36 * k)) ** 2)
    # Coupled, nonuniform fluctuation. No seed search, global random LFO
    # or periodic blanking. Time slows on a catch and recovers afterwards.
    seconds = 0.005 * t
    rate = (
        4.28
        + 0.47 * np.sin(2 * np.pi * 0.87 * seconds)
        + 0.46 * weight
        - 0.96 * close
        + 0.8 * escape
    )
    phase = np.cumsum(0.005 * 2 * np.pi * rate)
    wave = np.sin(phase + 0.34 * np.sin(1.72 * phase + 0.83))
    drift = 0.71 * np.sin(0.36 * phase - 0.71) + 0.29 * np.sin(0.63 * phase + 1.2)
    fluct = (0.31 + 0.83 * weight) * (0.58 * wave + 0.66 * drift)
    ring = pressure_in * (0.79 + 0.27 * weight) + 0.13 * pressed - 0.31 * release
    press = (
        pressed
        + 0.46 * pressure_in
        + 0.85 * close
        + 0.14 * approach
        - 0.41 * escape
        - 0.40 * release
    )
    leak = (
        release * (0.83 + 0.31 * drift)
        + 0.98 * escape
        - 0.32 * close
        - 0.36 * pressure_in
        - 0.25 * pressed
    )
    strain = (
        (0.64 * urge + 0.49 * choke + 0.34 * low + 0.38 * angry + 0.16 * shout)
        * (0.52 + 0.47 * weight)
        + 0.91 * close
        + 0.35 * escape
    )
    pitch = (
        urge * (1.12 + 1.21 * landmark + 1.41 * fluct)
        + 1.88 * approach
        - 2.17 * escape
        + (0.44 + 1.14 * weight + 1.15 * landmark) * pressure_in
        + 0.77 * shout
        - 0.88 * low
        + 0.56 * angry * attack
    )
    level = (
        1.93 * pressure_in
        + 1.10 * shout * attack
        + 0.78 * angry * weight
        - 0.63 * low
        + urge * (0.62 * fluct - 0.78)
    )
    level -= 11.2 * close + 1.94 * escape
    # A fresh state can start after a pause. Do not apply it outside its
    # declared script span, even where a smooth drive still has a tail.
    return Motion(
        *(np.where(use, z, 0.0) for z in (pitch, level, press, leak, ring, strain, close)),
        catches,
    )


def retune(a, item, extra):
    if not np.any(extra):
        return item.src
    c = item.src.control
    base = c.copy()
    base.f0_hz[:] = pf.interp(a.plan.control.f0_hz, item.pos)
    v = c.voiced
    ref = np.median(base.f0_hz[v])
    p = ear.st(c.f0_hz)
    orig = ear.st(base.f0_hz)
    total = (p - orig) + extra
    groups, _, _ = intonation.limits(base, item.spans, [q["tone"] for q in a.words])
    total = intonation.ordered(total, groups)
    # One shared margin per rime. Original 70% lexical order applies
    # after both the intent and phonation changes.
    high = min(552.0, max(202.0, ref * 1.72))
    low = max(61.0, ref * 0.50)
    left = np.minimum(ear.st(low) - orig, p - orig)
    right = np.maximum(ear.st(high) - orig, p - orig)
    for _, b, e in item.spans:
        ids = np.flatnonzero(v[b:e]) + b
        if len(ids):
            left[ids] = min(np.max(left[ids]), np.min((p - orig)[ids]))
            right[ids] = max(np.min(right[ids]), np.max((p - orig)[ids]))
    move = np.where(v, np.clip(total, left, right) + orig - p, 0.0)
    move[abs(move) < 1e-9] = 0.0
    return acting.retune(item.src, move)


def sculpt(src, field, depth):
    """Transfer glottal and oral effort, balancing total energy per frame."""
    from exp_20_pybot_larynx.expressive.acting.projection import radiation

    c = src.control.copy()
    v = c.voiced
    press, leak, ring, strain = (
        np.clip(z * depth, -1.3, 1.55)
        for z in (field.press, field.leak, field.ring, field.strain)
    )
    mask = v & ((abs(press) + abs(leak) + abs(ring) + abs(strain)) > 1e-7)
    if not mask.any():
        return src
    ref = float(np.median(c.f0_hz[v]))
    c.rd[mask] = np.clip(c.rd[mask] - 0.195 * press[mask] + 0.32 * leak[mask], 0.64, 2.05)
    rough = (0.65 + 0.35 * np.clip((ref - 105.0) / 125.0, 0.0, 1.0)) * strain
    c.jitter_frac[mask] = np.minimum(0.035, np.hypot(c.jitter_frac[mask], 0.013 * rough[mask]))
    c.shimmer_frac[mask] = np.minimum(0.123, np.hypot(c.shimmer_frac[mask], 0.061 * rough[mask]))
    q = replace(src, control=validate(c))
    upper = channels.fade((HZ - 160.0) / 750.0)
    focus = radiation(HZ, c.f0_hz, ring, ref, source=True, spectral=True)
    shape = focus + (0.91 * press - 0.80 * leak)[:, None] * upper
    mix = (4.95 * leak - 1.95 * press)[:, None] * (
        0.44 + 0.56 * channels.fade((HZ - 250.0) / 1580.0)
    )
    q = channels.tilt(q, hdb=shape, ndb=0.69 * shape, balance=mix)
    return legato.power(q, m.power(src))


def controlled(a, item, extra):
    c = item.src.control
    v = c.voiced
    old = ear.st(c.f0_hz)
    f = pf.interp(a.plan.control.f0_hz, item.pos)
    raw = ear.st(f)
    ref = np.median(f[v])
    p = constraints.mandarin(old, raw, v, item.spans, [w["tone"] for w in a.words])
    low = max(62.0, ref * 0.52)
    high = min(538.0, max(183.0, ref * 1.58))
    lower = np.minimum(0.0, ear.st(low) - old)
    upper = np.maximum(0.0, ear.st(high) - old)
    live = v & (extra != 0.0)
    # Do not stack two unrestricted increases at the edge of a register.
    headroom = np.where(extra >= 0.0, upper, -lower)
    span = np.maximum(0.05, np.minimum(headroom, 4.15))
    goal = np.where(live, span * np.tanh(extra / span), 0.0)
    # At fixed positions force zero; elsewhere spend only the available
    # register and keep motion in the requested direction.
    move, _ = p.minimax(goal, np.minimum(goal, 0.0), np.maximum(goal, 0.0))
    move[~live] = 0.0
    return acting.retune(item.src, move)


COMPONENTS = ("full", "pitch", "level", "colour", "no_break", "drive", "bounded", "off")


def apply(a, s, t, depth=1.0, *, component="bounded"):
    if component not in COMPONENTS or not 0.0 <= depth <= 1.5:
        raise ValueError("发声状态强度或方式无效")
    amount = min(1.5, depth * s.amount)
    if component == "off" or amount == 0.0:
        return t, None
    item = t.item
    x = motion(s, item, a.words, interrupt=component != "no_break")
    if not np.any(x.level) and not np.any(x.pitch):
        return t, None
    joint = component in ("full", "no_break", "drive", "bounded")
    if component in ("bounded", "no_break", "pitch"):
        q = controlled(a, item, x.pitch * amount)
    elif component == "full":
        q = retune(a, item, x.pitch * amount)
    else:
        q = item.src
    if joint or component == "colour":
        q = sculpt(q, x, amount)
    if joint or component == "level":
        level = amount * x.level * np.where(q.control.voiced, 1.0, 0.32)
        g = np.exp(DB * np.clip(level, -16.0, 4.8))[:, None]
        q = replace(q, magnitude_h=q.magnitude_h * g, magnitude_n=q.magnitude_n * g)
    # Preserve magnitudes exactly wherever neither pitch nor state was
    # commanded. The listening render has a separate utterance gain.
    live = (
        (x.level != 0.0)
        | (x.pitch != 0.0)
        | (x.press != 0.0)
        | (x.leak != 0.0)
        | (q.control.f0_hz != item.src.control.f0_hz)
    )
    q = replace(
        q,
        magnitude_h=np.where(live[:, None], q.magnitude_h, item.src.magnitude_h),
        magnitude_n=np.where(live[:, None], q.magnitude_n, item.src.magnitude_n),
    )
    return replace(t, item=replace(item, src=q)), x
