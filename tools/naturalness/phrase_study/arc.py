"""Joint sentence register, preparation and closure from a symbolic intent.

Separate the slow register from within-syllable lexical targets. Place
intonational landmarks in voiced rimes, solving for a smooth displacement
under pressure and pitch limits. Nothing is fitted to demonstrator audio.
"""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from scipy.linalg import solveh_banded
from ..register_study import pressure
from ..source_study import intonation
from . import action


def bump(x, c, s):
    return np.exp(-0.5 * ((x - c) / s) ** 2)


def centers(plan):
    for i, b in enumerate(plan.beats):
        p = b.action
        if not p.kind or p.distance or b.truncate or p.strength <= 0:
            continue
        start = stop = i

        def linked(j):
            q = plan.beats[j]
            return q.action.kind == p.kind and q.action.distance == j - i and not q.truncate

        while (
            start > 0
            and linked(start - 1)
            and not plan.beats[start].head
            and plan.spans[start - 1].end_fr == plan.spans[start].start_fr
        ):
            start -= 1
        while (
            stop + 1 < len(plan.beats)
            and linked(stop + 1)
            and not plan.beats[stop].tail
            and plan.spans[stop].end_fr == plan.spans[stop + 1].start_fr
        ):
            stop += 1
        yield start, stop + 1, i, p


def pose(kind, x, u, tail, neutral, question):
    """Local landmarks in word units. Columns are st, dB and log duration."""
    before = bump(x, -1.22, 0.82)
    contact = bump(x, 0.0, 0.62)
    linger = bump(x, 0.6, 0.92)
    after = 0.5 + 0.5 * np.tanh((x - 1.0) / 0.75)
    late = bump(tail, 0.52, 0.68)
    rise = bump(tail, 0.10, 0.42)
    approach = bump(tail, 1.32, 0.78)
    fall = bump(tail, 0.0, 1.6)
    if kind == "probe":
        # The listener is offered the floor. A trailing neutral particle
        # can take a larger internal rise without erasing a lexical tone.
        target = -0.65 - 1.25 * before - 0.92 * approach + 0.53 * contact + 1.02 * u + 1.12 * late
        target += (3.75 + 0.94 * neutral + 0.26 * question) * rise
        return (
            target,
            -0.55 - 1.05 * before + 0.68 * late + 0.70 * rise,
            0.055 * before - 0.046 * contact + 0.18 * late + 0.06 * approach,
        )
    if kind == "warn":
        return (
            0.47 + 1.21 * before + 4.50 * contact + 1.82 * linger + 1.60 * fall,
            0.27 + 3.7 * contact + 1.5 * linger + 0.50 * late,
            -0.09 + 0.14 * contact + 0.057 * late,
        )
    if kind == "order":
        return (
            -1.28 - 0.88 * before + 2.17 * contact - 0.72 * after - 1.26 * late,
            -0.80 - 1.42 * before + 4.26 * contact + 0.35 * linger - 0.82 * late,
            -0.08 + 0.10 * before + 0.13 * contact - 0.06 * late,
        )
    if kind == "plead":
        return (
            -0.24
            - 1.87 * before
            + 3.15 * contact
            + 2.43 * linger
            + 1.34 * late
            + (2.84 * question * neutral - 0.97) * rise,
            -0.31 - 2.75 * before + 2.24 * linger + 1.69 * contact - 2.55 * rise,
            0.047 + 0.10 * before + 0.14 * linger + 0.105 * late,
        )
    if kind == "remind":
        return (
            -0.38 - 0.88 * before + 2.5 * contact + 0.99 * linger - 0.82 * after - 0.56 * late,
            -0.25 - 1.24 * before + 2.54 * contact - 0.36 * after,
            -0.047 + 0.112 * contact + 0.035 * before,
        )
    if kind == "call":
        return (
            1.44 - 0.64 * before + 2.82 * contact + 1.84 * linger + 1.85 * late,
            0.8 + 1.93 * contact + 1.24 * linger + 1.26 * late,
            0.08 + 0.09 * linger + 0.077 * late,
        )
    if kind == "soothe":
        return (
            -0.45 + 0.85 * contact - 0.6 * after - 1.25 * fall - 0.96 * rise,
            -0.58 + 0.55 * linger - 1.8 * rise,
            0.082 + 0.043 * contact + 0.096 * late,
        )
    if kind == "deny":
        return (
            -0.70 + 0.92 * before + 2.3 * contact + 0.43 * linger - 1.06 * fall - 1.04 * rise,
            -0.68 + 1.80 * contact + 1.08 * linger - 2.12 * rise,
            -0.02 + 0.087 * contact + 0.155 * rise,
        )
    raise ValueError("Unknown phrase intention")


def smooth(field, weight, width):
    if len(field) < 3:
        return field.copy()
    a = intonation.bands(len(field), weight, width * 2.25, width**3 * 4.0)
    return solveh_banded(a, weight * field, lower=True, check_finite=False)


def phrase(a, plan, d, amount=1.0, *, pace=True, shape=True, source=True):
    if not 0.0 <= amount <= 1.5:
        raise ValueError("Invalid intent strength")
    actions = list(centers(plan))
    if not actions or amount == 0.0:
        return d
    c = a.plan.control
    v = c.voiced
    p = 12.0 * np.log2(np.where(v, c.f0_hz, 102.0) / 102.0)
    db = pressure.db(a.want)
    strong = v & (db > np.percentile(db, 90.0) - 19.0)
    if strong.sum() < 6:
        strong = v
    floor, mid, ceil = np.percentile(p[strong], [12, 50, 88])
    scale = float(np.clip((ceil - floor) / 5.1, 0.93, 1.18))
    local = action.adapt(a, plan, d, "raw", min(1.42, 0.91 * amount))
    old = local if source else d
    bend, gain, clock = d.pitch.copy(), d.power.copy(), d.clock.copy()
    for i, j, r, point in actions:
        lo = int(a.stage.t[i, 0])
        hi = int(a.stage.t[j - 1, 2])
        n = hi - lo
        if n < 5:
            continue
        sel = slice(lo, hi)
        t = np.arange(lo, hi) + 0.5
        strength = min(1.48, amount * point.strength)
        question = "？" in plan.beats[j - 1].edge
        neutral = a.words[j - 1]["tone"] == 5
        anchors = []
        coordinates = []
        rimes = []
        # A smooth estimate of phrase register, suppressing a single
        # accidental low vowel. The low tail still retains lexical pitch.
        for h in range(i, j):
            a0, b, e = a.stage.t[h]
            ids = np.flatnonzero(v[b:e]) + b
            if not len(ids):
                continue
            lev = 10.0 ** (0.035 * (db[ids] - np.max(db[ids])))
            center = np.average(ids + 0.5, weights=lev)
            anchors.append((center, np.average(p[ids], weights=lev), h))
            rimes.append((a0, b, e, h))
            coordinates.extend(((b, h - 0.46), (center, h), (e, h + 0.53)))
        if not anchors:
            continue
        xx, aa, ww = np.array(anchors).T
        kernel = np.exp(-0.5 * ((ww[None, :] - ww[:, None]) / 1.10) ** 2)
        reg = (kernel @ aa) / (kernel.sum(1))
        at = np.interp(t, xx, 0.65 * reg + 0.35 * aa)
        # Use a monotone phonetic coordinate. The vowel centre of the last
        # syllable is at .5 before the end of the action.
        loc = np.interp(t, *np.array(coordinates).T)
        left = (loc - i + 0.5) / max(1.0, j - i)
        tail = j - 0.5 - loc
        # A long unaccented plea after a break needs room to gather.
        # Leave an explicitly chosen nucleus exactly where the author put it.
        delay = 0.0
        if point.kind == "plead" and i == r and j - i >= 4 and not point.selected:
            delay = 0.94
        desired, level, rate = pose(point.kind, loc - r - delay, left, tail, neutral, question)
        bridge = (
            point.kind == "probe"
            and not question
            and j < len(a.words)
            and a.words[j - 1]["punctuation"] in ("，", ",", "、")
        )
        if bridge:
            # The invitation continues across a comma. Leave the strongest
            # rise for the end of the question.
            desired -= 1.43 * bump(tail, 0.1, 0.72)
            rate -= 0.096 * bump(tail, 0.48, 0.69)
        w = 0.14 + 1.15 * v[sel]
        if shape:
            # Preserve the timbre-setting register already given by the
            # script. Remove part of baked-in phrase decline, not lexical
            # movement, before posing a new rise or a deliberate release.
            amount_back = {
                "probe": 0.96,
                "plead": 0.74,
                "warn": 0.76,
                "call": 0.76,
                "order": 0.24,
                "soothe": 0.16,
                "remind": 0.28,
                "deny": 0.50,
            }[point.kind]
            lift = amount_back * np.clip(mid - at, -2.8, 5.55)
            if point.kind == "probe":
                lift *= 0.26 + (0.35 if bridge else 0.74) * bump(tail, 0.15, 1.6)
            origin = d.pitch[sel]
            carry = np.clip(np.median(origin[v[sel]]), -1.55, 1.55)
            new = lift + scale * desired + 0.33 * origin + 0.49 * carry
            delta = smooth(new - origin, w, 3.5)
            bend[sel] = origin + strength * delta
            power = 0.54 * level + 0.31 * (local.power[sel] - d.power[sel]) / max(0.1, amount)
            gain[sel] += strength * smooth(power, w, 2.65) * np.where(v[sel], 1.0, 0.48)
        if pace:
            for start, b, e, h in rimes:
                if b >= e:
                    continue
                loc0 = np.arange(b, e)
                s = (loc0 - b + 0.5) / (e - b)
                m = rate[loc0 - lo] * (0.36 + 0.9 * bump(s, 0.53, 0.285))
                clock[b:e] *= np.exp(np.clip(strength * m, -0.18, 0.31))
    if shape:
        groups, low, high = intonation.limits(c, a.stage.t, [q["tone"] for q in a.words])
        bend = intonation.ordered(np.clip(bend, -5.4, 8.6), groups)
        bend = np.clip(bend, low, high)
    return replace(
        old, pitch=bend, power=np.clip(gain, -8.75, 8.1), clock=np.clip(clock, 0.70, 1.96)
    )
