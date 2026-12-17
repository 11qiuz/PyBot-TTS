"""E25 score, W51 voice. Every sound is synthesized from real-valued text controls."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from ..c0_dynamics.control import DB, validate
from ..c0_dynamics.excitation import HZ
from ..register_study import channels, partials, legato
from ..harmonic_study import flow, performance as pf, energy_clock, mixture as m
from . import score, direction, intonation

ARMS = (
    "moving",
    "register",
    "pitch",
    "time",
    "power",
    "source",
    "speech",
    "full",
    "unbounded",
    "unbalanced",
)


def retune(src, bend, balance=True):
    if not np.any(bend):
        return src
    c = src.control.copy()
    v = c.voiced
    hz = c.f0_hz[v] * np.exp2(bend[v] / 12.0)
    if not np.all(np.isfinite(hz)) or hz.min() <= 55.0 or hz.max() >= 750.0:
        raise ValueError("Bad pitch in performance")
    c.f0_hz[v] = hz
    change = replace(src, control=validate(c))
    old = partials.partition(src)
    if not balance:
        return legato.power(change, old.total)
    # Only the change due to moving the harmonic lattice is partially reversed.
    # Absolute low-frequency levels stay those of the generated voice.
    delta = (old.odds - partials.partition(change).odds).clip(-5.0, 5.0)
    return partials.move(change, delta * np.array([0.87, 0.62, 0.27]), old.total)


def colour(src, values):
    """A small change of vocal effort with smooth frequency and level guards."""
    p, e, s, j, g = values.T
    c = src.control.copy()
    v = c.voiced
    # Relative changes, with no change to any closure location.
    c.rd[v] += (-0.095 * p[v] + 0.074 * e[v]).clip(-0.12, 0.12)
    c.jitter_frac[v] = np.hypot(c.jitter_frac[v], 0.009 * g[v])
    c.shimmer_frac[v] = np.hypot(c.shimmer_frac[v], 0.019 * g[v])
    q = replace(src, control=validate(c))
    low = channels.fade((HZ - 220.0) / 360.0)
    middle = channels.fade((HZ - 770.0) / 1440.0) * (1.0 - channels.fade((HZ - 4800.0) / 3100.0))
    open_vowel = np.exp(-0.5 * ((HZ - 735.0) / 370.0) ** 2)
    tilt = (1.32 * p - 0.82 * e + 0.43 * s)[:, None] * low
    bright = (1.45 * p + 1.34 * s + 0.57 * j)[:, None] * middle
    body = (1.22 * j - 0.56 * s)[:, None] * open_vowel
    change = tilt + bright + body
    breath = (3.5 * e - 1.25 * p)[:, None] * (0.13 + 0.87 * channels.fade((HZ - 490.0) / 1500.0))
    q = channels.tilt(q, hdb=change, ndb=0.71 * change, balance=breath)
    return legato.power(q, m.power(src))


def command(a, plan, which="full", amount=1.0, base=None, d=None):
    if which not in ARMS or not 0.0 <= amount <= 1.5:
        raise ValueError("Invalid rendering conditions")
    if base is None:
        base = flow.voice(a, "moving")
    start = pf.time(base, a.stage.t)
    if which == "moving" or amount == 0:
        return start
    safe = which != "unbounded"
    if d is None:
        d = direction.notes(a, plan, amount=amount, protect=safe)
    joint = which in ("full", "speech", "unbounded", "unbalanced")
    item = energy_clock.warp(start, d.clock) if joint or which == "time" else start
    q = item.src
    if joint or which in ("pitch", "register"):
        bend = pf.interp(d.pitch, item.pos)
        if which == "register":
            bend = np.full_like(bend, np.median(bend[q.control.voiced]))
        if safe:
            groups, low, high = intonation.limits(
                q.control, item.spans, [w["tone"] for w in a.words]
            )
            bend = np.clip(intonation.ordered(bend, groups), low, high)
        else:
            # No tone constraints. Still keep F0 safely within the renderer's range.
            f = np.where(q.control.voiced, q.control.f0_hz, 102.0)
            bend = np.clip(
                bend,
                np.minimum(12.0 * np.log2(60.0 / f), 0.0),
                np.maximum(
                    12.0
                    * np.log2(min(600.0, max(207.0, 1.8 * np.median(f[q.control.voiced]))) / f),
                    0.0,
                ),
            )
        q = retune(q, bend, which != "unbalanced")
    if which in ("full", "source", "unbounded", "unbalanced"):
        q = colour(
            q, pf.interp(np.column_stack((d.press, d.leak, d.smile, d.jaw, d.grain)), item.pos)
        )
    gain = pf.interp(d.power, item.pos) if joint or which == "power" else np.zeros(len(item.pos))
    if np.any(gain):
        g = np.exp(DB * gain[:, None])
        q = replace(q, magnitude_h=q.magnitude_h * g, magnitude_n=q.magnitude_n * g)
    want = m.power(item.src) * np.exp(2.0 * DB * gain)
    if not np.allclose(m.power(q), want, rtol=1e-7, atol=1e-15):
        raise ValueError("Unintended level change")
    return replace(item, src=q)


def perform(a, script, *, which="full", mode="auto", amount=1.0, state=None):
    parts = score.parse(script, mode)
    plan = score.plan(a, parts, state)
    if all(
        m.direction.styles == ("neutral",) and not m.focus and not m.direction.action
        for line in parts
        for m in line.marks
    ):
        amount = 0.0
    return command(a, plan, which, amount), plan.state
