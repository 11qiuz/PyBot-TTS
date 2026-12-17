"""Transfer E25 conversational gestures to W56's generated source controls.

No E25 acoustic voice or recorded motion is consumed. The speaker, Mandarin
tone, symbolic focus and duration clock are independent of this transfer.
"""

from __future__ import annotations
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from exp_20_pybot_larynx.expressive.acting import action_motion
from ..register_study import pressure
from ..harmonic_study import mixture
from ..source_study import intonation

KEYS = ("pitch_st", "level_db", "press", "leak", "shake", "rough", "support", "jaw", "projection")
PATHS = ("off", "raw", "guided", "late", "reverse")


def symbolic(a, plan):
    c = a.plan.control
    args = {k: np.zeros(len(c.voiced)) for k in (*KEYS, "catch")}
    args.update(neutral=c, beats=plan.beats, spans=plan.spans, active=c.voiced)
    x = SimpleNamespace(**args)
    action_motion.realize(x)
    return np.column_stack([getattr(x, k) for k in KEYS])


def scopes(plan):
    for q, mid, first, last in action_motion.centers(plan):
        yield int(first.start_fr), int(last.end_fr), int(mid.split_fr), int(mid.end_fr), q


def anchor(z, frac):
    return int(np.searchsorted(np.cumsum(z), frac * z.sum(), side="left").clip(0, len(z) - 1))


def coordinate(a, plan, raw, reverse=False):
    """Place the intended approach and release on actually phonated tissue.

    Elapsed wall time and the time where tension is audible can disagree
    considerably in front of stops and at weak, breathy trailing syllables.
    """
    c = a.plan.control
    db = pressure.db(mixture.power(a.plan))
    voice = c.voiced
    out = np.zeros_like(raw)
    for i, j, b, e, q in scopes(plan):
        ids = np.flatnonzero(voice[i:j]) + i
        if len(ids) < 6:
            continue
        power = np.clip(10.0 ** ((db[ids] - np.percentile(db[ids], 90)) * 0.052), 0.01, 1.0)
        # Estimate where pressure has a chance to carry the intention. Keep
        # a floor for weak endings, with an acoustic centre in the nucleus.
        wt = 0.14 + 0.86 * power
        core = np.flatnonzero((ids >= b) & (ids < e))
        if not len(core):
            continue
        left = ids[core[anchor(wt[core], 0.14)]]
        center = ids[core[anchor(wt[core], 0.48)]]
        onset = ids[anchor(wt, 0.035)]
        end = ids[anchor(wt, 0.968)]
        # Use only strictly increasing pairs, including in clipped syllables.
        source = []
        target = []
        for start, goal in (
            (onset, ids[0]),
            (left, b + min(4.0, 0.16 * (e - b))),
            (center, b + min(22.4, 0.45 * (e - b))),
            (end, ids[-1]),
        ):
            if not source or (start > source[-1] and goal > target[-1]):
                source.append(start)
                target.append(goal)
        loc = np.interp(ids, source, target)
        u = np.column_stack([np.interp(loc, ids, v) for v in raw[ids].T])
        if reverse:
            u = u[::-1].copy()
        out[ids] = u
    return out


def spread(values, v, plan, width=1.60):
    """Interpolate a short way into attacks, never over an actual rest."""
    result = np.zeros_like(values)
    for i, j, b, e, q in scopes(plan):
        voiced = v[i:j].astype(float)
        scale = gaussian_filter1d(voiced, width, mode="constant")
        field = gaussian_filter1d(values[i:j], width, axis=0, mode="constant")
        result[i:j] = field / np.maximum(scale, 0.52)[:, None]
    return result


def bounded(x, amount, lo, hi):
    space = np.where(amount > 0.0, hi - x, x - lo)
    return x + np.maximum(space, 0.0) * np.tanh(amount / np.maximum(space, 1.0e-6))


def adapt(a, plan, d, method="guided", strength=0.75, *, channel="all"):
    if (
        method not in PATHS
        or not 0.0 <= strength <= 1.5
        or channel not in ("all", "pitch", "power", "source")
    ):
        raise ValueError("Invalid acting control")
    if method == "off" or strength == 0.0 or not any(b.action.kind for b in plan.beats):
        return d
    c = a.plan.control
    x = symbolic(a, plan)
    if method != "raw":
        x = coordinate(a, plan, x, method == "reverse")
        if method == "late":
            for i, j, b, e, q in scopes(plan):
                k = np.flatnonzero(c.voiced[i:j]) + i
                if len(k):
                    x[k] = np.roll(x[k], max(1, len(k) // 3), axis=0)
    data = spread(x, c.voiced, plan) * strength
    if not np.any(data):
        return d
    pitch, db, p, leak, shake, rough, support, jaw, proj = data.T
    use = c.voiced
    add = pitch.copy()
    gain = db.copy()
    if method != "raw":
        # Retain extra intonation only where the actor still has room.
        # A weak high tail may have too few useful cycles for a pitch lift.
        f = 12.0 * np.log2(np.where(use, c.f0_hz, 102.0) / 102.0)
        ceiling = np.percentile(f[use], 88) + 2.35
        floor = np.percentile(f[use], 12) - 2.05
        for _, b, e in a.stage.t:
            ids = np.flatnonzero(use[b:e]) + b
            if not len(ids) or not np.any(pitch[ids]):
                continue
            nominal = f[ids] + d.pitch[ids]
            hi = max(0.85, ceiling - np.median(nominal))
            lo = max(1.30, np.median(nominal) - floor)
            space = np.where(add[ids] >= 0.0, hi, lo)
            add[ids] = space * np.tanh(add[ids] / space)
            # Bound the energy cost of signaling a soft request near the
            # edge of phonation, keeping some tension through its release.
            lost = pitch[ids] - add[ids]
            gain[ids] += 0.18 * lost
        gain = np.where(db < 0.0, np.maximum(gain, 0.72 * db), gain)
    y = d.pitch
    if channel in ("all", "pitch"):
        b = bounded(y, add, -3.8, 4.5)
        groups, lo, hi = intonation.limits(c, a.stage.t, [w["tone"] for w in a.words])
        y = np.clip(intonation.ordered(b, groups), lo, hi)
    power = d.power
    if channel in ("all", "power"):
        power = bounded(power, gain * np.where(use, 1.0, 0.54), -8.5, 7.6)
    if channel not in ("all", "source"):
        return replace(d, pitch=y, power=power)
    return replace(
        d,
        pitch=y,
        power=power,
        press=bounded(d.press, 0.86 * p + 0.46 * proj + 0.16 * support, -0.83, 1.0),
        leak=bounded(d.leak, 0.75 * leak - 0.14 * support, -0.18, 0.94),
        smile=bounded(d.smile, 0.43 * proj, -0.55, 1.12),
        jaw=bounded(d.jaw, 0.72 * jaw + 0.20 * support, -0.60, 0.85),
        grain=bounded(d.grain, 0.31 * shake + 0.30 * rough, 0.0, 0.85),
    )
