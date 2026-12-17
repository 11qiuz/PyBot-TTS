"""W59. Allocate the extra effort of an explicit Mandarin focus across its rime.

Keep E25's intent. Compute the marginal lift relative to a second, unmarked
symbolic reading. No audio or pitch measurement enters this calculation.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from . import acting, score, direction

ARMS = (
    "plain",
    "full",
    "bend",
    "tail",
    "hold",
    "gain",
    "combined",
    "redirect",
    "gentle",
    "protected",
)


@dataclass(frozen=True)
class Change:
    index: int
    focus: float
    weak: bool
    excess: float
    held: float
    level: float


@dataclass(frozen=True)
class Read:
    plan: score.Notes
    neutral: score.Notes
    original: direction.Direction
    plain: direction.Direction
    changes: tuple
    amount: float


def unmarked(parts):
    return [replace(q, marks=tuple(replace(m, focus=0) for m in q.marks)) for q in parts]


def prepare(a, parts, *, amount=1.0, state=None):
    plan = score.plan(a, parts, state)
    full = direction.notes(a, plan, amount=amount)
    marks = [m for q in parts for m in q.marks]
    if not any(m.focus for m in marks) or amount == 0.0:
        return Read(plan, plan, full, full, (), amount)
    other = score.plan(a, unmarked(parts), state)
    plain = direction.notes(a, other, amount=amount)
    c = a.plan.control
    hz = np.where(c.voiced, c.f0_hz, 102.0)
    sem = 12.0 * np.log2(hz / 102.0)
    # Soft budget in the actor's own register. Constrain only additional
    # upward movement caused by stars, not the tone or emotion underneath.
    ceiling = np.percentile(sem[c.voiced], 85) + 0.70
    changes = []
    for i, m in enumerate(marks):
        if not m.focus:
            continue
        _, b, e = a.stage.t[i]
        ids = np.flatnonzero(c.voiced[b:e]) + b
        if not len(ids):
            continue
        focus = 0.5 * m.focus
        weak = (
            i > 0
            and marks[i - 1].focus > 0
            and not a.words[i - 1]["punctuation"]
            and a.words[i]["tone"] == 5
        )

        def extra(q):
            return 0.52 * np.logaddexp(0.0, (np.median(sem[ids] + q.pitch[ids]) - ceiling) / 0.52)

        lost = float(np.clip(0.91 * (extra(full) - extra(plain)), 0.0, 2.6 * focus * amount))
        # Log duration and dB budgets apply to nuclei only. Avoid a second
        # compensating accent on a weak tail (e.g. the last 星 of 星星).
        held = min(0.15, 0.068 * lost) if not weak else 0.0
        level = (
            min(0.87, 0.44 * lost, float(max(0.0, 4.35 - np.median(full.power[ids]))))
            if not weak
            else 0.0
        )
        changes.append(Change(i, focus, weak, lost, held, level))
    return Read(plan, other, full, plain, tuple(changes), amount)


def fields(a, r, which):
    if which not in ARMS:
        raise ValueError("Unknown focus path")
    d = r.original
    if which == "plain":
        return r.plain
    if which == "full" or not r.changes:
        return d
    p, g, t, press, smile = (q.copy() for q in (d.pitch, d.power, d.clock, d.press, d.smile))
    use_tail = which in ("tail", "combined", "redirect", "gentle", "protected")
    use_hold = which in ("hold", "redirect", "gentle", "protected")
    use_gain = which in ("gain", "redirect", "gentle", "protected")
    for q in r.changes:
        _, b, e = a.stage.t[q.index]
        ids = np.arange(b, e)
        u = (ids + 0.5 - b) / max(1, e - b)
        # Zero outside the rime, with at most 20 ms shoulders. Protect
        # within-tone ordering after all interpolation via acting.command.
        edge = (
            np.sin(np.pi / 2 * np.minimum(1.0, np.minimum(ids + 0.5 - b, e - ids - 0.5) / 4.0))
            ** 2
        )
        body = 0.32 + 0.84 * np.exp(-0.5 * ((u - 0.46) / 0.29) ** 2)
        if which != "tail":
            p[ids] -= edge * q.excess
        if use_hold:
            t[ids] *= np.exp(q.held * body)
        if use_gain:
            g[ids] += q.level * edge * body
        if use_tail and q.weak:
            # Scale only the difference due to the focus. Leave weak tones
            # alone when the user marked the single syllable in isolation.
            reserve = 1.0
            if which == "protected":
                c = a.plan.control
                uids = ids[c.voiced[ids]]
                cycles = np.sum(
                    0.005 * c.f0_hz[uids] * np.exp2(d.pitch[uids] / 12.0) * d.clock[uids]
                )
                reserve = np.clip((cycles - 9.0) / 6.0, 0.0, 1.0)
            for x, y, k in [
                (p, r.plain.pitch, 0.58 * reserve),
                (g, r.plain.power, 0.60 * (0.6 + 0.4 * reserve)),
                (press, r.plain.press, 0.57 * reserve),
            ]:
                x[ids] += k * edge * (y[ids] - x[ids])
            t[ids] *= np.exp(0.55 * reserve * body * np.log(r.plain.clock[ids] / t[ids]))
        if which in ("gentle", "protected"):
            w = min(1.0, q.excess / 1.5)
            press[ids] -= 0.26 * w * edge
            smile[ids] -= 0.28 * w * edge
    return replace(
        d, pitch=p, power=g, clock=t, press=press.clip(-0.83, 1.0), smile=smile.clip(-0.55, 1.12)
    )


def render(a, r, which="redirect", base=None):
    d = fields(a, r, which)
    plan = r.neutral if which == "plain" else r.plan
    return acting.command(a, plan, "full", base=base, d=d, amount=r.amount)
