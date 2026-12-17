"""Optional local Mandarin surface-tone targets, separate from speaking intent.

The caller can choose a reading for a chain of third tones or keep the
existing planner. Explicit tones have priority. A correction replaces the
old pitch contour at a listed nucleus only and is reported in the receipt.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..harmonic_study import mixture, performance as pf
from ..source_study import ear, acting
from . import syllable as sy

POLICIES = ("off", "level", "surface", "groups", "boundary")


@dataclass(frozen=True, order=True)
class Mark:
    unit: int
    tone: int

    def __post_init__(self):
        if (
            type(self.unit) is not int
            or self.unit < 1
            or type(self.tone) is not int
            or not 1 <= self.tone <= 4
        ):
            raise ValueError("指定声调时使用从 1 开始的单元号和 1–4 声")


def underlying(words, units):
    out = []
    for q, u in zip(words, units, strict=True):
        if (str(u["hanzi"]), str(u["pinyin"])) != (q["hanzi"], q["pinyin"]):
            raise ValueError("原字和本调规划不一致")
        out.append(dict(q, lexical_tone=int(u["lexical_tone"])))
    return out


def runs(words):
    start = None
    for i, w in enumerate(words):
        if w["lexical_tone"] == 3 and w["tone"] in (2, 3):
            if start is None:
                start = i
        elif start is not None:
            yield start, i
            start = None
        if start is not None and (w["punctuation"] or w["pause"] >= 35):
            yield start, i + 1
            start = None
    if start is not None:
        yield start, len(words)


def chunks(words, start, end, policy):
    """A small alternative set, not a claim about a unique pronunciation.

    Pairs from the right leave at most one group of three. The second
    candidate prefers the same number of groups at existing word breaks.
    """
    n = end - start
    if n < 4:
        return (n,)
    if n % 2 == 0:
        return (2,) * (n // 2)
    candidates = [(2,) * i + (3,) + (2,) * ((n - 3) // 2 - i) for i in range((n - 1) // 2)]
    if policy == "groups":
        return candidates[0]

    def cost(groups):
        return sum(not words[start + k - 1]["word_end"] for k in np.cumsum(groups)[:-1])

    return min(candidates, key=cost)


def decisions(words, policy, marks=()):
    if policy not in POLICIES:
        raise ValueError("未知字调模式")
    changes = {}
    if policy != "off":
        for i, w in enumerate(words):
            if w["tone"] == 1:
                changes[i] = (1, "level")
    if policy in ("surface", "groups", "boundary"):
        for start, end in runs(words):
            if end - start < 4:
                continue
            if policy == "surface":
                for i in range(start, end - 1):
                    changes[i] = (words[i]["tone"], "surface")
            else:
                i = start
                for n in chunks(words, start, end, policy):
                    for u in range(i, i + n):
                        if u < end - 1:
                            changes[u] = (3 if u == i + n - 1 else 2, policy)
                    i += n
    seen = set()
    for m in marks:
        if not isinstance(m, Mark) or m.unit > len(words) or m.unit in seen:
            raise ValueError("指定的声调位置重复或超出正文")
        seen.add(m.unit)
        changes[m.unit - 1] = (m.tone, "explicit")
    return dict(sorted(changes.items()))


def targets(tone, kind, reg, current, underlying, ids):
    f = current[ids]
    center = np.median(f)
    effort = np.clip(np.median(f - underlying[ids]), -1.75, 1.75)
    accent = 0.44 * effort
    if tone == 1:
        n = max(2, len(ids) // 4)
        start = np.median(f[:n])
        end = np.median(f[-n:])
        if kind == "level":
            if abs(end - start) < 0.82 and np.ptp(f) < 1.95:
                return None
            return center + np.array(sy.GESTURE["flat"])
        return reg + accent + np.array(sy.GESTURE["high"])
    shape = sy.GESTURE[{2: "rise", 3: "low", 4: "down"}[tone]]
    return reg + accent + np.array(shape)


def ramp(p, shift, voiced, rate=0.62):
    """Enforce a rate limit inside each voiced island without moving a neighbour.

    d(i,j) is the sum of edge limits on the chain. The minorant of z is
    min_j z[j]+d(i,j). Its negative on -z is the majorant. Both can be
    computed with prefix and suffix minima. The old contour is feasible,
    so the interval between it and the proposed edit is feasible too.
    """
    if p.shape != shift.shape or p.shape != voiced.shape or not 0.0 < rate <= 3.0:
        raise ValueError("Bad rate bound")
    out = np.zeros_like(shift)
    for a, b in np.flatnonzero(np.diff(np.r_[False, voiced, False])).reshape(-1, 2):
        if not np.any(shift[a:b]):
            continue
        old = p[a:b]
        step = np.maximum(abs(np.diff(old)), rate)
        t = np.r_[0.0, np.cumsum(step)]

        def below(z):
            left = np.minimum.accumulate(z - t) + t
            right = np.minimum.accumulate((z + t)[::-1])[::-1] - t
            return np.minimum(left, right)

        proposed = old + shift[a:b]
        smooth = 0.5 * (below(proposed) - below(-proposed))
        lower = -below(-np.minimum(old, proposed))
        upper = below(np.maximum(old, proposed))
        y = np.clip(smooth, lower, upper)
        if np.any(lower > upper + 1.0e-8) or np.any(abs(np.diff(y)) > step + 1.0e-8):
            raise ValueError("Unreachable pitch curve")
        out[a:b] = y - old
    out[(shift == 0.0) | (abs(out) < 1.0e-10)] = 0.0
    return out


def revise(a, item, words, policy="off", marks=(), *, continuous=True):
    """Return the corrected speech plan and a complete list of substitutions."""
    choices = decisions(words, policy, marks)
    if not choices:
        return item, []
    c = item.src.control
    source = a.plan.control
    reg = ear.st(np.median(source.f0_hz[source.voiced]))
    f = ear.st(c.f0_hz)
    before = ear.st(pf.interp(source.f0_hz, item.pos))
    shift = np.zeros(len(f))
    records = []
    for i, (tone, why) in choices.items():
        try:
            ids = sy.active(item, i)
        except ValueError:
            if why == "explicit":
                raise ValueError(f"第 {i+1} 个韵母有声区不足，无法指定声调") from None
            records.append(dict(unit=i + 1, tone=tone, reason=why, applied=False))
            continue
        target = targets(tone, why, reg, f, before, ids)
        if target is None:
            continue
        d = np.zeros(len(f))
        plan = np.interp(np.linspace(0.0, 1.0, len(ids)), np.linspace(0.0, 1.0, 5), target)
        d[ids] = np.clip(plan - f[ids], -10.0, 7.0)
        factor = 1.0 if why in ("level", "explicit") else 0.92
        move = factor * gaussian_filter1d(d, 1.13)[ids]
        # Keep a bounded physical register while allowing an intended
        # restoration of a significantly different syllable tone.
        low = max(59.0, 0.535 * 102.0 * np.exp2(reg / 12.0))
        high = min(560.0, max(178.0, 1.61 * 102.0 * np.exp2(reg / 12.0)))
        goal = np.clip(
            f[ids] + move, np.minimum(ear.st(low), f[ids]), np.maximum(ear.st(high), f[ids])
        )
        shift[ids] = goal - f[ids]
        word = words[i]
        records.append(
            dict(
                unit=i + 1,
                character=word["hanzi"],
                before=word["pinyin"],
                after=word["pinyin"][:-1] + str(tone),
                reason=why,
                tone=tone,
                applied=True,
                low=float(np.min(shift[ids])),
                high=float(np.max(shift[ids])),
            )
        )
    if not np.any(shift):
        return item, records
    if continuous:
        shift = ramp(f, shift, c.voiced)
        for r in records:
            if r["applied"]:
                ids = sy.active(item, r["unit"] - 1)
                r["low"] = float(np.min(shift[ids]))
                r["high"] = float(np.max(shift[ids]))
    if not np.any(shift):
        return item, records
    src = acting.retune(item.src, shift)
    keep = shift == 0.0
    for k in ("magnitude_h", "magnitude_n"):
        getattr(src, k)[keep] = getattr(item.src, k)[keep]
    if not np.array_equal(src.control.f0_hz[keep], c.f0_hz[keep]):
        raise ValueError("Unrelated tone changed")
    if not np.allclose(mixture.power(src), mixture.power(item.src), rtol=1e-7, atol=1e-15):
        raise ValueError("Radiated energy changed")
    return replace(item, src=src), records
