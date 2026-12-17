"""Independent fixed-clock controls for text speech. All inactive by default."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ..articulation_study import bend, spell
from . import sustain, last, burst


@dataclass(frozen=True)
class Options:
    motion: float = 0.0
    aspiration: float = 0.0
    stop: float = 0.0
    support: float = 0.0
    first: float = 0.0

    def __post_init__(self):
        if not all(0.0 <= x <= 1.0 for x in vars(self).values()):
            raise ValueError("Expected articulation strengths between 0 and 1")


def perform(t, words, ids, opt, *, center, delta, cost=None):
    """Only affect the selected rimes and stops. cost=None means no release model."""
    if not isinstance(opt, Options):
        raise TypeError("Unknown controls")
    ids = tuple(ids)
    if (
        len(words) != len(t.spans)
        or len(set(ids)) != len(ids)
        or any(not isinstance(i, (int, np.integer)) or not 0 <= i < len(words) for i in ids)
    ):
        raise ValueError("Bad syllable set")
    src = t
    data = dict(closure=[], air=[], motion=[], protected=[], lift=[])
    if not ids or not any(vars(opt).values()):
        return t, data
    if opt.support and cost is not None:
        src = sustain.protect(src, cost, ids, level=0.75 * opt.support, air=0.84 * opt.support)
        data["protected"] = [int(i) + 1 for i in ids]
    if opt.aspiration:
        src, data["air"] = spell.pronounce(src, words, ids, level=opt.aspiration)
    if opt.stop:
        ks = [k for k in ids if words[k]["onset"] == "d"]
        src, data["closure"] = burst.articulate(src, ks, seal=opt.stop, jet=opt.stop)
    if opt.motion:
        value, used = bend.shape(t, ids, delta, "follow", strength=opt.motion)
        src = bend.apply(src, value)
        data["motion"] = [k + 1 for k in used]
    if opt.first:
        for k in ids:
            if words[k]["tone"] != 1:
                continue
            a, b = src.spans[k, 1:]
            c = src.src.control
            hz = c.f0_hz[a:b][c.voiced[a:b]]
            if len(hz) >= 4 and 12 * np.log2(np.median(hz) / center) < -0.8:
                other = last.lift(src, k, center, opt.first)
                if other is not src:
                    data["lift"].append(int(k) + 1)
                src = other
    if t.spans is not src.spans or t.pos is not src.pos:
        raise ValueError("Unexpected time change")
    return src, data
