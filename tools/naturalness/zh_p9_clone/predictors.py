"""Categorical predictors shared by the builder and the trajectory planner.

The outputs are a voiced F0 curve in register-relative semitones, level (dB),
log durations in frames, and two time-aligned curves of level and voicing.
"""

from __future__ import annotations
import numpy as np
from ..zh_p9_trajectory import _F_END, _ON_GROUP, _neighbors
from .features import family, kind

PITCH = slice(0, 16)
LEVEL = 16
RIME = 17
ONSET = 18
N_ON = 12
N_VO = 24
N = N_ON + N_VO
EFFORT = slice(19, 19 + N)
VOICING = slice(19 + N, 19 + 2 * N)
WIDTH = VOICING.stop


def consonant(onset):
    for i, group in enumerate(
        (
            ("b", "d", "g"),
            ("p", "t", "k"),
            ("zh", "j", "z"),
            ("ch", "q", "c"),
            ("f", "s", "x", "h", "sh"),
            ("l", "m", "n", "r"),
        ),
        1,
    ):
        if onset in group:
            return i
    return 7


def uninterrupted(t):
    return _neighbors(t[:-1], t[1:]) & (t["pause"][:-1] < 35.0) & (t["prev_pause"][1:] < 35.0)


class Context:
    def __init__(self, tone, onset, final, hanzi, brk, start, end, pos, tail, punct):
        self.tone = tone.astype(int)
        self.onset = onset
        self.final = final
        self.hanzi = hanzi
        self.punct = punct
        self.kind = np.array([kind(o) for o in onset])
        self.bg = brk.astype(int).clip(0, 4)
        self.start = start
        self.end = end
        self.pos = pos
        self.tail = tail
        self.num = pos + tail + 1
        self.phase = pos / np.maximum(1, pos + tail)
        self.q = (np.isin(punct, ["？", "?"])).astype(int)
        self.exclamation = np.isin(punct, ["！", "!"]).astype(int)
        self.period = np.isin(punct, ["。", "."]).astype(int)
        self.next = np.where(end, 0, np.roll(self.tone, -1))
        self.prev = np.where(start, 0, np.roll(self.tone, 1))
        self.after_v = np.where(end, 0, np.roll(self.kind, -1))
        self.before_v = np.where(start, 0, np.roll(self.kind, 1))
        self.x0 = np.where(start, 0, np.roll(self.prev, 1))
        self.x4 = np.where(end, 0, np.roll(self.next, -1))
        self.before_brk = np.where(start, 3, np.roll(np.minimum(3, self.bg), 1))
        self.end_group = np.array([_F_END.get(s, s) for s in final])
        self.next_on = np.where(end, "#", np.roll(onset, -1))
        self.before_f = np.where(start, "#", np.roll(self.end_group, 1))
        self.o_grp = np.array([_ON_GROUP.get(s, 5) for s in onset])
        self.weak = np.isin(
            hanzi, list("的得地个着是在呢啊吗么了就都可没他她我你们和与而于也再还不让吧")
        ) | (self.tone == 5)
        self.rel = np.minimum(pos, 4) * 5 + np.minimum(tail, 4)
        last = np.minimum(np.arange(len(tone)) + tail, len(tone) - 1)
        self.clause = np.where(
            self.q[last], 1, np.where(self.exclamation[last], 2, np.where(self.period[last], 3, 0))
        )

    @classmethod
    def learned(cls, t):
        adjacent = uninterrupted(t)
        start = np.r_[True, ~adjacent]
        end = np.r_[~adjacent, True]
        k = np.arange(len(t))
        pos = k - np.maximum.accumulate(np.where(start, k, 0))
        tail = np.minimum.accumulate(np.where(end, k, len(t))[::-1])[::-1] - k
        return cls(
            t["tone"], t["onset"], t["final"], t["hanzi"], t["break"], start, end, pos, tail, t["punct"]
        )

    @classmethod
    def phrase(cls, words):
        def a(f):
            return np.asarray([w[f] for w in words])

        p = np.arange(len(words))
        q = p[::-1]
        return cls(
            a("tone"),
            a("onset"),
            a("final"),
            a("hanzi"),
            a("prosodic_break"),
            p == 0,
            q == 0,
            p,
            q,
            a("punct_after"),
        )

    def terms(self):
        t = self.tone
        # Each row is an explicit category or interaction in a least-squares
        # model. No neural network, recognizer, or synthesis-time fitting.
        yield "tone", t, 5.0
        yield "after", self.next, 3.0
        yield "before", self.prev, 3.0
        yield "tone pairs left", self.prev * 10 + t, 2.0
        yield "tone pairs right", t * 10 + self.next, 2.0
        yield "three", self.prev * 100 + t * 10 + self.next, 0.91
        yield "next two", self.next * 10 + self.x4, 0.91
        yield "past two", self.x0 * 10 + self.prev, 0.91
        yield "adj close", t * 100 + self.next * 10 + self.after_v, 1.16
        yield "adj start", self.prev * 100 + t * 10 + self.kind, 1.16
        yield "syllable", self.rel, 1.3
        yield "phrase length", np.minimum(18, self.num), 1.0
        yield "mood", self.clause, 2.0
        yield "terminal tone", self.clause * 100 + t * 10 + np.minimum(self.tail, 3), 0.75
        yield "position", np.rint(self.phase * 6).astype(int), 1.0
        yield "position by tone", np.rint(self.phase * 6).astype(int) * 10 + t, 1.0
        yield "weak", self.weak.astype(int) * 10 + t, 1.1
        yield "before", self.before_brk + t * 10, 1.25
        yield "after", self.bg + t * 10, 1.45
        yield "break", self.bg + self.before_brk * 10, 1.7
        yield "tones left break", self.prev * 100 + t * 10 + self.before_brk, 0.94
        yield "tones right break", self.bg * 100 + t * 10 + self.next, 0.94
        yield "onset groups", self.o_grp * 10 + t, 1.23
        yield "next onset groups", self.after_v * 10 + t, 1.07
        yield "onset", self.onset, 2.0
        yield "final", self.final, 2.0
        yield "preceding final", self.before_f, 1.0
        yield "following onset", self.next_on, 1.0
        yield "final group", self.end_group, 1.0
        yield "final x height", np.char.add(self.end_group, t.astype("U1")), 0.75
        yield "rime x terminal", np.char.add(self.final, self.end.astype(int).astype("U1")), 1.07
        yield "final x kind", np.char.add(self.final, self.kind.astype("U1")), 0.82
        yield "onset x boundary", np.char.add(self.onset, self.start.astype(int).astype("U1")), 1.1
        yield "final x onset", np.char.add(self.end_group, np.char.add("-", self.next_on)), 0.85


class Predictors(Context):
    def expand(self):
        n = len(self.tone)
        idx = np.arange(n)

        def groups(k):
            front = self.start | (self.before_brk >= k)
            last = self.end | (self.bg >= k)
            previous = np.maximum.accumulate(np.where(front, idx, 0))
            next_ = np.minimum.accumulate(np.where(last, idx, n - 1)[::-1])[::-1]
            a = np.minimum(idx - previous, 6)
            b = np.minimum(next_ - idx, 6)
            return a, b, np.minimum(7, next_ - previous + 1)

        self.wl, self.wr, self.wn = groups(1)
        self.fl, self.fr, self.fn = groups(2)
        self.families = np.array([family(ch) for ch in self.hanzi])
        self.head = np.minimum(self.wl, 2) * 3 + np.minimum(self.wr, 2)
        self.foot = np.minimum(self.fl, 4) * 5 + np.minimum(self.fr, 4)
        self.consonant = np.array([consonant(o) for o in self.onset])
        self.nxt = np.where(self.end, 0, np.roll(self.consonant, -1))
        self.last_type = np.where(self.end, 0, np.roll(self.weak.astype(int) + 1, -1))
        return self

    def terms(self):
        yield from super().terms()
        self.expand()
        t = self.tone
        C = self.consonant
        yield "id", self.hanzi, 1.14
        yield "next character", np.where(self.end, "$", np.roll(self.hanzi, -1)), 0.82
        yield "previous character", np.where(self.start, "^", np.roll(self.hanzi, 1)), 0.81
        yield "class", self.families, 1.63
        yield "previous class", np.where(self.start, "^", np.roll(self.families, 1)), 1.12
        yield "next class", np.where(self.end, "$", np.roll(self.families, -1)), 1.22
        yield "type pair", np.char.add(np.char.add(self.families, "/"), t.astype("U1")), 1.25
        yield "class and left/right", np.char.add(
            np.char.add(self.families, "/"), self.head.astype("U1")
        ), 1.0
        yield "word length", self.wn, 1.12
        yield "position in word", self.head, 1.57
        yield "position word and tone", t * 10 + self.head, 1.12
        yield "foot length", self.fn, 1.17
        yield "position in foot", self.foot, 1.32
        yield "maximum foot length", np.minimum(3, self.fl) * 100 + np.minimum(self.fr, 3) * 10 + t, 0.9
        yield "kind", C, 1.0
        yield "before coda", self.nxt, 1.9
        yield "closing class", self.nxt * 10 + t, 1.58
        yield "closure and ending", self.nxt * 10 + self.bg, 1.42
        yield "phonetic context", C * 10 + self.nxt, 0.82
        yield "voiced after tone", self.nxt * 100 + t * 10 + self.next, 1.03
        yield "voiced before tone", C * 100 + t * 10 + self.prev, 1.03
        yield "after weight", self.last_type * 10 + self.bg, 1.12
        yield "final tone and word length", self.bg * 100 + self.head * 10 + t, 0.67
        yield "articulation", np.char.add(self.final, C.astype("U1")), 0.90
        yield "after articulation", np.char.add(self.final, self.nxt.astype("U1")), 0.90
        yield "tail", np.char.add(self.final, self.bg.astype("U1")), 0.72


class Regression:
    """Look up each observed category, backing off by skipping unseen terms."""

    def __init__(self, weights, lookup):
        self.weights = weights
        self.table = lookup

    def apply(self, x):
        out = np.zeros((len(x.tone), WIDTH))
        for (_, val, weight), lookup in zip(x.terms(), self.table, strict=True):
            for j, k in enumerate(val):
                ix = lookup.get(k)
                if ix is not None:
                    out[j] += weight * self.weights[ix]
        return out
