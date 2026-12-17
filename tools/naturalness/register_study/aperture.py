"""W38b. Change only the aperture of the head-to-tail crossfade on a private planner."""

from __future__ import annotations
from dataclasses import replace
from functools import lru_cache
import numpy as np
from ..c0_dynamics.control import clean, validate
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from . import corpus, extended, joins as j, lingual, inflection as inf, budget_test

WIDTHS = dict(base=0.92, pin=0.10, wide=2.4)


class Plan:
    def __init__(self, base, width):
        self.base, self.width = base, width
        self.request = None

    def plan(self, text, rate=1.0):
        from pybot_cyber_larynx import _reading as rd

        if self.request is not None or not 0 < self.width < 3:
            raise ValueError("Invalid single plan")
        e = self.base.events
        words = rd.spoken_words(e.p.phrasing.plan(text))
        rd.flow.plan(e, text, rd._CONFIG, words=words)
        rd._time_syllables(words)
        u = rd.flow.articulate(
            self.base.path, words, rate * 0.93, p=replace(rd._SELECTION, blend=self.width)
        )
        rd.flow.transfer(e, u, rd._CONFIG)
        self.request = u
        return u


@lru_cache(maxsize=1)
def private():
    from ..cyber_r52.render import Voices, MandarinCloner

    v = Voices()
    engine = MandarinCloner()
    v.engines[MandarinCloner] = engine
    v.voices[MandarinCloner, "welt"] = engine.enroll_dev("welt")
    return v, engine


def make(r, label):
    v, engine = private()
    planner = Plan(engine._planner, WIDTHS[label])
    ask = {k: r[k] for k in ("text", "sp", "seed", "uid")}
    try:
        engine._planner = planner
        y = v.speak("Calibrated", ask)
    finally:
        engine._planner = planner.base
    c = y.ctrl.copy()
    c.n_samples = len(y.wav)
    validate(c)
    if pcm_hash(speech(c, r["seed"])) != pcm_hash(y.wav):
        raise ValueError("Wrong reconstruction")
    q = planner.request
    w, b = extended.plan(r)
    if w != lingual.summary(q):
        raise ValueError("Unexpected unit choices or lengths")
    if label == "base":
        prev = corpus.load(r, True)
        if pcm_hash(y.wav) != pcm_hash(speech(prev, r["seed"])) or not np.array_equal(
            lingual.spans(c, q), b
        ):
            raise ValueError("Changed calibrated output")
    t = lingual.spans(c, q)
    a = inf.initialize(c, r["seed"], w, t)
    src = inf.adjusted(a, w, inf.TRIALS["base"])
    z = budget_test.render(src, "bands")
    clean()
    row = [
        (np.array(q.spans), j.instruments(q.control, None)),
        (t, j.instruments(c, y.wav)),
        (a.t, j.instruments(src.control, z)),
    ]
    return row, pcm_hash(z)


def points(k):
    items = [x for x in j.words() if x["i"] == k]
    return [
        [(x["j"], x["q"] if x["q"] >= 0 else 0.47) for x in items if (x["q"] >= 0) == is_seam]
        for is_seam in (True, False)
    ]


def local(t, obs, sites):
    at = [t[u, 1] + q * max(0, t[u, 2] - t[u, 1] - 1) for u, q in sites]
    return np.stack([j.distances(obs, p) for p in at])


def measured(k, groups):
    r = j.matching.train_rows()[k]
    row = {}
    identity = {}
    for label in WIDTHS:
        obs, identity[label] = make(r, label)
        if label == "base":
            old = obs
        vals = {}
        for name, (t, x), (u, prev) in zip(j.STAGES[:3], obs, old, strict=True):
            vals[name + "_movement"] = float(abs(t - u).mean() * 5.0)
            for g, sites in zip(("cut", "sham"), groups, strict=True):
                if not sites:
                    continue
                data = local(t, x, sites)
                base = local(u, prev, sites)
                for m, d in zip(
                    ("mean", "shift"), (data.mean(0), abs(data - base).mean(0)), strict=True
                ):
                    vals.update(
                        {f"{name}_{g}_{m}_{q}": float(v) for q, v in zip(j.CODES, d, strict=True)}
                    )
        row[label] = vals
    return dict(
        uid=r["uid"],
        part=r["part"],
        sp="welt",
        counts=[len(x) for x in groups],
        pcm=identity,
        scores=row,
    )
