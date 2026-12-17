"""Observe the actual conversion, including frame durations. Single-threaded research runs only."""

from __future__ import annotations
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
from ..c0_dynamics.control import HOP, validate
from ..c0_dynamics.public import FIELDS
from ..register_study import scripts, corpus as old
from ..harmonic_study import say
from ..phrase_study import lines, corpus as corp
from . import clocks, study as st


TAPS = ("native", "aligned", "vowel", "blend", "pre", "reflow", "r52")


def observe(sp, uid, voice):
    from pybot_cyber_larynx import _connected as core

    c = {}

    def put(label, z):
        if label in c:
            raise ValueError("Duplicate capture")
        q = z.copy()
        q.n_samples = len(z.voiced) * HOP
        c[label] = validate(q)

    artifacts = {}

    def align(result, args, kw):
        artifacts["planned"] = args[0].control.voiced.copy()
        put("native", kw["native"])
        put("aligned", result.control)

    def vowels(result, args, kw):
        # _vowels updates spectral and breath fields in place, returns a relative pitch.
        put("vowel", args[0].control)

    def blend(result, args, kw):
        put("blend", result)

    def reflow(result, args, kw):
        put("pre", args[0])
        artifacts["duration"] = args[1].copy()
        put("reflow", result)

    def around(fun, callback):
        def wrapper(*args, **kw):
            out = fun(*args, **kw)
            callback(out, args, kw)
            return out

        return wrapper

    if uid == clocks.ORIG:
        r = clocks.origin()
        if sp != "welt":
            raise ValueError("Unknown original")
        text, seed = r["text"], r["seed"]
    else:
        text, seed = corp.TEXTS[uid], st.SEED
    with ExitStack() as stack:
        for f, tap in (
            ("articulate", align),
            ("_vowels", vowels),
            ("_connect", blend),
            ("reflow", reflow),
        ):
            stack.enter_context(patch.object(core, f, around(getattr(core, f), tap)))
        if uid == clocks.ORIG:
            z, words, spans = scripts.from_text(text, seed, say.planner())
        else:
            z, words, spans = lines.compile_text(sp, text, voice)
    put("r52", z)
    if tuple(c) != TAPS:
        raise ValueError("Missing observer")
    if uid == clocks.ORIG:
        expected = old.load(r)
        same = expected.n_samples == z.n_samples and all(
            np.array_equal(getattr(expected, k), getattr(z, k)) for k in FIELDS
        )
    else:
        with np.load(corp.file(sp, uid), allow_pickle=False) as q:
            same = int(q["n"]) == z.n_samples and all(
                np.array_equal(q[k], getattr(z, k)) for k in FIELDS
            )
    if not same:
        raise ValueError("Observed run changed R5.2")
    a, t = clocks.read_plan(sp, uid)
    if not np.array_equal(t, spans) or any(
        any(v[k] != w[k] for k in v) for v, w in zip(words, a.words, strict=True)
    ):
        raise ValueError("Observed plan changed")
    grid = np.array([[w[k] for k in "amb"] for w in words])
    dt = artifacts["duration"]
    ts = np.cumsum(dt)
    pos = np.interp(np.arange(len(c["reflow"].voiced)) + 0.5, ts - 0.5 * dt, np.arange(len(dt)))
    if not np.array_equal(c["pre"].voiced[np.rint(pos).astype(int)], c["reflow"].voiced):
        raise ValueError("Reflow observation failed")
    exact = np.searchsorted(pos, grid - 0.5)
    return a, c, seed, grid, exact, spans, dt, artifacts["planned"]
