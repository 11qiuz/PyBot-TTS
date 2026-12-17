"""Observe the exact chain which makes the Welt timbre from text."""

from __future__ import annotations
import numpy as np
from ..c0_dynamics import excitation as xc
from ..register_study import (
    recital as rec,
    retime,
    body,
    expression,
    inflection as infl,
    acoustic_path as ap,
    performance as perf,
    lingual,
    spoken,
    register,
    calibrate,
    coherent,
)
from ..harmonic_study import mixture as m, flow


def stages(z):
    c = z.fields["r52"]
    w = z.words
    b = z.data["legacy"]
    s = int(z.data["seed"])
    scale = z.data["scale"]
    p = rec.BASE
    u = retime.apply(c, scale)
    t = lingual.project(b, c, scale)
    yield "plain", xc.prepare(u, s)
    action = ap.source(u, w, t)
    e = expression.predict(u, w, t)
    x = ap.realize(u, spoken.step(action, p.move), ap.Gains(1.0, 0.0, 0.0, 0.42))
    yield "motion", xc.prepare(x, s)
    x = expression.pitch(x, e, p.pitch)
    x, e = perf.phonation(w, t, x, e, p)
    raw = xc.prepare(x, s)
    yield "prosody", raw
    voice = register.apply(raw, calibrate.load("welt"))
    yield "register", voice
    src = body.adjust(voice, body.load("welt"), "split")
    yield "body", src
    a = perf.settle(src, w, t, p)
    yield "settle", a
    level = coherent.change(a, p.release * e.db)
    yield "level", level
    release = expression.apply(a, e, p.release, p.exhale)
    yield "release", release
    a = m.setup(c, s, w, b)
    if (
        not np.array_equal(a.stage.src.magnitude_h, release.magnitude_h)
        or not np.array_equal(a.stage.src.magnitude_n, release.magnitude_n)
        or not np.array_equal(a.stage.src.control.f0_hz, release.control.f0_hz)
    ):
        raise ValueError("Conditional effect drift")
    art = infl.ar.apply(
        a.stage.src, w, t, infl.ar.amount(w, a.stage.obs, infl.TRIALS["base"].timbre)
    )
    yield "articulate", art
    yield "adjusted", a.plan
    yield "flow", flow.voice(a, "moving")
