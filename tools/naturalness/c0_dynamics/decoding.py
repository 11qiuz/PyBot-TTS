"""Research-only output controls and predeclared alternatives. Does not modify the runtime."""

from __future__ import annotations
from dataclasses import replace

import numpy as np

from . import peak
from .control import load
from .encoding import read, thin, truncate
from .excitation import generate
from .expected import calculate
from .intervention import PAD, pad, runs
from .inverse import Decoder, Rule, BASIS
from .lattice import approximate
from .moment_fit import METHODS, predict
from .moments import read_controls, Moments
from .power import change, correction, estimate
from .render import speech

STEPS = 4
RATIO_STEPS = 2
EXTRA = 47271


def final(engine, target, *, rule=Rule(), steps=STEPS, ratios=RATIO_STEPS):
    """Regenerate sound adaptively. No waveform target enters this procedure."""
    for result in engine.run(target, steps=steps, rule=rule, ratios=ratios):
        pass
    return result


def make(c, seed, guard=PAD):
    return Decoder(pad(c) if guard else c, seed, pad=guard, observe=peak.from_emission)


def infer(ctrl, seed, speaker="transfer", *, method="dynamic", guard=0):
    """Text-compatible route supplied only with the existing acoustic control."""
    target = predict(calculate(ctrl), speaker, method=method)
    return final(make(ctrl, seed, guard), target)[0]


def reverse_voice(m, c):
    """Preserve marginals and adjacent absolute differences inside each run."""
    y = m.rho.copy()
    for a, b in runs(c.voiced):
        y[a:b] = m.rho[a:b][::-1]
    return Moments(m.db, y)


def reroll(engine, gains, seed):
    """Keep gains fixed, with a fresh seed for all excitation channels."""

    def expand(x):
        return np.pad(x, ((engine.pad, engine.pad), (0, 0))) @ BASIS.T

    h, n = gains
    return generate(replace(engine.src, seed=int(seed)), expand(h), expand(n)).normalized


def calibrated_variants(r):
    """Only the frozen full-dimensional controls. No source-side extension read."""
    c = load(r)
    s = r["seed"]
    q = pad(c)
    engine = make(c, s)
    if not np.array_equal(engine.initial.normalized, speech(q, s)):
        raise ValueError("Split renderer does not reproduce R5.2")
    yield "base", engine.initial.normalized
    yield "seed", speech(q, s + EXTRA)
    yield "budget", speech(change(q, correction(estimate(q))), s)
    features = calculate(c)
    for name in METHODS:
        target = predict(features, r["sp"], name)
        yield name, final(engine, target)[0]
    yield "inferred_power", final(engine, predict(features, r["sp"]), rule=Rule(correlation=False))[
        0
    ]
    for keep in (64, 40):
        ctrl = truncate(c, keep)
        alt = make(ctrl, s)
        yield f"d{keep}", alt.initial.normalized
        target = predict(calculate(ctrl), r["sp"], keep=keep)
        yield f"d{keep}_inferred", final(alt, target)[0]
        lattice = approximate(c, keep)
        knots = make(lattice, s)
        yield f"h{keep}", knots.initial.normalized
        expect = predict(calculate(lattice), r["sp"], keep=f"h{keep}")
        yield f"h{keep}_inferred", final(knots, expect)[0]


def extended_variants(r):
    """Variants which also require extra, phase-free analysis statistics."""
    c, m = read(r)
    s = r["seed"]
    engine = make(c, s)
    y, h, n = final(engine, m)
    yield "joint", y
    yield "reroll", reroll(engine, (h, n), s + EXTRA)
    yield "reseed", final(make(c, s + EXTRA), m)[0]
    yield "diagonal", final(engine, m, rule=Rule(joint=False))[0]
    yield "reverse", final(engine, reverse_voice(m, c))[0]
    yield "power", final(engine, m, rule=Rule(correlation=False))[0]
    yield "repeat", final(engine, Moments(engine.start.db, m.rho))[0]
    yield "thin20", final(engine, thin(m, 4))[0]
    yield "fixed", final(Decoder(pad(c), s, pad=PAD), read_controls(r))[0]
    yield "d40_measured", final(make(truncate(c, 40), s), m)[0]
    yield "h40_measured", final(make(approximate(c, 40), s), m)[0]
    alt, new = read(r, alternate=True)
    if np.array_equal(alt.f0_hz, c.f0_hz):
        yield "period_joint", y
    else:
        yield "period_joint", final(make(alt, s), new)[0]
