"""Interventions on the allocation of generated periodic and turbulent excitation."""

from __future__ import annotations
from dataclasses import dataclass, replace
from itertools import product
import numpy as np
from ..c0_dynamics.excitation import prepare
from ..register_study import (
    register,
    calibrate,
    body,
    pressure,
    legato,
    inflection,
    expression,
    spoken,
    performance as pf,
    acoustic_path as ap,
    recital,
)

KEYS = ("rotation", "bap", "tint", "diffusion")
ARMS = tuple("".join(t) for t in product("01", repeat=4))
FULL = "1111"
BARE = "0000"
DRY = "1110"


def ratio(src):
    return np.arctan2(src.magnitude_n, src.magnitude_h)


def power(src):
    return pressure.predict(src)["comb"]


def redistribute(plan, theta, want=None):
    """Use the original bin radii up to a scalar per frame to compensate LF and HP."""
    h, n = plan.magnitude_h, plan.magnitude_n
    if (
        theta.shape != h.shape
        or not np.isfinite(theta).all()
        or theta.min() < 0
        or theta.max() > np.pi / 2
    ):
        raise ValueError("Invalid harmonic/air allocation")
    per = np.hypot(h, n)
    v = plan.control.voiced
    a = h.copy()
    b = n.copy()
    a[v] = per[v] * np.cos(theta[v])
    b[v] = per[v] * np.sin(theta[v])
    if want is None:
        want = power(plan)
    result = legato.power(replace(plan, magnitude_h=a, magnitude_n=b), want)
    verify(plan, result, want)
    return result


def verify(plan, result, want):
    if result.control is not plan.control or result.seed != plan.seed:
        raise ValueError("Changed controls")
    if not np.allclose(power(result), want, rtol=2.0e-8, atol=2.0e-16):
        raise ValueError("Radiated energy changed")
    old = np.hypot(plan.magnitude_h, plan.magnitude_n)
    new = np.hypot(result.magnitude_h, result.magnitude_n)
    scale = new.sum(1) / old.sum(1).clip(1.0e-30)
    if not np.allclose(new, old * scale[:, None], rtol=1.0e-10, atol=2.0e-15):
        raise ValueError("Bin radius changed")
    v = plan.control.voiced
    if not np.array_equal(result.magnitude_n[~v], plan.magnitude_n[~v]):
        raise ValueError("Unvoiced noise budget changed")


@dataclass(frozen=True)
class Setup:
    stage: object
    plan: object
    want: np.ndarray
    earlier: tuple
    words: list


def setup(c, seed, w, b):
    a = inflection.initialize(c, seed, w, b)
    plan = inflection.adjusted(a, w, inflection.TRIALS["base"])
    u, t = a.anchor, a.t
    p = recital.BASE
    q = ap.source(u, w, t)
    change = spoken.step(q, p.move)
    e = expression.predict(u, w, t)
    earlier = []
    for strength in (0.0, 0.42):
        y = ap.realize(u, change, ap.Gains(1.0, 0.0, 0.0, strength))
        y = expression.pitch(y, e, p.pitch)
        x, d = pf.phonation(w, t, y, e, p)
        earlier.append((prepare(x, seed), d))
    return Setup(a, plan, power(plan), tuple(earlier), w)


def in_place(a, key):
    """Recompute the chosen W1, W19, W25, W20 components on a single W28 clock."""
    if key not in ARMS:
        raise ValueError("Unknown mixture")
    rot, bap, tint, diff = map(int, key)
    p = replace(recital.BASE, air=tint * recital.BASE.air, exhale=diff * recital.BASE.exhale)
    src, d = a.earlier[bap]
    r = register.apply(src, calibrate.load("welt"), "joint" if rot else "harmonic")
    r = body.adjust(r, body.load("welt"))
    out = pf.settle(r, a.words, a.stage.t, p)
    out = expression.apply(out, d, p.release, p.exhale)
    for name in ("f0_hz", "rd", "log_env", "voiced"):
        if not np.array_equal(getattr(a.plan.control, name), getattr(out.control, name)):
            raise ValueError("Unexpected change in " + name)
    return out


def select(a, key):
    raw = in_place(a, key)
    if key == FULL:
        for k in ("magnitude_h", "magnitude_n"):
            if not np.array_equal(getattr(a.stage.src, k), getattr(raw, k)):
                raise ValueError("W28 plan reconstruction failed")
        return a.plan
    if key == DRY:
        old = inflection.adjusted(replace(a.stage, src=raw), a.words, inflection.TRIALS["base"])
        dry = legato.power(old, a.want)
        # Old dry has an otherwise identical command. Retain the exact historical PCM.
        same = replace(dry, control=a.plan.control)
        verify(a.plan, same, a.want)
        return same
    return redistribute(a.plan, ratio(raw), a.want)
