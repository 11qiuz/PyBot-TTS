"""W6b. Direct interventions on the glottal pulse. No control other than Rd or paired scalar power."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from ..c0_dynamics.control import DB
from . import pressure_test, pressure, corpus, source, body, channels, comparison
from .freeze import lock

NAME = "pulse_test"
MODES = ("normal", "mean", "flat", "reverse", "soft", "held", "matched")
PAIRS = tuple(
    (p + a, p + b)
    for p in ("", "w3_")
    for a, b in (
        ("flat", "normal"),
        ("mean", "normal"),
        ("reverse", "normal"),
        ("held", "normal"),
        ("matched", "normal"),
        ("soft", "normal"),
    )
)
TESTS = tuple(
    (p + a, p + "normal", k)
    for p in ("", "w3_")
    for a, k in (
        ("flat", "fixed_low_harmonic"),
        ("flat", "bands_color"),
        ("mean", "bands_joint"),
        ("reverse", "bands_joint"),
        ("held", "bands_level"),
        ("matched", "bands_color"),
        ("matched", "fixed_low_harmonic"),
    )
)


def verify(record=False):
    return lock(
        NAME,
        {"a": pressure_test.verify()},
        ("pulse_test",),
        record=record,
        observed=(corpus.CACHE / NAME).exists(),
    )


def intervene(src, key):
    if key not in MODES:
        raise ValueError(key)
    if key == "normal":
        return src
    c = src.control.copy()
    v = c.voiced
    if key in ("flat", "matched"):
        c.rd[v] = 1.0
    if key == "mean":
        c.rd[v] = c.rd[v].mean()
    if key == "soft":
        c.rd[v] = np.minimum(c.rd[v] + 0.26, 1.90)
    if key == "reverse":
        for a, b in np.flatnonzero(np.diff(np.r_[False, v, False])).reshape(-1, 2):
            c.rd[a:b] = c.rd[a:b][::-1].copy()
        if not np.array_equal(np.sort(c.rd), np.sort(src.control.rd)):
            raise ValueError("Bad permutation")
    dst = replace(src, control=c)
    if key in ("matched", "held"):
        # matched: neutral Rd with old level. held: original Rd with the neutral level.
        ref = intervene(src, "flat") if key == "held" else src
        q = pressure.db(pressure.predict(ref)["comb"]) - pressure.db(pressure.predict(dst)["comb"])
        gain = np.exp(DB * np.where(v, channels.within(q, v, 1.0).clip(-5, 5), 0.0))[:, None]
        dst = replace(dst, magnitude_h=dst.magnitude_h * gain, magnitude_n=dst.magnitude_n * gain)
    return dst


def generate(r):
    s = r["seed"]
    c = corpus.load(r, True)
    u = body.control(c, "welt")

    def members(a, prefix):
        return {prefix + k: source.render(intervene(a, k)).normalized for k in MODES}

    return [
        (c, members(source.prepare(c, s), "")),
        (u, members(body.excitation(u, s, "welt"), "w3_")),
    ]


if __name__ == "__main__":
    comparison.cli(NAME, verify, generate, TESTS, PAIRS)
