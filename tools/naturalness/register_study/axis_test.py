"""W5. Native reader versus the deep-male bridge, with and without frequency motion."""

from __future__ import annotations
from . import field_test, corpus, calibrate, body, reader, direct, axis_fit, comparison
from .freeze import lock

NAME = "axis_test"
TESTS = (
    ("moving", "global", "bands_color"),
    ("moving", "reverse", "bands_color"),
    ("moving", "axis", "bands_color"),
    ("moving", "level", "events_color"),
    ("moving", "global", "drift"),
    ("axis", "w3", "spectrum"),
    ("axis", "w3", "low_harmonic"),
    ("axis", "w3", "bands_color"),
    ("moving", "w3", "spectrum"),
    ("moving", "w3", "low_harmonic"),
    ("moving", "w3", "bands_color"),
)
PAIRS = tuple(
    ("moving", b) for b in ("axis", "w3", "reverse", "global", "neutral", "guard", "level")
) + (("axis", "w3"), ("level", "w3"), ("axis", "level"))


def verify(record=False):
    return lock(
        NAME,
        {"w4": field_test.verify()},
        ("comparison", "reader", "direct", "axis_fit", "mass", "axis_test"),
        record=record,
        observed=(corpus.CACHE / NAME).exists(),
        extras=(axis_fit.MODEL, axis_fit.META, *(reader.path(r) for r in corpus.rows(sp="welt"))),
    )


def bridge(r):
    a = corpus.load(r, True)
    return body.control(a, "welt"), {"w3": body.infer(a, r["seed"], "welt")}


def generate(r):
    model = axis_fit.load()
    p = calibrate.load("welt")
    a = direct.baseline(reader.load(r, True))
    seed = r["seed"]
    commands = {mode: direct.transform(a, model, mode) for mode in direct.MODES}
    waves = {
        k: direct.sound(commands[k], seed, p)
        for k in ("axis", "level", "global", "moving", "reverse")
    }
    for k in ("guard", "neutral"):
        waves[k] = direct.sound(commands["moving"], seed, p, k)
    return [(commands["axis"], waves), bridge(r)]


if __name__ == "__main__":
    comparison.cli(NAME, verify, generate, TESTS, PAIRS)
