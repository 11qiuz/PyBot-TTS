"""W19d. Synthesize paired text readings with no target timing or observed excitation."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from . import (
    body,
    coupling_fit,
    movement,
    movement_fit,
    acoustic_path,
    budget_test,
    lingual,
    source,
)

Gains = acoustic_path.Gains
BASE = Gains(1.0)
DYNAMIC = Gains(1.0, 0.8, 0.5, 0.66)


@dataclass(frozen=True)
class Trial:
    mode: str = "unchanged"
    gains: Gains = BASE
    size: str = "extended"
    engine: str = "base"


TRIALS = {
    "w3": Trial(),
    "normal": Trial(engine="normal"),
    "bands": Trial(engine="bands"),
    "twin": Trial(engine="twin"),
    **{
        k: Trial(k)
        for k in (
            "typical",
            "least",
            "balanced",
            "limit",
            "common",
            "flex",
            "inverse",
            "difference",
        )
    },
    "small": Trial("flex", size="short"),
    "compact": Trial("balanced", size="short"),
    "level": Trial("flex", Gains(1.0, 0.8)),
    "air": Trial("flex", Gains(1.0, 0.8, 0.0, 0.66)),
    "pitch": Trial("flex", Gains(1.0, 0.8, 0.5)),
    "joint": Trial("flex", DYNAMIC),
    "full": Trial("flex", DYNAMIC, engine="twin"),
    "center": Trial("balanced", DYNAMIC, engine="twin"),
}


def step(q, mode, size="extended"):
    model = coupling_fit.load(size)
    if mode in movement.KINDS:
        return movement.deviation(q, model, movement_fit.load(size)[mode])
    return model.deviation(q, mode)


def control(u, features, trial):
    if trial.mode == "unchanged":
        return u
    d = step(features, trial.mode, trial.size)
    return acoustic_path.realize(u, d, trial.gains)


def synthesis(u, features, s, trial):
    c = control(u, features, trial)
    src = body.excitation(c, s, "welt")
    return budget_test.render(src, trial.engine)


def prepare(c, w, b):
    u = body.control(c, "welt")
    spans = lingual.project(b, c)
    return u, acoustic_path.source(u, w, spans)


def infer(c, s, w, b, k="full"):
    u, q = prepare(c, w, b)
    return synthesis(u, q, s, TRIALS[k])


def panel(c, s, w, b):
    u, q = prepare(c, w, b)
    waves = {k: synthesis(u, q, s, opt) for k, opt in TRIALS.items()}
    if not np.array_equal(waves["w3"], source.render(body.excitation(u, s, "welt")).normalized):
        raise ValueError("Old synthesis changed")
    return u, waves
