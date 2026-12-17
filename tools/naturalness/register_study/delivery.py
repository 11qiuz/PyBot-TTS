"""W20c. Predict end-of-clause expression on the text clock."""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from . import acoustic_path as ap, expression, body, budget_test, release, spoken, lingual


@dataclass(frozen=True)
class Setting:
    basis: str = ""
    mode: str = "full"
    strength: float = 0.90
    glide: float = 0.76
    diffuse: float = 0.72
    rho: float = 0.0
    arrange: str = "sync"
    engine: str = "base"


TRIALS = {
    "db": Setting(glide=0.0, diffuse=0.0),
    "air": Setting(glide=0.0, strength=0.0),
    "dbair": Setting(glide=0.0),
    "glide": Setting(diffuse=0.0),
    "drive": Setting(),
    "constant": Setting(arrange="constant"),
    "shift": Setting(arrange="shift"),
    "acoustic": Setting(mode="acoustic"),
    "context": Setting(mode="context"),
    "short": Setting(mode="short"),
    "copula": Setting(rho=0.68),
    "fixed": Setting("flex"),
    "linked": Setting("flex", engine="bands"),
    "twin": Setting("flex", engine="twin"),
    "compact": Setting("balanced", engine="twin"),
}
LABELS = ("w3", "w8", "w19", *TRIALS)


def rearrange(c, d, mode):
    if mode == "sync":
        return d
    p = d.absence.copy()
    for v in (c.voiced, ~c.voiced):
        if not v.any():
            continue
        if mode == "shift":
            p[v] = np.roll(p[v], int(v.sum() // 2))
        elif mode == "constant":
            p[v] = np.mean(p[v])
        else:
            raise ValueError(mode)
    return replace(d, absence=p)


def signals(u, q, w, t, s, opt):
    d = rearrange(u, expression.predict(u, w, t, opt.mode), opt.arrange)
    if opt.basis:
        x = ap.realize(u, spoken.step(q, opt.basis), ap.Gains(1.0, 0.0, 0.0, 0.42))
    else:
        x = u
    if opt.glide:
        x = expression.pitch(x, d, opt.glide)
    return expression.apply(body.excitation(x, s, "welt"), d, opt.strength, opt.diffuse, opt.rho)


def infer(c, s, w, b, k="linked"):
    if k == "w3":
        return body.infer(c, s, "welt")
    if k == "w8":
        return release.infer(c, s, w, b)
    if k == "w19":
        return spoken.infer(c, s, w, b)
    if k not in TRIALS:
        raise ValueError(k)
    u, q = spoken.prepare(c, w, b)
    t = lingual.project(b, c)
    return budget_test.render(signals(u, q, w, t, s, TRIALS[k]), TRIALS[k].engine)


def panel(c, s, w, b):
    u, q = spoken.prepare(c, w, b)
    t = lingual.project(b, c)
    waves = {k: infer(c, s, w, b, k) for k in ("w3", "w8", "w19")}
    waves.update(
        {
            k: budget_test.render(signals(u, q, w, t, s, opt), opt.engine)
            for k, opt in TRIALS.items()
        }
    )
    return u, t, waves
