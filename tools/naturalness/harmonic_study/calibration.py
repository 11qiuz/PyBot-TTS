"""W52b. Transfer a fixed response measured over many enrollment lines, not a signal."""

from __future__ import annotations
from functools import lru_cache
import numpy as np
from ..register_study import channels, pressure, legato
from . import study as st, facets as fc, flow, mixture as m

FILE = st.DOCS / "response.npz"
C0 = ("base", "hp", "bass", "high", "rest", "fix", "opposite")
TEXT = (
    "base",
    "average",
    "fix",
    "bass",
    "high",
    "rest",
    "both",
    "observed",
    "moving",
    "speak",
    "heal",
)
BASS = 1.0 - channels.fade((fc.F - 230.0) / 245.0)
HIGH = channels.fade((fc.F - 3600.0) / 1200.0)


@lru_cache(maxsize=1)
def load():
    with np.load(FILE, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def part(model, key):
    if key == "opposite":
        return -model["system"]
    if key == "average":
        return model["command"]
    if key in ("both", "speak"):
        return model["command"] + model["system"]
    if key == "observed":
        return model["recorded"]
    if key == "bass":
        return model["system"] * BASS
    if key == "high":
        return model["system"] * HIGH
    if key == "rest":
        return model["system"] * (1.0 - BASS - HIGH)
    if key in ("fix", "heal"):
        return model["system"]
    if key in ("base", "moving"):
        return np.zeros(fc.COUNT)
    raise ValueError("Unknown compensation")


def text(a, key, model=None, features=None):
    if key not in TEXT:
        raise ValueError("Not for plain text")
    m0 = load() if model is None else model
    field = part(m0, key)
    if key in ("moving", "speak", "heal"):
        move, w = flow.predict(a, "moving", features=features)
        db = field + move
    else:
        w = flow.source_mask(a)
        db = np.broadcast_to(field, (len(w), fc.COUNT))
    return fc.apply(a.plan, db, w, a.want)


def same(src, key, model):
    if key not in C0:
        raise ValueError("Not a C0 condition")
    if key == "base":
        return src
    p = m.power(src)
    if key == "hp":
        return legato.power(channels.compensate(src), p)
    db = pressure.db(p)
    w = channels.fade((db - np.percentile(db, 90.0) + 34.0) / 18.0) * src.control.voiced
    return fc.apply(src, np.broadcast_to(part(model, key), (len(w), fc.COUNT)), w, p)
