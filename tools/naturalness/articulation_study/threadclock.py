"""Read the exact text clock during local, single-threaded speech generation."""

from __future__ import annotations
from contextlib import ExitStack
from dataclasses import dataclass
from threading import RLock, get_ident
from unittest.mock import patch
import numpy as np
from ..harmonic_study import performance
from ..phrase_study import player
from ..register_study import cadence
from . import bend, clocks


_guard = RLock()


@dataclass(frozen=True)
class Speech:
    plan: object
    current: object
    spans: np.ndarray
    motion: tuple
    center: float


def read(actor, text, seed=6391):
    """Pass through the standard planner once. Capture no reference, wave or phase."""
    from pybot_cyber_larynx import _connected as core

    owner = get_ident()
    notes = {}
    with _guard, ExitStack() as stack:
        align, flow = core.articulate, core.reflow

        def alignment(*a, **kw):
            z = align(*a, **kw)
            if get_ident() == owner:
                if "hz" in notes:
                    raise ValueError("Duplicate time base")
                notes.update(text=kw["native"], hz=float(a[3]))
            return z

        def reflow(c, dt):
            z = flow(c, dt)
            if get_ident() == owner:
                notes.update(dt=dt.copy(), v=z.voiced.copy())
            return z

        stack.enter_context(patch.object(core, "articulate", alignment))
        stack.enter_context(patch.object(core, "reflow", reflow))
        plan = actor.base(text, seed)
    if set(notes) != {"hz", "dt", "v", "text"}:
        raise ValueError("该语音没有完整的文字发音时钟")
    scale = getattr(plan.stage, "scale", None)
    clock = bend.project(notes["dt"], notes["v"], scale)
    words = np.array([[w[k] for k in "amb"] for w in plan.words])
    pos = np.searchsorted(bend.project(notes["dt"], notes["v"]), words - 0.5)
    if scale is not None:
        pos = np.searchsorted(cadence.grid(scale, notes["v"]), pos - 0.5)
    old = clocks.version(plan)
    moving = performance.time(old.src, pos)
    motion = bend.coordinates(notes["text"], notes["hz"], clock, moving)
    return Speech(plan, moving, pos, motion, notes["hz"])


def actor(references=()):
    return player.Actor(references)
