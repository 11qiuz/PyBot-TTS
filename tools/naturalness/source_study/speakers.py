"""Local R5.2 enrollments on their own timing and spectrum. No Welt calibrations."""

from __future__ import annotations
from types import SimpleNamespace
import numpy as np
from ..c0_dynamics.control import clean, validate
from ..c0_dynamics.excitation import prepare
from ..register_study import lingual
from ..harmonic_study import mixture as m


def setup(info):
    c, s, w, t = info
    src = prepare(c, s)
    return m.Setup(SimpleNamespace(t=t), src, m.power(src), (), w)


def enrollment():
    from pybot_cyber_larynx.mandarin import MandarinCloner

    clean()
    return MandarinCloner()


def native(cloner, voice, text, seed=6391):
    y = cloner.speak(text, voice=voice, preset="calibrated_speech", seed_idx=seed - 2026)
    if y.meta.get("fallback") or y.meta.get("engine") != "cyber_larynx_r5_2":
        raise ValueError("无法从该参考建立 R5.2 音色")
    c = y.ctrl.copy()
    c.n_samples = len(y.wav)
    validate(c)
    w, t = lingual.landmarks(text, c, cloner._planner)
    clean()
    return (c, seed, w, np.asarray(t, int)), y.wav
