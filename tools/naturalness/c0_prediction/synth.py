"""Inference without labels. Estimates depend solely on numerical commands and frozen regressors."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from ..c0_dynamics.ap_features import recode
from ..c0_dynamics.aperture import Target
from ..c0_dynamics.control import clean
from ..c0_dynamics.gating import Synth
from ..c0_dynamics.intervention import PAD
from ..c0_dynamics.pulse_study import CONFIG
from . import depth, moments
from .evaluation import transform

ARMS = ("base", "local", "flat", "reverse", "anchor", "joint")
TEXT_ARMS = (*ARMS, "raw")


@dataclass(frozen=True)
class Take:
    signal: np.ndarray
    depth: np.ndarray
    gain: np.ndarray


class Renderer:
    """Use a fixed synthetic closure clock and bounded controls. No evaluation data or neighbors."""

    def __init__(self, c, seed, voice, *, text=False):
        self.q = Synth(c, seed, guard=0 if text else PAD)
        self.voice = voice
        self.text = text
        self.ctrl = c
        self.command = recode(c, c.bap, "root") if text else c
        self.own = self.q.core.analysis.encode(self.q.core.output.total)
        self.m = depth.estimate(self.command, voice)["motion"]
        self._g = None
        self.origin = self.q.core.origin

    @property
    def estimate(self):
        if self._g is None:
            self._g = moments.estimate(self.command, self.voice).mean
        return self._g

    def render(self, arm):
        if arm not in (TEXT_ARMS if self.text else ARMS):
            raise ValueError("Unregistered research option")
        q = self.q
        m = self.m
        t = self.own
        if arm == "base":
            return Take(q.core.output.normalized, m, np.zeros_like(m))
        if arm == "raw":
            m = depth.estimate(self.ctrl, self.voice)["motion"]
        elif arm in ("flat", "reverse"):
            m = transform(m, q.core.analysis.voiced, "run_mean" if arm == "flat" else "reverse")
        elif arm == "anchor":
            t = Target(self.estimate.db, t.first, t.second)
        elif arm == "joint":
            t = self.estimate
        wave, _, gain = q.solve(t, m, CONFIG)
        if (
            wave.shape != q.core.output.normalized.shape
            or not np.isfinite(wave).all()
            or np.max(abs(wave)) > 1.0
        ):
            raise ValueError("Invalid generated output")
        clean()
        return Take(wave, m, gain)


def infer(c, seed, *, studio, mode="local"):
    """Small standalone interface for numerical R5.2 commands. No reference signal argument."""
    if mode not in ("base", "local", "anchor", "joint", "raw"):
        raise ValueError("Unknown parameter experiment")
    engine = Renderer(c, seed, "BZ" if studio else "transfer", text=True)
    return engine.render(mode).signal
