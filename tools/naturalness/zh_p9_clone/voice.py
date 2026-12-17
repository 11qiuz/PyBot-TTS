"""Opt-in Mandarin Clone with independent articulation and sentence planning."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from ..zh_p9_trajectory_index import Voice, VOICE
from ..zh_p9_trajectory_voice import MandarinVoice
from .arcs import Arcs, Contour
from .articulation import RimePath, articulate
from .motion import pitch, effort, relieve, restore_level
from .phrasing import Phrasing
from .tables import Tables, MODEL


class Planner:
    """Shared read-only TRAIN parameters. Every synthesis gets a fresh set of controls."""

    def __init__(self, voice, tables):
        self.voice = voice
        self.phrasing = Phrasing(voice, tables)
        self.arcs = Arcs(voice, tables)
        self.phones = RimePath(voice)
        self.contour = Contour()
        self.provenance = tables.provenance

    @classmethod
    def load(cls, root=VOICE, path=MODEL):
        voice = Voice(root)
        return cls(voice, Tables.read(voice, path))

    def prepare(self, text, *, rate=1.0, emphasis=0.88, allow_pauses=True):
        if not 0.3 <= rate <= 2.6 or not 0.0 <= emphasis <= 1.5:
            raise ValueError("Invalid pace or emphasis")
        words = self.phrasing.plan(text, allow_pauses=allow_pauses)
        self.arcs.plan(words, self.contour, emphasis=emphasis)
        u = articulate(self.phones, words, rate)
        pitch(self.arcs, u, self.contour)
        effort(u, self.arcs)
        return u


class Clone:
    """Bind a TRAIN planner to an untranscribed Phase 4 speaker profile."""

    def __init__(self, planner, enrollment):
        self.planner = planner
        self.speaker = m = MandarinVoice(planner.voice, enrollment)
        m.art = replace(m.art, tone=0.61)
        # The contour planner already covers about four semitones per side.
        m.excursion *= 1.29

    def controls(self, text, *, rate=1.0, emphasis=0.88, allow_pauses=True):
        if not 0.5 <= rate <= 2.0:
            raise ValueError("Use a speaking rate from 0.5 to 2")
        m = self.speaker
        speed = rate * (1.0 + 0.70 * (m.cadence.rate(1.0) - 1.0))
        u = self.planner.prepare(text, rate=speed, emphasis=emphasis, allow_pauses=allow_pauses)
        out = m.convert(u)
        restore_level(u.control, out)
        relieve(out, u, self.planner.arcs)
        if not np.any(out.voiced) or not np.isfinite(out.log_env).all():
            raise ValueError("No usable voiced controls after conversion")
        return replace(u, control=out)

    def synthesize(self, text, *, seed=2026, **kwargs):
        u = self.controls(text, **kwargs)
        return synthesize_larynx_v2(
            u.control,
            seed=seed,
            coherent_phasor=self.speaker.phasor,
            coh_mix=self.speaker.art.phase,
            uv_level_boost_db=0.35,
        )
