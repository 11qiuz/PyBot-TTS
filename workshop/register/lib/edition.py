"""Five-clip registration. Edition."""

from __future__ import annotations


from common import *

from speaker import enrol

from speaker import reference

from perf import characterize

from release import estimate

from dataclasses import dataclass

import actor

@dataclass
class Voice:
    profile: object
    end: object
    role: object
    states: actor.Actor
    group: str

    @staticmethod
    def learn(x):
        clean()
        k = enrol(x)
        s = reference(x)
        v = Voice(k, estimate(s), characterize(s, k), actor.Actor.from_audio(x), 'male' if k.hz < 175 else 'bz')
        clean()
        return v
