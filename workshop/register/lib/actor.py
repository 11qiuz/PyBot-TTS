"""Five-clip registration. Actor."""

from __future__ import annotations


from common import *

from cells import take

from powerfit import M

from powerfit import c0

from decoder import Track

from dataclasses import dataclass

import flowpath as V

import tiles as T

import cover

from types import SimpleNamespace

@dataclass
class Actor:
    network: V.Lattice
    ratios: np.ndarray

    @staticmethod
    def from_pairs(pairs, k=40):
        rgb = cover.table(pairs)
        q = np.concatenate([take(z.ref.noise, np.arange(len(z.medium)) * 2.0) for z in pairs])
        return Actor(V.Lattice.prepare(rgb, k), q)

    @staticmethod
    def from_audio(x):
        t, u = c0(x)
        return Actor.from_pairs([SimpleNamespace(ref=t.s, medium=u[M])])

@dataclass
class Draw:
    reference: Actor
    query: Track
    sound: np.ndarray
    data: T.Reading
    path: np.ndarray
    cuts: np.ndarray
    meta: dict
    seed: int
