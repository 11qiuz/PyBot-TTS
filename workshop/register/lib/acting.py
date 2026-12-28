"""Five-clip registration. Acting."""

from __future__ import annotations


from common import *

from stance import *

from powerfit import c0

def enroll(x, txt):
    voice = edition.Voice.learn(x)
    tr, goal = c0(x)
    motion = score(tr.s, tr.level, txt, voice)
    clean()
    return (voice, motion)
