"""Plan one five-recording voice and align each transcript on its own clock."""
from types import SimpleNamespace
from functools import lru_cache

import numpy as np

import acting
import actor
import analogy
import edition
import perf
import release
import segmental
import speaker
import words
from common import ASSETS, HOP
from powerfit import c0, M


@lru_cache(None)
def graph():
    from compact import Graph
    from lookup import Windows
    root = ASSETS.parent / 'library'
    return Graph(root, Windows(root))


def enroll_many(x, texts):
    prompt = x[0]
    profile = speaker.enrol(prompt)
    ref = speaker.reference(prompt)
    joined = np.concatenate([np.r_[samples, np.zeros(4320)] for samples in x])
    track, bands = c0(joined)
    states = actor.Actor.from_pairs([SimpleNamespace(ref=track.s, medium=bands[M])])
    group = 'male' if profile.hz < 175 else 'bz'
    voice = edition.Voice(profile, release.estimate(ref), perf.characterize(ref, profile), states, group)
    slots = []
    clock = 0
    for clip, text in zip(x, texts, strict=True):
        segment, _ = c0(clip)
        plan = words.predict(text)
        spans, _ = segmental.transcribe(segment.s, segment.level, plan.words, group)
        if len(spans) != len(plan.words):
            raise ValueError('文稿与录音无法对齐，请仔细核对。')
        slots.append(np.asarray(spans, dtype=float) + clock / HOP)
        clock += len(clip) + 4320
    plan = words.predict(''.join(t if t[-1] in '。！？!?' else t + '。' for t in texts))
    score = acting.enroll(prompt, texts[0])[1]
    if len(plan.words) == sum(map(len, slots)):
        guides = SimpleNamespace(plan=plan, spans=np.vstack(slots))
    else:
        track, _ = c0(prompt)
        guides = score
    return voice, score, analogy.enroll(track, guides, voice)
