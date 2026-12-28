"""Five-clip registration. Stance."""

from __future__ import annotations


from common import *

import gestures as G

import breathing as B

import segmental

from cells import filled

from decoder import words

from decoder import gauss

from decoder import Track

from decoder import st

from scipy.ndimage import gaussian_filter1d as gf

from functools import lru_cache

from dataclasses import dataclass

import edition

@lru_cache(None)
def baseline():
    return G.Base.load(G.HOME / 'base.npz')

@lru_cache(None)
def token_dtype():
    return np.dtype([('tone', 'i4'), ('onset', 'U6'), ('final', 'U8'), ('hanzi', 'U16'), ('punct', 'U3'), ('pause', 'f8'), ('break', 'i4'), ('initial', '?'), ('last', '?'), ('uid', 'i8'), ('prev_pause', 'f8')])

def neutral(p):
    y = baseline().predict(G.project(p, np.empty(1, token_dtype())))
    y[:, G.F] = 0.57 * y[:, G.F] + 0.43 * p.tone
    y[:, G.D] = 0.62 * y[:, G.D] + 0.38 * np.log(p.rime)
    return y

@dataclass
class Score:
    actor: B.Actor
    plan: words.Plan
    delta: np.ndarray
    spans: np.ndarray
    groups: list
    center: float
    width: float
    tilt: float
    duration: float
    strength: np.ndarray
    pause: np.ndarray
    neutral: np.ndarray

def center(x, p=0.5):
    return x - np.quantile(x, p)

def loud(x):
    return np.quantile(x[:, G.L], 0.8, axis=1)

def evidence(x):
    d = x[:, G.D]
    l = loud(x)
    f = np.mean(x[:, G.F], axis=1)
    u = 0.3 * d / 0.32 + 0.34 * l / 3.3 + 0.36 * f / 3.2
    return np.clip(0.55 * u + 0.45 * (u - gauss(u, 1.6)), -2.2, 3.4)

def score(s, level, txt, voice, spans=None):
    p = words.predict(txt)
    k = voice.profile
    if spans is None:
        spans = segmental.transcribe(s, level, p.words, voice.group)[0]
    character = B.assess(s, k, len(p.words))
    z = Track(s, level, spans, [], np.zeros(0), np.zeros(0), {})
    measured = G.measure(z)[0]
    expected = neutral(p)
    valid = measured[:, G.VOX] > 0.21
    rise = st(filled(s.f0))
    centerF = st(k.hz) + np.clip(np.median(rise[(s.f0 > 0) & (level > np.percentile(level, 90) - 22)]) - st(k.hz), -1.55, 3.9) * 0.82
    width = np.clip(0.49 + 0.52 * k.width, 0.68, 1.14)
    beta = width * expected[:, G.F]
    f = measured[:, G.F]
    m = np.median(f, axis=1, keepdims=True)
    f = np.where(f - m > 8.5, f - 12, np.where(f - m < -8.5, f + 12, f))
    zeta = np.stack([np.interp(np.arange(len(f)), np.flatnonzero(valid), row[valid]) for row in (f - beta).T], axis=1) if valid.any() else np.zeros_like(f) + centerF
    d = measured - expected
    d[:, G.F] = gf(zeta - centerF, 0.72, axis=1, mode='nearest')
    d[:, G.F] -= np.clip(np.median(d[valid, G.F]) if valid.any() else 0.0, -2.8, 2.8) * 0.71
    d[:, G.L] -= np.median(loud(d))
    d[:, G.L] = gf(d[:, G.L], 0.9, axis=1, mode='nearest').clip(-16.0, 8.0)
    d[:, G.H] = np.clip(d[:, G.H] - np.median(d[:, G.H]), -10.0, 10.0)
    for sec in [G.Q, G.R]:
        d[:, sec] = np.clip(d[:, sec] - np.median(d[:, sec]), -0.41, 0.51)
    pauses = np.maximum(0, np.r_[spans[1:, 0] - spans[:-1, 2], len(s) - spans[-1, 2]]) * 0.005
    stop = (pauses >= 0.085) | np.array([bool(w['punct_after']) for w in p.words])
    stop[-1] = True
    groups = list(zip(np.r_[0, np.flatnonzero(stop)[:-1] + 1], np.flatnonzero(stop) + 1))
    sd = np.log((spans[:, 2] - spans[:, 0]).clip(7, 170) / np.maximum(10.0, p.dur))
    dur = np.median(sd)
    d[:, G.D] = np.clip(0.54 * (sd - dur) + 0.46 * center(d[:, G.D]), -0.76, 1.44)
    d[:, G.C] = np.where([w['onset'] != '' for w in p.words], d[:, G.C] - 0.47 * dur, 0.0).clip(-0.47, 0.52)
    for j, ok in enumerate(valid):
        if not ok:
            d[j, G.F] = np.mean(d[j, G.F]) * 0.52
    tilt = np.median(d[:, G.H])
    return Score(character, p, d, spans, groups, float(centerF), float(width), float(tilt), float(np.clip(np.exp(dur), 0.5, 1.28)), evidence(d), pauses, expected)
