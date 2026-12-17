"""A quiet speech register that keeps the vowel tones in both voices."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d as smooth
from scipy.special import expit

from .._alignment import power
from .._contour import DB, FREQ, at_level, curve, limit, reflow, rms_db, semitones, warp

_FORMANT = curve(
    [0, 190, 420, 700, 1080, 1790, 3100, 5750, 8400, 12000], [0, 19, 43, 63, 44, 19, 0, 0, 0, 0]
)
_COLOR = curve(
    [0, 110, 260, 490, 980, 1600, 2800, 4350, 6700, 8200, 12000],
    [-4.2, -2.2, 0.6, 1.35, 0.36, -0.75, -1.37, -1.0, 0.17, -0.61, -1.3],
)
_AIR = curve(
    [0, 160, 290, 480, 730, 950, 1600, 2200, 3500, 4200, 6100, 8100, 12000],
    [-13.0, -11.0, -8.2, -6.7, -2.0, 0.6, 2.4, 3.1, 3.8, 3.6, 2.3, 1.1, -2.0],
)


def _interjection(text, db, ix, first_span):
    """An isolated shushing sound can be entirely unvoiced. Protect ordinary words."""
    text = text.strip().lstrip("“‘「『")
    lead = np.zeros(len(db), dtype=bool)
    hiss = lead.copy()
    if not text.startswith("嘘") or (len(text) > 1 and text[1].isalnum()):
        return lead, hiss
    first = ix[0]
    stop = len(lead) if sum(ch.isalnum() for ch in text) == 1 else int(first_span[2])
    lead[:stop] = True
    # Leave leading silence alone, even with a large initial pause.
    hiss[max(0, first - 40) : min(first, stop)] = True
    return lead, hiss


def hush(control, text, *, first_span):
    """Increase aspiration on a working copy before generating glottal closures."""
    voiced = control.voiced.copy()
    ix = np.flatnonzero(voiced)
    if len(ix) < 3:
        return control
    hz = np.median(control.f0_hz[ix])
    register = np.clip((hz - 123.0) / 103.0, 0.0, 1.0)
    breath = 0.42 + 0.24 * register
    lower = 0.89 + 0.91 * register
    level = rms_db(control.log_env)
    db = level - np.percentile(level[ix], 76.0)
    st = semitones(control, hz)
    edge = np.clip(1.0 - distance_transform_edt(voiced) / 9.0, 0.0, 1.0)
    weak = expit((-db - 5.0) / 2.87)
    low = expit((-st - 0.73) * 0.92)
    ease = smooth(0.49 * weak + 0.21 * low + 0.3 * edge, 1.34)
    start = 1.0 - np.arange(len(voiced)) / len(voiced)
    high = np.clip((hz - 135.0) / 95.0, 0.0, 1.0)
    pitch = st * (1.0 - 0.74 * 0.18) - lower * (0.69 + 0.51 * high) + 0.41 * start - 0.31
    control.f0_hz[ix] = np.clip(hz * np.exp2(pitch[ix] / 12.0), 61.0, 451.0)
    lead, hiss = _interjection(text, db, ix, first_span)
    opening = np.minimum(1.0, breath * (0.83 + 0.57 * ease))
    bands = np.array([0.81, 0.94, 0.98, 0.99, 0.99, 1.0])
    ap = control.bap[ix]
    control.bap[ix] = np.clip(ap + opening[ix, None] * bands * (1.0 - ap), 0.003, 0.988)
    control.rd[ix] = np.clip(control.rd[ix] + 0.89 * (0.26 + 0.23 * ease[ix]), 0.61, 1.84)
    control.jitter_frac[ix] += 0.87 * (0.002 + 0.0048 * ease[ix])
    control.shimmer_frac[ix] += 0.87 * (0.019 + 0.056 * ease[ix])
    axis = FREQ - (0.21 + 0.17 * register) * _FORMANT
    env = warp(power(control.log_env[ix]), axis)
    if lead.any():
        env += DB * lead[ix, None] * _AIR
        control.voiced[lead] = False
        control.f0_hz[lead] = 0.0
        control.bap[lead] = 1.0
    env += DB * 0.89 * _COLOR
    control.log_env[ix] = at_level(env, level[ix])
    gain = 0.7 * limit(0.16 * db, 2.61) + np.where(voiced, 0.0, -1.08 * breath)
    gain += hiss * (2.6 * 1.96)
    gain[lead & voiced] -= 1.96 * 6.13
    gain += 0.87 * (0.6 * start - 1.38 * (1.0 - start) ** 2)
    control.log_env += DB * smooth(gain * expit((db + 42.0) / 3.16), 1.22)[:, None]
    timing = 1.0 + 0.115 * (0.43 + 0.57 * voiced)
    timing[hiss] *= 1.0 + 1.96 * 0.96
    timing[lead & voiced] *= 1.0 - 0.14 * 1.96
    result = reflow(control, smooth(timing, 1.51))
    if result.voiced.any():
        level = rms_db(result.log_env)
        db = level - np.percentile(level[result.voiced], 79)
        soft = expit((-db - 5.0) / 2.55)
        progress = np.arange(len(level)) / len(level)
        fall = -1.21 * progress**1.4 - 1.13 * soft + 0.64
        result.log_env += DB * smooth(fall * expit((db + 34.0) / 3.1), 1.92)[:, None]
    return result
