"""Reference tempo, stress and phonation for the experimental Mandarin voice.

No speech recognition or reference text. Estimate the pace of articulation
from level peaks. Keep the lexical tone direction attached to the NEW text.
All timing is expressed in 5 ms frames and all pitch offsets in semitones.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

_DB = np.log(10.)/20.


@dataclass(frozen=True)
class Cadence:
    interval_ratio: float
    prominence: float

    @classmethod
    def measure(cls, frames):
        if len(frames) < 40 or not np.isfinite(frames[:, 1]).all():
            raise ValueError("Not enough usable frames to measure cadence")
        level = frames[:, 1]
        loud = np.percentile(level, 92)
        curve = gaussian_filter1d(np.maximum(level-loud, -31.), 5.)
        peaks, _ = find_peaks(curve, distance=21, prominence=2.75, height=-17.)
        spans = np.diff(peaks)
        # Ignore double peaks and long silences. 205 ms is the median TRAIN
        # syllable duration, not a hard duration for the generated syllables.
        spans = spans[(spans > 23) & (spans < 75)]
        tempo = float(np.clip(np.median(spans)/41., .82, 1.34)) if len(spans) >= 5 else 1.
        accent = float(np.clip(np.std(curve[peaks])/3., .6, 1.5)) if len(peaks) > 8 else 1.
        return cls(tempo, accent)

    def rate(self, requested):
        return requested/(1. + 1.15*(self.interval_ratio-1.))

    def plan(self, units):
        start = 0
        for j, end in enumerate(units):
            if end["pause_after_ms"] < 35 and j < len(units)-1:
                continue
            group = units[start:j+1]
            question = end["punct_after"] in ("?", "？")
            for h, u in enumerate(group):
                weak = u["is_func_word"] or u["tone"] == 5
                phase = h/max(len(group)-1, 1)
                last = h == len(group)-1
                strong = u["focus"] or (u["word_len"] >= 2 and u["pos_in_word"] == 0) or not h or last
                stress = -.7 if weak else (.74 if strong else -.1)
                if not h and start:
                    stress += .25
                scale = .92 + .08*stress + .06*phase**2 + .10*last + .03*(not h)
                u["duration_ms"] *= scale**1.15
                u["onset_ms"] *= scale**.368
                u["gain_db"] += (1.45*stress+.45-.9*phase)*self.prominence
                reset = .63 - 1.5*phase + (.52 if not start else .1) + .85*(not h)
                end_shift = (2.6 if question else -.7)*phase**3
                direction = 1. if u["tone"] != 3 else -.6
                offset = reset + end_shift
                u["f0_3pt_st"] = (np.asarray(u["f0_3pt_st"])+1.2*(offset+stress*direction)).tolist()
                u["accent"] = (offset+.65*stress*direction, stress, phase)
            start = j+1

    def nucleus_length(self, n, unit, last):
        _, stress, phase = unit["accent"]
        k = 1. + 1.15*(.11*stress - .066 + .09*phase**2 + .12*last)
        return max(6, round(n*k))

    def contour(self, x, onset_frames, unit, last):
        base, stress, phase = unit["accent"]
        pos = np.clip((np.arange(len(x))-onset_frames+.5)/(len(x)-onset_frames), 0., 1.)
        pitch = 1.2*(base*.45 + stress*.33 + (pos-.5)*(-1.25 if last else -.56))
        if unit["tone"] == 3:
            pitch -= 1.2*1.32*np.sin(np.pi*pos)
        elif unit["tone"] == 2:
            pitch += 1.2*1.95*(pos-.55)
        elif unit["tone"] == 4:
            pitch -= 1.2*.85*(pos-.55)
        elif unit["tone"] == 5:
            pitch *= .32
        x[:, 0] *= np.exp2(pitch/12.)
        delta = self.prominence*(.95*stress+.3-phase) - last*2.8*pos**3
        x[:, 1] += delta
        x[:, 8] += delta*_DB*16.

    def pause_length(self, unit, final, requested):
        length_ms = 95. if final else unit["pause_after_ms"]
        return max(1, round(length_ms/5.*(1+.5*(self.interval_ratio-1.))/requested))


def phonation(utt, control, pitch_hz):
    """Vary closure and onset noise with the current voice and phrase position."""
    v = control.voiced
    k = np.flatnonzero(v)
    if not k.size:
        return
    db = 10*np.log10(1.e-15+np.exp(2*control.log_env).mean(1))
    edge = np.zeros(len(v))
    onset = np.zeros(len(v))
    for i, (l,s,r) in enumerate(utt.spans):
        gap = utt.units[i]["pause_after_ms"] >= 35 or i == len(utt.spans)-1
        edge[s:r] = np.linspace(0.,1.,r-s)**2*(1. if gap else .22)
        onset[l:min(s+3,r)] = 1.
    f = control.f0_hz
    st = np.interp(np.arange(len(v)), k, 12*np.log2(f[k]/pitch_hz))
    smooth = gaussian_filter1d(st,2.4)
    amp = np.clip((np.percentile(db,90)-db-5.)/12.,0.,1.)
    creak = np.clip((-smooth-1.7)/3.5,0.,1.)
    breath = np.clip(.45*amp+.36*edge+.26*creak+.14*onset,0.,1.)
    control.bap[v,:3] = np.clip(control.bap[v,:3]+breath[v,None]*[.14,.1,.047],.004,.72)
    control.jitter_frac[:] = .004+.008*breath+.013*creak
    control.shimmer_frac[:] = .017+.038*breath+.024*creak
    control.rd[:] = .88+.5*breath
    control.glottal_tilt_db_per_oct[:] = .4*(-.63*breath-.21*edge+.22*(1-amp))
    st = smooth+1.05*(st-smooth)
    f[v] = np.clip(pitch_hz*np.exp2(st[v]/12.),58.,485.)
    weak = ((edge>.38)&(amp>.54)&(control.bap[:,0]>.23)) | ((amp>.87)&(control.bap[:,0]>.27)&(onset>0))
    v[weak] = False
    f[~v] = 0.


def close_voicing(control, level, strength=1.):
    """Prepare a falling vowel for closure over at most 25 ms.

    The pulse gate and the envelope can fall together at a voiced offset.
    Limit the approach to a closure on the voiced side only, and allow more
    turbulence in the final cycles. Leave the burst and silence untouched.
    """
    voiced = control.voiced
    if not strength or not voiced.any():
        return
    transitions = np.r_[voiced[:-1] & ~voiced[1:], False]
    bound = level.copy()
    for lag in range(1, min(6, len(level))):
        ahead = np.maximum(level[lag:], -47.) + 4.25*lag
        bound[:-lag] = np.minimum(bound[:-lag], ahead)
    exposure = np.zeros(len(level))
    for lag, weight in enumerate((1., .75, .41, .14)):
        n = len(level) - lag
        if n > 0:
            exposure[:n] = np.maximum(exposure[:n], transitions[lag:]*weight)
    taper = 2.5 * exposure * np.clip(-(level+22.)/6., 0., 1.)
    change = np.clip(1.05*(bound-level) - taper, -10., 0.) * strength
    control.log_env[voiced] += _DB * change[voiced, None]
    air = .17*exposure + .055*np.clip((122.-control.f0_hz)/34., 0., 1.)
    control.bap[voiced,:3] = np.clip(
        control.bap[voiced,:3] + strength*air[voiced,None]*[1., .72, .4], .005, .77)


def pitch_factor(reference, base_scale):
    """Calibrate semitone excursions against the active reference range.

    The planner adds phrase stress, lexical tone and the donor contour.
    Its central 70 percent spans about 2 x 5.45 semitones before mapping.
    Avoid expanding a noisy or monotone prompt into extreme pitch shifts.
    """
    f, db = reference[:, 0], reference[:, 1]
    voiced = f[(f > 50.) & (db > np.percentile(db, 95) - 23.)]
    if len(voiced) < 30:
        return 1.
    spread = np.diff(np.percentile(12*np.log2(voiced), [15, 85]))[0] * .5
    return float(np.clip((spread + .26) / (5.45 * base_scale), .43, 1.08))
