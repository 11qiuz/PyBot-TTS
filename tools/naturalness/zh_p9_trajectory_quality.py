"""Control-level Mandarin release and nucleus checks, without audio or ASR.

The compiler measures reliability for each TRAIN syllable. At render time a
bounded repair is available for a strong vowel misclassified as air noise.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def _penalty(rows, frames):
    begin, end = rows["start"], rows["end"]
    split = begin + rows["split"]
    length = end - split
    # Measure vowel reliability before the final release. A dropped final
    # pulse in a soft ending should not count as a dropout in the vowel.
    p = split[:, None] + (np.linspace(0., .83, 22)*length[:, None]).astype(np.int32)
    x = frames[p.ravel()].reshape(p.shape)
    voiced = x["pitch"] > 60.
    level = x["level"].astype(np.float32)
    intensity = np.clip((level+40.)/16., 0., 1.)
    missing = intensity * ~voiced
    first = (~voiced).cumprod(1).sum(1) * length * (.83/22.)
    # The release cue can precede the annotated split. Inspect the last
    # 55 ms and at most the first two frames of the vowel.
    on = np.clip(split[:, None]+np.arange(-11, 3), begin[:, None], end[:, None]-1)
    cand = frames[on.ravel()].reshape(on.shape)
    cl = cand["level"].astype(np.float32)
    release = np.where(cand["pitch"]>60., -80., cl).max(1)
    stops = np.isin(rows["onset"], ("b","d","g"))
    aspirated = np.isin(rows["onset"], ("p","t","k","q","c","ch"))
    fricatives = np.isin(rows["onset"], ("s","sh","x","f","h","zh","z","j"))
    onset = .7*stops*np.clip((-34.-release)/13., 0., 1.4)
    onset += .64*aspirated*np.clip((-27.-release)/10., 0., 1.4)
    onset += .44*fricatives*np.clip((-26.-release)/10., 0., 1.4)
    onset += .4*stops*np.clip((cl.min(1)+32.)/10., 0., 1.1)
    onset += (1. + .25*stops)*np.clip((first-3.)/7., 0., 1.2)
    voice = (.75*missing.mean(1) + 1.34*missing[:, 4:17].mean(1)
             + .93*np.clip((.86-voiced.mean(1))*1.95, 0., 1.)
             + .73*np.clip((-23.-level.max(1))/5., 0., 1.3))
    voice *= np.where(rows["tone"] == 5, .5, 1.)
    return (.36*onset + .43*voice).astype(np.float32)


def release_penalty(tokens, frames):
    """One extra cost per token. Avoid materializing the full control bank."""
    return np.concatenate([_penalty(tokens[j:j+4096], frames) for j in range(0, len(tokens), 4096)])


def bridge_vowels(control, spans):
    """In-place repair on newly allocated controls, never on the TRAIN table.

    A brief loss of measured F0 occurs on weakly periodic vowels. Use the
    surrounding voiced run only if the same rime has strong low-band energy,
    a later periodic frame, and a pitch neighbor within 60 ms. Preserve the
    unvoiced end of a vowel and every onset, closure and silent gap.
    """
    from .zh_p9_trajectory_match import DB, rms_db

    env = control.log_env
    db = rms_db(env)
    eligible = (db > -35.) & (rms_db(env[:, :93]) > rms_db(env[:, 148:327]) + 6.)
    for _, start, end in spans:
        f = control.f0_hz[start:end]
        v = control.voiced[start:end]
        mask = eligible[start:end] & ~v
        if not mask.any() or not v.any():
            continue
        active = np.flatnonzero(v)
        k = np.flatnonzero(mask)
        right = np.searchsorted(active, k)
        left_pos = active[np.maximum(0, right-1)]
        right_pos = active[np.minimum(len(active)-1, right)]
        k = k[(k < active[-1]) & (np.minimum(abs(k-left_pos), abs(k-right_pos)) <= 12)]
        if not len(k):
            continue
        f[k] = np.clip(np.interp(k, active, f[active]), 117., 403.)
        v[k] = True
        j = start + k
        control.bap[j] = [.23, .28, .40, .61, .75, .84]
        # A smooth vowel envelope avoids doubling the narrow peaks from
        # the original unvoiced analysis when the new pulses are generated.
        row = env[j]
        row += .88*(gaussian_filter1d(row, 2., axis=1)-row)
        env[j] = row + DB*(db[j]-rms_db(row))[:, None]
