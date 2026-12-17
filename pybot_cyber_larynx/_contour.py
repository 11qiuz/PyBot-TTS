"""R5 Mandarin phrase curves on the 5 ms control grid."""

from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from tools.naturalness.zh_p9_trajectory_match import FREQ, DB, interp, rms_db
from ._cycles import _sample
from .core import LarynxControl


def curve(hz, values):
    return np.interp(FREQ, hz, values)


def warp(env, axis):
    return interp(env, FREQ, axis).astype(float)


def at_level(env, level):
    return env + DB * (level - rms_db(env))[:, None]


def limit(x, scale):
    return scale * np.tanh(x / scale)


def semitones(c, reference=238.0):
    v = np.flatnonzero(c.voiced)
    if not len(v):
        return np.zeros(len(c.voiced))
    return np.interp(np.arange(len(c.voiced)), v, 12 * np.log2(c.f0_hz[v] / reference))


def reflow(c, dt):
    """Integrate relative frame durations and resample at time-bin centers."""
    dt = np.asarray(dt, dtype=float)
    if dt.shape != c.voiced.shape or not np.all(np.isfinite(dt) & (dt > 0)) or not len(dt):
        raise ValueError("Expected one positive duration per control frame")
    ts = np.cumsum(dt)
    pos = ts - 0.5 * dt
    warp = np.interp(np.arange(max(1, round(ts[-1]))) + 0.5, pos, np.arange(len(dt)))
    sub = np.rint(warp).astype(int)
    v = c.voiced[sub]
    p = np.flatnonzero(c.voiced)
    f = np.interp(warp, p, c.f0_hz[p]) if len(p) else np.zeros(len(warp))
    values = {
        k: _sample(getattr(c, k), warp)
        for k in ("log_env", "bap", "glottal_tilt_db_per_oct", "jitter_frac", "shimmer_frac", "rd")
    }
    # Keep interruptions in turbulence on the same side of the glottal boundary.
    a = np.minimum(warp.astype(int), len(c.voiced) - 1)
    b = np.minimum(a + 1, len(c.voiced) - 1)
    off = c.voiced[a] != c.voiced[b]
    for k in ("bap", "rd", "jitter_frac", "shimmer_frac"):
        take = values[k]
        take[off] = getattr(c, k)[sub[off]]
    return LarynxControl(voiced=v, f0_hz=np.where(v, f, 0), **values)


def _suffixes(u):
    for i, word in enumerate(u.units):
        if not i or word["hanzi"] != "儿" or word["tone"] != 5:
            continue
        _, onset, join = u.spans[i - 1]
        start, _, end = u.spans[i]
        if join == start and end - start >= 4 and join - onset >= 6:
            yield u.units[i - 1]["final"], onset, join, end


def suffix_timing(u, dt):
    """Leave the onset intact. The coda takes only part of a full weak syllable."""
    for _, a, join, end in _suffixes(u):
        dt[join:end] *= 0.41
        if join - a > 21:
            dt[a:join] *= 0.82
    return dt


def _bridge(c, left, right):
    """Connect very short unvoiced holes within one rhotic rime."""
    if not 1 < right - left < 7:
        return
    gap = slice(left + 1, right)
    c.voiced[gap] = True
    c.f0_hz[gap] = np.linspace(c.f0_hz[left], c.f0_hz[right], right - left + 1)[1:-1]
    for key in ("bap", "rd", "jitter_frac", "shimmer_frac"):
        arr = getattr(c, key)
        arr[gap] = 0.5 * (arr[left] + arr[right])


def _join_suffixes(u, c):
    """Start the tongue movement in the host vowel. Carry its pitch through 儿."""
    for final, a, join, end in _suffixes(u):
        ix = np.arange(a, end)
        v = c.voiced[ix]
        n = join - a
        before, after = ix[:n][v[:n]], ix[n:][v[n:]]
        if len(before) < 5 or len(after) < 3:
            continue
        _bridge(c, before[-1], after[0])
        v = c.voiced[ix]
        env = c.log_env[ix]
        level = rms_db(env)
        spec = env - DB * level[:, None]
        # Retain the main vowel's low resonances, especially in 哪儿 and 花儿.
        # Start blending before a diphthong's high glide or nasal termination.
        width = np.clip(n * (0.74 if final in ("e", "ir", "iz", "a", "o") else 0.64), 9.0, 34.0)
        start = n - width
        r = np.clip((ix - a - start) / (width + 1.0), 0.0, 1.0)
        w = (r * r * (3.0 - 2.0 * r))[:, None]
        body = before[len(before) // 4 : len(before) * 3 // 5] - a
        tip = after[: max(2, len(after) * 2 // 3)] - a
        vowel = spec[body].mean(0)
        rhotic = spec[tip].mean(0)
        mix = curve(
            [0, 400, 900, 1370, 1770, 2440, 3400, 5400, 7600, 11500],
            [0.15, 0.29, 0.41, 0.86, 0.98, 1.0, 0.93, 0.62, 0.43, 0.30],
        )
        if final in ("a", "ia", "ua"):
            mix[FREQ < 1350] *= 0.69
        gesture = vowel + w * mix * (rhotic - vowel)
        blend = smooth(np.clip((ix - a - start + 5.0) / 11.0, 0.0, 1.0), 1.28)
        spec += 0.92 * blend[:, None] * (0.83 + 0.15 * mix) * (gesture - spec)
        spec += 0.52 * blend[:, None] * (smooth(spec, 1.52, axis=0, mode="nearest") - spec)

        # Suppress a second attack without dragging the following consonant in.
        j = max(n - 12, int(n * 0.43))
        peak = np.median(level[max(0, j - 3) : j + 2])
        stop = after[-1] - a
        target = np.interp(
            np.arange(j, stop + 1),
            [j, max(j + 2, stop - 4), stop + 1],
            [peak, peak - 1.3, min(peak - 1.9, level[stop])],
        )
        level[j : stop + 1] += 0.66 * (target - level[j : stop + 1])
        level += blend * 0.72 * (smooth(level, 2.71) - level)
        c.log_env[ix] = at_level(spec, level)
        notes = semitones(c)[ix]
        j = max(2, n - 7)
        slope = np.clip(notes[j] - notes[max(j - 6, 0)], -1.6, 1.6)
        notes[j:] += 0.85 * (np.linspace(notes[j], notes[j] + slope * 1.14, len(notes) - j) - notes[j:])
        c.f0_hz[ix[v]] = 238.0 * np.exp2(smooth(notes, 1.95)[v] / 12.0)


def _curves(u):
    """Constrain the selected pitch gesture, then shape the full phrase."""
    c = u.control
    n = len(c.voiced)
    v = c.voiced
    pitch_path = semitones(c)
    pressure = np.zeros(n)
    breath = np.zeros(n)
    goal = pitch_path.copy()
    accent = np.zeros(n)
    last = np.zeros(n)
    boundary = np.zeros(n)
    begin = 0
    for j, (q, (a, s, b)) in enumerate(zip(u.units, u.spans)):
        if j + 1 != len(u.units) and u.spans[j + 1][0] - b < 3:
            continue
        a0 = u.spans[begin][0]
        span = slice(a0, b)
        count = j - begin + 1
        mark = q["punct_after"]
        phrase = "".join(d["hanzi"] for d in u.units[begin : j + 1])
        query = mark in ("？", "?") or phrase.endswith(("吗", "嘛", "呢"))
        wh = any(
            z in phrase
            for z in [
                "什么",
                "怎么",
                "哪",
                "谁",
                "多少",
                "为什么",
                "几",
                "怎么样",
                "是不是",
                "有没有",
                "不想",
            ]
        )
        prompt = mark in ("，", ",", "、", "：", ":")
        excite = mark in ("！", "!")
        rise = 1.72 if wh else 3.4
        decay = 1.22 if count >= 4 else 0.48
        reset = 1.14 if not begin or u.units[begin - 1]["punct_after"] in ("。", "？", "！") else 0.55
        if excite:
            reset += 0.75
        tt = np.linspace(0, 1, b - a0)
        z = (1.0 - np.cos(np.pi * np.clip((tt - 0.63) / 0.37, 0, 1))) * 0.5
        slow = reset * (1 - tt) ** 1.9 - decay * tt**1.65
        slow += z * (rise if query else 1.12 if prompt else -0.48 if count >= 3 else -0.21)
        boundary[span] = slow
        breath[span] = z * (0.66 if query else 0.87 if prompt else 1.0)
        pos = np.arange(b - a0)
        last[span] = np.clip(1 - (b - a0 - 1 - pos) / 22.0, 0, 1)
        score = np.zeros(count)
        for k in range(begin, j + 1):
            w = u.units[k]
            score[k - begin] = np.clip(w["prominence"][0], -0.71, 0.93)
        for i in range(begin, j + 1):
            w = u.units[i]
            p, r, e = u.spans[i]
            idx = slice(p, e)
            t = w["tone"]
            weak = w["is_func_word"] or t == 5
            frac = (np.arange(p, e) + 0.5 - r) / max(e - r, 1)
            ex = np.interp(frac, np.linspace(0, 1, 16), w["expect"][:16])
            known = pitch_path[idx]
            res = known - ex
            broad = smooth(res, 4.25)
            clean = ex + 5.5 * np.tanh(broad / 5.5) + 0.81 * np.clip(res - broad, -1.75, 1.75)
            # Preserve lexical contours around their nucleus, restrain isolated jumps.
            if (e - r) > 5:
                line = clean[r - p :]
                slope = np.median(line[-max(2, len(line) // 4) :]) - np.median(
                    line[: max(2, len(line) // 4)]
                )
                miss = {
                    1: np.clip(-slope, -2.0, 2.0) * 0.31,
                    2: np.clip(1.7 - slope, 0.0, 4.6) * 0.58,
                    3: 0,
                    4: np.clip(-2.95 - slope, -5.2, 0.0) * 0.62,
                    5: 0,
                }[t]
                clean += miss * (np.clip(frac * 1.28 - 0.1, 0, 1) - 0.49)
            goal[idx] = clean
            stress = score[i - begin]
            accent[idx] = stress
            pressure[idx] += 0.70 * stress + (0.81 if i == begin and not weak else 0.0)
            if weak and i != j:
                pressure[idx] -= 0.63
            if w["is_word_final"] and not weak:
                pressure[idx] += 0.37
        begin = j + 1
    # Smooth within naturally connected sonorant chains.
    a = np.flatnonzero(v)
    raw = np.interp(np.arange(n), a, goal[a])
    low = smooth(raw, 1.58)
    pitch = 0.78 * low + 0.22 * smooth(raw, 0.73)
    pitch += smooth(boundary, 4.3) + 0.18 * smooth(accent, 4.5)
    pitch += 0.13 * (smooth(raw, 2.7) - smooth(raw, 14.2))
    lev = (
        smooth(pressure, 3.1)
        + 0.33 * smooth(boundary, 4.5)
        + 0.21 * (smooth(pitch, 2.3) - smooth(pitch, 21))
    )
    lev += 0.22 * smooth(pitch, 17.0) - 0.71 * last
    return pitch, lev, breath, last


def shape_voice(u, *, hz=224.0, form=0.979, depth=0.85, focus=1.03, release=0.96):
    """Control pitch, vocal tract length and phonation with a shared effort curve."""
    x = u.control
    c = x.copy()
    v = c.voiced
    if not v.any():
        return c
    p, lev, breath, last = _curves(u)
    st = 0.955 * p
    db0 = rms_db(x.log_env)
    z = st[v]
    st -= 0.38 * np.median(z)
    pitch = np.clip(hz * np.exp2((0.96 * st * focus + 0.04 * smooth(st, 1.5)) / 12), 62, 469)
    c.f0_hz[v] = pitch[v]
    lv = db0 + limit(lev, 3.5) * np.clip((db0 - np.percentile(db0[v], 94) + 39.0) / 14, 0, 1)
    gain = smooth((db0 - np.percentile(db0[v], 87)) / 13.0, 2.3)
    active = smooth(np.clip(0.60 * gain + 0.40 * st / 6.0, -1.42, 0.72), 1.85)
    edge = np.clip(smooth((~v).astype(float), 1.6), 0, 0.52)
    air = np.clip(0.32 - 0.56 * active + 0.34 * release * breath + edge * 0.51 + 0.18 * last, 0.0, 1.2)
    # Tone and breath-dependent glottal tension, jointly with a mild change in tract size.
    hz0 = np.array([0.0, 212, 540, 850, 1510, 2960, 4650, 6560, 8980, 12000.0])
    target = hz0 * np.array(
        [
            1.0,
            hz / 242.0,
            0.78 * form + 0.22 * hz / 242.0,
            form,
            form,
            form,
            0.17 + 0.83 * form,
            0.43 + 0.57 * form,
            0.71 + 0.29 * form,
            1.0,
        ]
    )
    axis = np.interp(FREQ, target, hz0)
    vv = smooth(v.astype(float), 1.31)[:, None]
    base = vv * warp(x.log_env, axis) + (1 - vv) * warp(x.log_env, 0.43 * axis + 0.57 * FREQ)
    tilt = curve(
        [0, 180, 400, 700, 1400, 2300, 3400, 5100, 9100, 12000],
        [0, 1.0, 0.25, -0.5, -0.4, -0.6, -1.1, -1.37, -1.56, -1.85],
    )
    shelf = curve(
        [0, 260, 670, 1750, 2700, 4800, 9000, 12000], [-0.15, -0.2, 0.0, 0.34, 0.67, 0.9, 1.0, 1.0]
    )
    level = depth * (active * 2.05 - 0.85 * breath)[:, None] * shelf + depth * (0.43 + 0.57 * vv) * tilt
    base += level * DB
    c.log_env[:] = at_level(base, lv)
    c.bap[v] = np.clip(
        c.bap[v] + (depth * air[v, None]) * np.array([0.036, 0.103, 0.172, 0.232, 0.27, 0.31]), 0.004, 0.92
    )
    c.rd[v] = np.clip(
        (1.035 if hz < 158.0 else 1.095) + (0.267 * air[v] - 0.124 * active[v]) * depth, 0.76, 1.51
    )
    c.jitter_frac[v] = 0.0041 + (0.0033 * air[v] + 0.0028 * last[v]) * depth
    c.shimmer_frac[v] = 0.022 + (0.030 * air[v] + 0.019 * last[v]) * depth
    _join_suffixes(u, c)
    return c
