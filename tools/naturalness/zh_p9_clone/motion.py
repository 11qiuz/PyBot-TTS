"""Map tone-pair gestures and relative effort to a newly articulated clock."""

from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter1d as gf, median_filter, minimum_filter1d, maximum_filter1d

from ..zh_p9_trajectory_match import DB, FREQ, rms_db
from .predictors import EFFORT, VOICING, consonant, N_ON, N_VO, N
from .accents import inflect


def sample(bank, u, j, k):
    # Align both voiced rime endpoints while retaining the measured
    # motion of the onset. The original controls never become excitation.
    c = u.control
    start, s, r = u.spans[j]
    row = bank.tokens[k]
    a = int(row["start"])
    b = int(row["end"])
    m = a + int(row["split"])
    h = bank.frames[a:b]
    levels = h["level"].astype(float)
    f = h["pitch"].astype(float)
    vv = (f > 60.0) & (levels > -43.0)
    ix = np.flatnonzero(vv)
    valid = ix[ix >= m - a]
    where = np.flatnonzero(c.voiced[s:r]) + s
    pos = np.arange(start, r)
    if len(valid) >= 3 and len(where) >= 3:
        xd = np.array([start - 0.5, s - 0.5, where[0], where[-1], r - 0.5])
        yd = np.array([a - 0.5, m - 0.5, valid[0] + a, valid[-1] + a, b - 0.5])
        moved = np.interp(pos, xd, yd) - a
    else:
        moved = np.interp(pos, [start - 0.5, s - 0.5, r - 0.5], [a - 0.5, m - 0.5, b - 0.5]) - a
    moved = moved.clip(0.0, len(f) - 1)
    if len(ix):
        pitch = 12.0 * np.log2(f[ix] / row["register"])
        stable = median_filter(pitch, 3, mode="nearest")
        pitch = stable + (pitch - stable).clip(-1.3, 1.3)
        p = np.interp(moved, ix, pitch.clip(-11.5, 11.0))

        return p
    return np.zeros(len(pos))


def pitch(arcs, u, c):
    src = u.control
    v = src.voiced
    if not v.any():
        raise ValueError("No voiced vowel survived the selected path")
    f = src.f0_hz
    pos = np.arange(len(v))
    st = np.interp(pos, pos[v], 12.0 * np.log2(f[v] / 238.0))
    goal = st.copy()
    residual = st - gf(st, 1.5)
    for i, (w, (start, s, r)) in enumerate(zip(u.units, u.spans, strict=True)):
        a, b, L, R = w["pair"]
        A = sample(arcs.v, u, i, a)
        B = sample(arcs.v, u, i, b) if b != a else A
        phase = ((np.arange(start, r) - s + 0.5) / (r - s)).clip(0.0, 1.0)
        right = 0.5 - 0.5 * np.cos(np.pi * np.clip((phase - 0.25) / 0.51, 0.0, 1.0))
        pred = np.interp(phase, np.linspace(0.0, 1.0, 16), w["expect"][:16])
        p = (A + L[0] + c.reg * arcs.ratio[a]) * (1.0 - right) + (B + R[0] + c.reg * arcs.ratio[b]) * right
        goal[start:r] = (pred + c.contour * (p - pred) + c.emphasis * w["arc_raise"]) * c.spread
    run = np.interp(pos, pos[v], goal[v])
    shift = gf(run, 1.25) + 0.37 * residual.clip(-1.15, 1.15)
    f[v] = 238.0 * np.exp2(shift[v].clip(-11.85, 11.25) / 12.0)
    inflect(u)


def coordinates(start, s, r):
    i = np.arange(start, r)
    a = (i - s + 0.5) / (r - s)
    z = np.where(i < s, N_ON * (i - start + 0.5) / max(1, s - start), N_ON + a * N_VO) - 0.5
    return i < s, np.clip(z, 0.0, N - 1), 0.5 - 0.5 * np.cos(np.pi * np.clip((a - 0.23) / 0.54, 0.0, 1.0))


def effort(u, arcs):
    """Adjust the broad level trajectory but protect closures and releases."""
    c = u.control
    db = rms_db(c.log_env)
    lev = np.zeros_like(db)
    for w, (start, s, r) in zip(u.units, u.spans, strict=True):
        a, b, _, _ = w["pair"]
        y = w["expect"]
        on, z, right = coordinates(start, s, r)
        tmp = np.arange(N)
        similar = arcs.features.consonant[a] == consonant(w["onset"])
        weight = 0.77 * np.where(on, 0.73 if similar else 0.0, 1.0)
        weight *= np.where(w["tone"] == 5, 1.0, np.where(z >= 0.83 * N, 0.84, 1.0))
        diff_a = np.interp(z, tmp, arcs.r[a, EFFORT])
        diff_b = np.interp(z, tmp, arcs.r[b, EFFORT])
        target = (np.interp(z, tmp, y[EFFORT]) + weight * (diff_a + right * (diff_b - diff_a))).clip(
            -29.0, 8.0
        )
        x = db[start:r]
        cent = np.percentile(x, 75.0)
        g = (w["target_db"] - cent) * 0.93
        mask = np.where(on, 0.59 if similar else 0.36, 1.0) * np.clip((x + 51.0) / 17.0, 0.0, 1.0)
        d = gf(target - (x - cent), 1.25)
        lev[start:r] = np.clip(g, -8.0, 8.0) * np.where(on, 0.81, 1.0) + 0.68 * d.clip(-10.0, 6.0) * mask
    gain = gf(lev, 1.36) * np.clip((db + 57.0) / 16.0, 0.0, 1.0)
    offset = 0.19 * gf(gain, 1.86).clip(-6.0, 4.0)
    tilt = np.log2(FREQ.clip(115.0, 7600.0) / 800.0)
    c.log_env[:] += DB * offset[:, None] * tilt[None, :]
    c.log_env[:] += DB * (db + gain - rms_db(c.log_env))[:, None]


def restore_level(src, out, amount=0.53):
    """Preserve part of the phrasing lost during speaker conversion."""
    if not out.voiced.any():
        return
    x = rms_db(src.log_env)
    delta = x - rms_db(out.log_env)
    target = delta - np.median(delta[out.voiced])
    out.log_env[:] += (
        DB * amount * (gf(target, 1.21) * np.clip((x + 47.0) / 16.0, 0.0, 1.0)).clip(-5.0, 4.0)[:, None]
    )


def relieve(c, u, arcs):
    """Use predicted loss of periodicity only after speaker conversion."""
    v = c.voiced
    q = c.f0_hz
    x = rms_db(c.log_env)
    if not v.any():
        return c
    k = np.flatnonzero(v)
    hz = np.median(q[k])
    st = 12.0 * np.log2(q[k] / hz)
    pos = np.arange(len(v))
    f = np.interp(pos, k, st)
    aperiodic = np.zeros(len(v))
    joins = np.zeros(len(v))
    fatigue = np.zeros(len(v))
    ends = np.zeros(len(v))
    inside = np.zeros(len(v), bool)
    for j, (w, (start, s, r)) in enumerate(zip(u.units, u.spans)):
        a, d, L, R = w["pair"]
        y = w["expect"]
        on, z, right = coordinates(start, s, r)
        y0 = np.interp(z, np.arange(N), y[VOICING])
        er = (
            np.interp(z, np.arange(N), arcs.r[a, VOICING]) * (1.0 - right)
            + np.interp(z, np.arange(N), arcs.r[d, VOICING]) * right
        )
        weak = 1.0 - (y0 + 0.50 * er)
        other = np.maximum((0.84 - y0) * 0.98, 0.0)
        ap = np.maximum(weak, other)
        ap[on] *= 0.13
        aperiodic[start:r] = ap.clip(0.0, 1.0)
        inside[s:r] = True
        if w["tone"] == 3:
            fatigue[s:r] = 0.86
        if w["tone"] == 2:
            fatigue[s:r] = 0.22
        if w["tone"] == 5:
            fatigue[s:r] = 0.33
        if w["pause_after_ms"] >= 35.0 or j + 1 == len(u.spans):
            ends[s:r] = np.linspace(0.0, 1.0, r - s) ** 2
        if j and u.spans[j - 1][-1] == start:
            if v[start - 1] and v[start] and w["onset"] in ("", "l", "m", "n", "r"):
                joins[start - 1 : start + 1] = 1.0
    under = gf(aperiodic, 1.28)
    low = np.clip((-gf(f, 2.05) - 2.0) / 4.8, 0.0, 1.0)
    weak = np.clip((np.percentile(x[v], 75) - x - 4.0) / 11.0, 0.0, 1.0)
    mask = (0.78 * under + 0.16 * low * (0.56 + fatigue) + 0.1 * weak + 0.17 * ends).clip(0.0, 1.0)
    power = np.maximum(0.0, mask - 0.09) / 0.91
    # No hard gate in strong vowels unless there is sustained loss of
    # harmonicity in comparable speech. Never erase a whole nucleus.
    off = inside & (mask > 0.46) & (under > 0.22)
    off |= (ends > 0.77) & (weak > 0.69) & (under > 0.12)
    off &= maximum_filter1d(minimum_filter1d(off, 3), 3)
    for start, s, r in u.spans:
        if (v[s:r] & ~off[s:r]).sum() < min(5, (r - s) // 3):
            off[s:r] = False
    v[off] = False
    # A partly periodic low vowel can be irregular between cycles.
    if c.jitter_frac is None:
        c.jitter_frac = np.full(len(v), 0.0055)
    if c.shimmer_frac is None:
        c.shimmer_frac = np.full(len(v), 0.025)
    c.jitter_frac[:] = np.clip(c.jitter_frac + 0.064 * power, 0.0, 0.105)
    c.shimmer_frac[:] = np.clip(c.shimmer_frac + 0.13 * power, 0.0, 0.21)
    c.bap[v, :4] = np.clip(c.bap[v, :4] + 0.66 * power[v, None] * [0.78, 0.76, 0.56, 0.42], 0.004, 0.84)
    gain = -0.22 * gf(2.7 * power + 3.8 * off, 1.15)
    c.log_env[:] += DB * gain[:, None]
    k = np.flatnonzero(v)
    if len(k):
        f = np.interp(pos, k, f[k])
        smooth = gf(maximum_filter1d(joins, 9), 2.54)
        f += 0.90 * smooth * (gf(f, 4.83) - f).clip(-3.0, 3.0)
        q[v] = np.clip(hz * np.exp2(f[k] / 12.0), 60.0, 490.0)
    q[~v] = 0.0
    return c
