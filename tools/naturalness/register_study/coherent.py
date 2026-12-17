"""Rime-centered observations and physically separate pressure and coherence controls."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt, lfilter
from scipy.fft import rfft, irfft
from ..c0_dynamics.control import DB, HOP, SR, level
from . import accents, channels, pressure, legato, realign, tailmeter

LAG = np.arange(round(SR / 215.0), round(SR / 60.0) + 1)
FILTER = butter(3, (95.0, 3600.0), btype="bandpass", fs=SR, output="sos")
N = 1200


def repeated(x, t):
    """Maximum normalized autocorrelation. No F0 or voicing decisions in this score."""
    x = lfilter([1.0, -0.9], [1.0], sosfiltfilt(FILTER, np.asarray(x, float)))
    g = np.pad(x, N // 2)[t[:, None] + np.arange(N)]
    g -= g.mean(1, keepdims=True)
    ps = abs(rfft(g, n=2048)) ** 2
    dots = irfft(ps, n=2048)[:, LAG]
    e = np.cumsum(g * g, axis=1)
    left = e[:, N - 1 - LAG]
    right = e[:, -1, None] - e[:, LAG - 1]
    corr = dots / np.sqrt((left * right).clip(1.0e-36))
    return np.max(corr, 1).clip(0.0, 1.0)


def measurements(y, c, real=False):
    n = len(c.voiced)
    t = np.arange(n) * HOP + (0 if real else HOP // 2)
    db = accents.tensor(y, n, real)
    t = np.minimum(t, len(y) - 1)
    q = repeated(y, t)
    steady = tailmeter.regularity(y, t)[1]
    out = np.column_stack((db, q, steady))
    if not np.isfinite(out).all():
        raise ValueError("Incomplete descriptors")
    return out


def numbering(w):
    n = len(w)
    last = np.array([bool(d["punctuation"]) or j == n - 1 for j, d in enumerate(w)])
    first = np.r_[True, last[:-1]]
    j = np.arange(n)
    before = j - np.maximum.accumulate(np.where(first, j, 0))
    after = np.minimum.accumulate(np.where(last, j, n)[::-1])[::-1] - j
    return before, after


def membership(w, span, n):
    before, after = numbering(w)
    pos = np.full(n, -1, int)
    for j, (a, m, b) in enumerate(span):
        if np.any(pos[m:b] >= 0):
            raise ValueError("Overlapping rimes")
        pos[m:b] = j
    valid = pos >= 0
    return dict(
        all=valid,
        end=valid & (after[pos] == 0),
        near=valid & (after[pos] == 1),
        inside=valid & (after[pos] >= 2),
        head=valid & (before[pos] == 0),
    )


def pressure_at(c):
    db = level(c.log_env) / DB
    return db - np.percentile(db, 90.0)


def change(src, db):
    if db.shape != src.control.voiced.shape or not np.isfinite(db).all() or max(abs(db)) > 24.0:
        raise ValueError("Unexpected pressure correction")
    gain = np.exp(DB * db[:, None])
    return replace(src, magnitude_h=src.magnitude_h * gain, magnitude_n=src.magnitude_n * gain)


def diffuse(src, amount):
    """Move part of the generated energy from repeated pulses to fresh turbulence."""
    if (
        amount.shape != src.control.voiced.shape
        or not np.isfinite(amount).all()
        or min(amount) < 0.0
        or max(amount) > 1.0
    ):
        raise ValueError("Invalid opening")
    h, n = src.magnitude_h, src.magnitude_n
    drop = np.sin(0.5 * np.pi * amount[:, None]) ** 2
    altered = replace(
        src, magnitude_h=h * np.sqrt(1.0 - drop), magnitude_n=np.sqrt(n * n + h * h * drop)
    )
    # Match expected radiated total power (including LF tilt and harmonics), not just bin power.
    want = pressure.predict(src)["comb"]
    a = legato.power(altered, want)
    if not np.allclose(pressure.predict(a)["comb"], want, rtol=2.0e-8, atol=2.0e-14):
        raise ValueError("Mismatched power")
    return a


def diagnostic(c, w, b, s, t, p):
    """Privileged dissection on the W3 text timeline. No reference sound is used to excite it."""
    from . import release

    now = pressure_at(c)
    target = realign.sample(pressure_at(t), p)
    live = channels.fade((now + 36.0) / 12.0)
    # Smooth before gain limiting. No reference spectral shape or pitch is transferred.
    db = gaussian_filter1d(target - now, 1.8, mode="nearest").clip(-18.0, 10.0) * live
    a = change(s, db)
    absence = 1.0 - realign.sample(t.voiced.astype(float), p)
    d = gaussian_filter1d(absence, 1.25, mode="nearest").clip(0.0, 1.0)
    # Same distribution conditional on modeled voicing, shifted in time.
    displaced = d.copy()
    for mask in (c.voiced, ~c.voiced):
        displaced[mask] = np.roll(d[mask], int(mask.sum() * 0.5))
    flat = np.full_like(d, d[c.voiced].mean())
    g = release.envelope(w, b, len(c.voiced), release.load())
    return dict(
        w3=s,
        w8=release.adjust(s, g, release.load(), "joint"),
        pressure=a,
        open=diffuse(s, d),
        both=diffuse(a, d),
        constant=diffuse(a, flat),
        shift=diffuse(a, displaced),
    )
