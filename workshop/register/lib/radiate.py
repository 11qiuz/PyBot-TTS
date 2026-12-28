"""Five-clip registration. Radiate."""

from __future__ import annotations


from common import *

from cells import fft

from cells import pulse_clock

from cells import rowinterp

from cells import take

from cells import GRID

from cells import DF

from cells import LN

from cells import logpower

from cells import min_angle

from cells import overlap

from cells import Stream

from wander import add_pulses

from decoder import norm_cells

from decoder import gauss

from scipy.special import expit

from dataclasses import dataclass

import guardphone as L

LENGTH = 1024

def angle(f, period, *, mixed=0.0, corner=0.91, band=0.33, spread=0.0, knee=1070.0, centering=0.15):
    u = f[None, :] * period[:, None] / SR
    a = 2.0 * mixed * np.arctan2(2.0 * band * u, band ** 2 + corner ** 2 - u * u)
    dispersive = f - knee * np.arctan(f / knee) - centering * f
    return a - 2 * np.pi * spread * (period[:, None] / SR) * dispersive[None, :]

def pulses(s, t, T, *, phase=1.0, damp=0.0, **params):
    f = fft.rfftfreq(LENGTH, 1 / SR)
    amp = np.exp(0.5 * LN * s.db) * np.sqrt(SR / 2)
    db = take(s.db, t / HOP)
    response = min_angle(db) * phase
    gain = take(amp * np.sqrt(1.0 - s.noise), t / HOP)
    g = rowinterp(gain, (f / DF)[None, :]) * np.sqrt(T)[:, None]
    a = rowinterp(response, (f / DF)[None, :])
    k = np.rint(t).astype(int)
    a += angle(f, T, **params)
    a -= 2 * np.pi * (t - k)[:, None] * (f / SR)
    z = g * np.exp(1j * a)
    z *= 1.0 - np.exp(-0.5 * (f[None, :] * T[:, None] / (0.29 * SR)) ** 2)
    if damp:
        z *= 10 ** (-damp * expit((f[None, :] - 2130.0) / 420.0) / 20.0)
    z[:, 0] = z[:, -1] = 0
    imp = fft.fftshift(fft.irfft(z, axis=1), axes=1) * signal.windows.tukey(LENGTH, 0.4)
    return add_pulses(k, imp, len(s) * HOP)

def airflow(s, t, seed, *, gate=0.68, early=0.0, low=0.0, turbulence=0.0):
    n = len(s) * HOP
    rng = np.random.default_rng(seed + 1234)
    if len(t) > 1 and gate > 0.0:
        ph = np.interp(np.arange(n), t, np.arange(len(t)))
        mod = gate * np.interp(np.arange(n) / HOP, np.arange(len(s)), (s.f0 > 0).astype(float))
        env = (1.0 + mod * np.cos(2 * np.pi * (ph + early))) / np.sqrt(1.0 + 0.5 * mod ** 2)
    else:
        env = 1.0
    air = rng.normal(size=n) * env
    if turbulence:
        r = gauss(rng.standard_normal(len(s)), 1.1)
        air *= np.interp(np.arange(n) / HOP, np.arange(len(s)), np.exp(turbulence * r))
    LL = 4 * HOP
    f = fft.rfftfreq(LL, 1 / SR)
    amp = np.exp(0.5 * LN * s.db) * np.sqrt(SR / 2)
    g = rowinterp(amp * np.sqrt(s.noise), (f / DF)[None, :])
    g[:, 0] = 0
    if low:
        hp = expit((0.88 * s.f0[:, None] - f[None, :]) / 53.0) * (s.f0[:, None] > 0)
        g *= 10 ** (-low * hp / 20.0)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(air, LL // 2), LL)[::HOP][:len(s)]
    w = signal.windows.hann(LL, sym=False)
    u = fft.irfft(fft.rfft(frames * w, axis=1) * g, axis=1) * w / 1.5
    return overlap(np.arange(len(s)) * HOP, u, n)

def voice(tr, seed, *, scatter=0.001, feedback=0.38, edge=0.9, gate=0.68, early=0.0, air=0.0, low=0.0, turbulence=0.0, **params):
    s0 = tr.s
    v = s0.f0[:, None] > 0
    if air:
        p = np.interp(GRID, [0, 300, 760, 1200, 2300, 4200, 9500, 12000], [0.0, 0.03, 0.18, 0.31, 0.6, 0.9, 1.0, 1.0])
        q = s0.noise
        q = np.where(v, q + air * p * (1.0 - q if air > 0 else q), 1.0)
        s0 = Stream(s0.f0, s0.db, np.clip(q, 0.0002, 1.0))
    s = norm_cells(s0, tr.level, breath=1.0, edge=edge)
    t, T = pulse_clock(s.f0, seed, scatter)
    y = pulses(s, t, T, **params)
    y += airflow(s, t, seed, gate=gate, early=early, low=low, turbulence=turbulence)
    if feedback:
        w = np.hanning(4 * HOP)
        w /= w.sum()
        level = logpower(signal.fftconvolve(y * y, w, mode='same')[::HOP])
        gain = np.exp(0.5 * LN * feedback * gauss(np.clip(tr.level - level, -6, 6), 1.55))
        y *= np.interp(np.arange(len(y)) / HOP, np.arange(len(s)), gain)
    return y

@dataclass
class Task:
    tr: object
    seed: int
    raw: np.ndarray
    goal: np.ndarray
    guide: np.ndarray
    result: np.ndarray
    text: L.Text
