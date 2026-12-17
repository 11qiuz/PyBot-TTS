"""Measure fast cross-band coupling, period similarity, and their separate costs."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.signal import sosfiltfilt
from ..c0_dynamics.control import HOP, SR
from . import modulation as mod, oracle

LABELS = ("v", "on", "off", "uv")
LAGS = np.arange(-72, 73, 6)


def curves(x, t):
    a = x[t][:, [0, 0, 1]]
    a -= a.mean(0)
    b = x[t[:, None] + LAGS[None, :]][:, :, [1, 2, 2]]
    b -= b.mean(0)
    norm = np.sqrt((a * a).sum(0) * (b * b).sum(0)).clip(1.0e-20)
    return ((a[:, None, :] * b).sum(0) / norm).clip(-1, 1)


def periodic(y, c, z, origin):
    """A local one-period comparison using the command pitch, with a tolerance view."""
    a = z.centers[z.groups["v"]]
    t = a + origin
    lag = (SR / c.f0_hz[a // HOP]).clip(60.0, 420.0)
    r = np.arange(-288, 288)[None, :]
    window = np.hanning(576)
    out = []
    for f in mod.IIR:
        x = sosfiltfilt(f, np.asarray(y, float))

        def pair(shift):
            p = t[:, None] - 0.5 * (lag[:, None] + shift) + r
            q = p + lag[:, None] + shift

            def sample(idx):
                j = np.floor(idx).astype(int)
                if j.min() < 0 or j.max() + 1 >= len(x):
                    raise ValueError("Pitch site outside signal")
                d = idx - j
                return (1 - d) * x[j] + d * x[j + 1]

            i, j = sample(p), sample(q)
            return 2 * ((i * j) @ window) / (((i * i + j * j) @ window).clip(1.0e-16))

        u = np.stack([pair(k) for k in (-2, -1, 0, 1, 2)])
        out.extend((u[2], u.max(0)))
    return np.stack(out, axis=1)


@dataclass(frozen=True)
class Reading:
    terms: dict
    traces: dict
    cycles: np.ndarray
    bands: tuple


def read(y, c, z, real=False, groups=LABELS):
    origin = 0 if real else HOP // 2
    terms, traces = {}, {}
    x = mod.ratios(y)
    for k in groups:
        t = z.centers[z.groups[k]] + origin
        if len(t) < 4:
            raise ValueError("Insufficient samples")
        t = (t[:, None] + np.arange(-60, 60, 12)).ravel()
        r = curves(x, t)
        d = mod.describe(x, t)
        if not np.allclose(r[len(r) // 2], [d[key] for key in mod.LABELS], atol=2.0e-12):
            raise ValueError("Correlation mismatch")
        traces[k] = r
        d.update(
            peak=float(r.max(0).mean()),
            area=float(r.mean()),
            slope=float(np.mean(np.abs(np.diff(r, axis=0)))),
        )
        terms.update({k + "_" + a: b for a, b in d.items()})
    terms["gap"] = terms["on_corr"] - terms["off_corr"]
    terms["peak_gap"] = terms["on_peak"] - terms["off_peak"]
    terms["crest"] = float(np.max(abs(y)) / np.std(y))
    cycles = periodic(y, c, z, origin)
    for j, band in enumerate(("low", "mid", "high")):
        terms[band + "_r"] = float(cycles[:, 2 * j].mean())
        terms[band + "_p"] = float(cycles[:, 2 * j + 1].mean())
    return Reading(terms, traces, cycles, oracle.analysis(y, len(c.voiced), real))


def rms(x):
    return float(np.mean(x**2) ** 0.5)


def score(ref, obs, c=None):
    """With c omitted, compare marginal distributions only, with no time alignment."""
    out = dict(obs.terms)
    out.update({"err_" + k: abs(obs.terms[k] - v) for k, v in ref.terms.items()})
    for k in ref.traces:
        d = obs.traces[k] - ref.traces[k]
        out[k + "_curve"] = rms(d)
        out[k + "_tips"] = rms(obs.traces[k].max(0) - ref.traces[k].max(0))
        out[k + "_zero"] = rms(d[len(d) // 2])
        out[k + "_spread"] = rms(
            np.array([out["err_" + k + "_sd_" + b] for b in ("low", "mid", "high")])
        )
    out["curve"] = rms(np.array([out[k + "_curve"] for k in LABELS]))
    out["period"] = rms(np.array([out["err_" + k + "_r"] for k in ("low", "mid", "high")]))
    if c is not None:
        from types import SimpleNamespace

        p = SimpleNamespace(expected=c, valid=np.ones(len(c.voiced), bool))
        out.update(oracle.metric(ref.bands, obs.bands, p))
        diff = obs.cycles - ref.cycles
        out["period_local"] = rms(diff[:, ::2])
        out["tol_local"] = rms(diff[:, 1::2])
    return out
