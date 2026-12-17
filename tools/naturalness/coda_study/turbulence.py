"""Reshape only freshly synthesized turbulent pressure. Never consume a reference signal."""

from __future__ import annotations
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, distance_transform_edt
from ..c0_dynamics.control import HOP
from ..register_study import air_budget as ab


@dataclass(frozen=True)
class Setting:
    projection: str = "none"
    budget: str = "none"
    bands: int = 20
    strength: float = 0.9
    depth: float = 0.8
    passes: int = 2

    def __post_init__(self):
        if (
            self.projection not in ("real", "imag", "none")
            or self.budget not in ("none", "bands", "detail")
            or not 8 <= self.bands <= 64
            or not 0.0 <= self.strength <= 1.0
            or not 0.0 <= self.depth <= 1.0
            or not 1 <= self.passes <= 4
        ):
            raise ValueError("Unsupported airflow intervention")


def mask(c):
    # One frame of taper at each edge of the voiced region, no changes to silence or releases.
    active = np.repeat(c.voiced, HOP)
    d = distance_transform_edt(np.r_[False, active, False])[1:-1]
    return np.sin(0.5 * np.pi * np.minimum(1.0, d / (1.35 * HOP))) ** 2


def measure(target, win):
    # Weighted spectral power of independent white excitation, same Hann analysis.
    p = gaussian_filter1d(target**2, ab.NFFT / (ab.WIN * np.sqrt(3.0)), axis=1, mode="reflect")
    t = np.arange(len(p) + 1)[:, None] + ab.STEPS
    return np.einsum("ijk,j->ik", np.pad(p, ((3, 3), (0, 0)))[t + 3], win)


def block(q, bank):
    return np.abs(q) ** 2 @ bank


def gain(r, p, depth, floor):
    return np.exp(depth * np.tanh(0.5 * np.log((r + floor) / (p + floor))))


def shape(src, h, n, opts):
    if opts is None or opts.budget == "none" and opts.projection == "none":
        return n
    size = len(n)
    if size != len(src.control.voiced) * HOP or h.shape != n.shape or n.ndim != 1:
        raise ValueError("Invalid branches")
    frm = ab.Frame.make(size)
    w = mask(src.control)
    bank = ab.split(opts.bands)
    pulses = frm.analyze(h)
    if opts.projection == "imag":
        pulses *= 1j
    pp = block(pulses, bank)
    g = frm.analyze(n)
    old = block(g, bank)
    fine = measure(src.magnitude_n, ab.KERNEL)
    budget = fine @ bank
    eps = max(1.0e-22, 1.0e-9 * float(np.mean(pp + old)))
    target = old if opts.budget == "none" else (1.0 - opts.depth) * old + opts.depth * budget
    for j in range(opts.passes):
        if opts.projection != "none":
            # Per-band real scalar projection. The quadrature arm is a directional control.
            scale = (g * pulses.conj()).real @ bank
            beta = scale / (pp + 0.01 * block(g, bank) + eps)
            g = g - opts.strength * (beta @ bank.T) * pulses
        if opts.budget == "detail":
            # No pitch or selected time lag is used in this operation.
            current = gaussian_filter1d(np.abs(g) ** 2, 0.58, axis=1, mode="reflect")
            g *= gain(fine, current, opts.depth, eps)
        g *= gain(target, block(g, bank), 1.0, eps) @ bank.T
        candidate = frm.add(g)
        out = n + w * (candidate - n)
        if j + 1 < opts.passes:
            g = frm.analyze(out)
    if not np.all(np.isfinite(out)) or not np.array_equal(out[w == 0.0], n[w == 0.0]):
        raise ValueError("Nonvocal change")
    return out
