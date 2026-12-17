"""Move power between a harmonic and its neighbouring air bins.

All operations are on real, generated amplitudes. Interpolated harmonic
gains have a two-knot plateau at each partial. The noise spectrum is a
partition of unity, shared between adjacent harmonic cells. Total radiated
power is conserved even for an irregular pitch trajectory (static model
per frame). A second treatment can additionally conserve the two source
totals, or change them by exactly the same amount in a different band.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from ..c0_dynamics.control import DB, SR
from ..c0_dynamics.excitation import HZ
from ..register_study import channels
from . import probe, carry

STEP = SR / 1024.0
MODES = ("off", "low", "uniform", "high", "matched_low", "matched_high", "swap", "global", "flat")


@dataclass(frozen=True)
class Cells:
    ids: np.ndarray
    pitch: np.ndarray
    positions: np.ndarray
    partial: np.ndarray
    air: np.ndarray
    index: np.ndarray
    frac: np.ndarray

    @classmethod
    def make(cls, src, mask):
        from pybot_singer.performance import source

        c = src.control
        if mask.shape != c.voiced.shape or np.any(mask & ~c.voiced) or not mask.any():
            raise ValueError("Use active voiced frames only")
        ids = np.flatnonzero(mask)
        f = c.f0_hz[ids]
        if f.min() <= 2 * STEP or f.max() > SR / 6:
            raise ValueError("Harmonics too close")
        g = np.exp(-DB * channels.loss(src, np.clip(HZ, 1.0, SR / 2 - 0.1)))
        g[0] = 0.0
        h = src.magnitude_h[ids] * g
        n = (src.magnitude_n[ids] * g) ** 2 * (2.0 / 1024)
        n[:, [0, -1]] *= 0.5
        r = np.arange(len(f))[:, None]
        count = np.ceil((SR / 2) / f).astype(int) - 1
        m = count.max()
        k = np.arange(1, m + 1)
        pos = (f[:, None] / STEP) * k
        z = np.minimum(pos, 511.999999)
        j = z.astype(int)
        amp = h[r, j] * (1.0 - (z - j)) + h[r, j + 1] * (z - j)
        lf = source._shape(c.rd[ids], source._MAX_HARM, wide=True)[0]
        ph = 2.0 * f[:, None] / SR * (amp * np.exp(lf[:, np.minimum(k, lf.shape[1]) - 1])) ** 2
        ph[pos >= 512] = 0.0
        # Each noise bin contributes to its two bracketing harmonics.
        coord = np.clip(HZ[None, :] / f[:, None], 1.0, count[:, None]) - 1.0
        left = np.minimum(m - 2, coord.astype(int))
        frac = coord - left
        key = r * m + left
        an = np.bincount(key.ravel(), (n * (1.0 - frac)).ravel(), len(f) * m)
        an += np.bincount(key.ravel() + 1, (n * frac).ravel(), len(f) * m)
        return cls(ids, f, pos, ph, an.reshape(ph.shape), left, frac)

    def deposit(self, src, delta, *, check=True):
        if delta.shape != self.air.shape or not np.isfinite(delta).all():
            raise ValueError("Invalid transfer")

        def divide(x, y):
            if np.any((x != 0) & (y <= 0)):
                raise ValueError("No source power")
            return np.divide(x, y, out=np.zeros_like(y), where=y > 0)

        h = 1.0 + divide(delta, self.partial)
        a = 1.0 - divide(delta, self.air)
        if min(a.min(), h.min()) < 0.18 or max(a.max(), h.max()) > 7.82:
            raise ValueError("Unstable transfer")
        r = np.arange(len(h))[:, None]
        left = self.index
        right = left + 1
        u = np.floor(self.positions[r, left]) + 1
        v = np.floor(self.positions[r, right])
        if np.any(u >= v):
            raise ValueError("Overlapping partials")
        # At frequencies below H1 and above the last partial the nearest
        # gain continues to the respective end of the spectrum.
        mix = channels.fade((np.arange(len(HZ))[None, :] - u) / (v - u))
        mix = np.where(self.frac <= 0.0, 0.0, np.where(self.frac >= 1.0, 1.0, mix))
        gh = np.sqrt((1.0 - mix) * h[r, left] + mix * h[r, right])
        ga = np.sqrt((1.0 - self.frac) * a[r, left] + self.frac * a[r, right])
        y = src.magnitude_h.copy()
        z = src.magnitude_n.copy()
        y[self.ids] *= gh
        z[self.ids] *= ga
        out = replace(src, magnitude_h=y, magnitude_n=z)
        if check:
            before = probe.shares(src)
            after = probe.shares(out)
            shift = np.zeros_like(before[0])
            shift[self.ids] = delta.sum(axis=1)
            for sign, x, y in zip((1, -1, 0), before, after, strict=True):
                if not np.allclose(x + sign * shift, y, rtol=1e-7, atol=1e-14):
                    raise ValueError("Radiated power mismatch")
        return out

    def allocate(self, gate, method):
        h, n = self.partial, self.air
        if method not in MODES:
            raise ValueError("Unknown band allocation")
        # A low-order core survives the dispersion of the upper partials.
        freq = self.positions * STEP
        lo = 1.0 - channels.fade((freq - 760.0) / 890.0)
        need = np.maximum(0.84 * (h + n) - h, 0.0)
        cap = np.minimum(6.65 * h, 0.78 * n)
        dose = gate[self.ids, None]
        low = lo * np.minimum(cap, need) * dose
        high = (1.0 - lo) * cap * dose
        cost = (1.0 - lo) * np.minimum(1.4 * n, 0.51 * h) * dose
        if method == "off":
            return np.zeros_like(low)
        if method in ("low", "flat"):
            return low
        if method == "high":
            return high

        def same(src, total):
            value = src.sum(1)
            return (
                src * np.divide(total, value, out=np.zeros_like(value), where=value > 0)[:, None]
            )

        if method == "uniform":
            return same(cap, low.sum(1))
        if method == "global":
            goal = np.maximum(0.81 * (h + n).sum(1) - h.sum(1), 0.0) * dose[:, 0]
            return same(cap, np.minimum(goal, cap.sum(1)))
        if method in ("matched_low", "matched_high"):
            total = np.minimum(low.sum(1), high.sum(1))
            return same(low if method == "matched_low" else high, total)
        total = np.minimum(low.sum(1), cost.sum(1))
        return same(low, total) - same(cost, total)


def active(src, spans, field, amount):
    """Apply only within voiced, leaking nuclei. No phonetic or speaker IDs."""
    c = src.control
    gate = carry.available(src, spans, c.f0_hz)
    drive = np.clip(amount * field.leak / 0.43, 0.0, 1.0)
    return gate * channels.fade(drive)


def adjust(item, field, amount, method="low"):
    if method not in MODES:
        raise ValueError("Invalid power allocation")
    if field is None or method == "off":
        return item
    gate = active(item.src, item.spans, field, amount)
    if not np.any(gate > 0):
        return item
    p = Cells.make(item.src, gate > 0)
    shift = p.allocate(gate, method)
    if not np.any(shift):
        return item
    if method == "flat":
        # Exactly the same total conversion, but one gain per source.
        delta = np.zeros(len(gate))
        delta[p.ids] = shift.sum(1) / (p.partial + p.air).sum(1)
        return replace(item, src=carry.apply(item.src, delta))
    return replace(item, src=p.deposit(item.src, shift))
