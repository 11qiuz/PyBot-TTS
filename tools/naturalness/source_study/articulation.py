"""W60. Exact timing of phone groups on the 5 ms synthesis grid.

A length is an interval in spoken events, independent of spelling. Only
voiced runs inside selected nuclei can move. No audio signal is accepted.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from ..c0_dynamics.control import validate, HOP, SR
from ..c0_dynamics.public import FIELDS
from ..register_study import cadence, legato
from ..harmonic_study import performance as pf, mixture as m, energy_clock

MS = 1000 * HOP // SR


@dataclass(frozen=True, order=True)
class Length:
    first: int
    end: int
    frames: int
    nucleus: bool = False

    def __post_init__(self):
        if (
            any(type(v) is not int for v in (self.first, self.end, self.frames))
            or self.first < 0
            or self.end <= self.first
            or not 0 < self.frames <= 6000
            or type(self.nucleus) is not bool
            or (self.nucleus and self.end - self.first != 1)
        ):
            raise ValueError("时长位置无效。单段上限为 30 秒，韵长只作用于一个发音单元")

    def bounds(self, spans):
        if self.end > len(spans):
            raise ValueError("时长超出发音单元范围")
        return int(spans[self.first, int(self.nucleus)]), int(spans[self.end - 1, 2])


@dataclass(frozen=True)
class Grid:
    pos: np.ndarray
    spans: np.ndarray
    touched: np.ndarray
    logs: tuple


def distribute(n, target, maximum=3.0):
    """Box-constrained weighted least squares, then balanced integer rounding.

    Minimize sum((l_i-n_i)**2/n_i) over lengths l, subject to the sum and
    box constraints. Very short voiced islands keep both endpoints.
    """
    n = np.asarray(n)
    if (
        n.ndim != 1
        or n.dtype.kind not in "iu"
        or (n < 1).any()
        or not 1 <= maximum <= 25
        or type(target) is not int
    ):
        raise ValueError("Bad run allocation")
    lo = np.maximum(np.minimum(n, 7), np.ceil(0.5 * n).astype(int))
    hi = np.where(n < 3, n, np.floor(maximum * n).astype(int))
    if not lo.sum() <= target <= hi.sum():
        raise ValueError(f"需要 {target} 帧有声音，范围是 {lo.sum()} 至 {hi.sum()}")
    if target == int(n.sum()):
        return n.copy()
    a, b = 0.0, maximum
    for _ in range(55):
        z = (a + b) / 2.0
        if np.clip(z * n, lo, hi).sum() < target:
            a = z
        else:
            b = z
    f = np.clip(0.5 * (a + b) * n, lo, hi)
    v = np.floor(f + 1e-10).astype(int)
    k = int(target - v.sum())
    # Start from the floors and refine by the discrete cost. A feasible
    # result is optimal if no one-frame exchange can reduce its cost.
    if k < 0:
        raise ValueError("Infeasible rounding")
    for _ in range(k):
        v[int(np.argmin(np.where(v < hi, (2 * (v - n) + 1) / n, np.inf)))] += 1
    for _ in range(len(n) + 1):
        add = np.where(v < hi, (2 * (v - n) + 1) / n, np.inf)
        sub = np.where(v > lo, (-2 * (v - n) + 1) / n, np.inf)
        i, j = int(np.argmin(add)), int(np.argmin(sub))
        if add[i] + sub[j] >= -1e-12:
            break
        v[i] += 1
        v[j] -= 1
    else:
        raise ValueError("Length allocation did not settle")
    if v.sum() != target or (v < lo).any() or (v > hi).any():
        raise ValueError("Infeasible duration")
    return v


def positions(a, b, length):
    if length == b - a:
        return np.arange(a, b, dtype=float)
    if min(length, b - a) < 2:
        raise ValueError("Too few endpoint controls")
    # Anchor first and last frames. Prefer the centre over the attack and
    # release, especially when sustaining one note for a long time.
    t = np.arange(b - a, dtype=float)
    u = (t[:-1] + 0.5) / t[-1]
    w = 0.08 + np.sin(np.pi * u) ** 2
    w /= w.mean()
    d = length - (b - a)
    if d < 0:
        w = 0.23 * w + 0.77
    x = np.r_[0.0, np.cumsum(1.0 + w * d / (b - a - 1))]
    if (np.diff(x) <= 0).any():
        raise ValueError("Non-monotone vowel")
    p = np.interp(np.linspace(0.0, x[-1], length), x, t) + a
    p[0], p[-1] = a, b - 1
    return p


def plan(item, requests, *, maximum=3.0):
    requests = tuple(requests)
    spans = item.spans
    v = item.src.control.voiced
    if (
        spans.ndim != 2
        or spans.shape[1] != 3
        or spans.dtype.kind not in "iu"
        or not len(spans)
        or np.min(spans) < 0
        or np.max(spans) > len(v)
        or np.any(np.diff(spans.astype(int).ravel()) < 0)
    ):
        raise ValueError("Bad articulation spans")
    last = 0
    logs = []
    runs = []
    for req in sorted(requests):
        if not isinstance(req, Length) or req.first < last:
            raise ValueError("时长范围重叠")
        last = req.end
        a, b = req.bounds(spans)
        windows = [
            (int(i + x), int(i + y))
            for _, i, j in spans[req.first : req.end]
            for x, y in cadence.runs(v[i:j])
        ]
        n = np.array([j - i for i, j in windows], int)
        held = int(b - a - n.sum())
        try:
            sizes = distribute(n, req.frames - held, maximum)
        except ValueError as err:
            raise ValueError(
                f"第 {req.first+1} 至 {req.end} 个发音单元固定部分 {held*MS} 毫秒。{err}"
            ) from err
        runs.extend(
            (i, j, int(k)) for (i, j), k in zip(windows, sizes, strict=True) if k != j - i
        )
        logs.append(
            dict(
                first=req.first + 1,
                last=req.end,
                nucleus=req.nucleus,
                original_ms=(b - a) * MS,
                target_ms=req.frames * MS,
                held_ms=held * MS,
                original_runs=n.tolist(),
                output_runs=sizes.tolist(),
            )
        )
    x, mask = [], []
    last = 0
    for i, j, k in runs:
        x.extend([np.arange(last, i, dtype=float), positions(i, j, k)])
        mask.extend([np.zeros(i - last, bool), np.ones(k, bool)])
        last = j
    x.append(np.arange(last, len(v), dtype=float))
    mask.append(np.zeros(len(v) - last, bool))
    pos = np.concatenate(x)
    if not np.all(np.diff(pos) > 0.0):
        raise ValueError("Time reversal")
    p = np.searchsorted(pos, spans)
    for req in requests:
        a, b = req.bounds(p)
        if b - a != req.frames:
            raise ValueError("Duration drift")
    return Grid(pos, p, np.concatenate(mask), tuple(logs))


def warp(item, g):
    if not g.touched.any():
        return item
    p = g.pos
    src = item.src
    c = src.control
    before = p.astype(int)
    follow = np.minimum(before + 1, len(c.voiced) - 1)
    if np.any((p != before) & (c.voiced[before] != c.voiced[follow])):
        raise ValueError("Interpolated across voicing boundary")
    out = c.copy()
    for k in FIELDS:
        x = getattr(c, k)
        setattr(out, k, x[before].copy() if k == "voiced" else pf.interp(x, p))
    out.n_samples = c.n_samples + HOP * (len(p) - len(c.voiced))
    s = replace(
        src,
        control=validate(out),
        magnitude_h=energy_clock.rms(src.magnitude_h, p),
        magnitude_n=energy_clock.rms(src.magnitude_n, p),
    )
    want = pf.interp(m.power(src), p)
    s = legato.power(s, want)
    keep = ~g.touched
    for k in ("magnitude_h", "magnitude_n"):
        getattr(s, k)[keep] = getattr(src, k)[before[keep]]
    if not np.allclose(m.power(s), want, atol=1.0e-15, rtol=5.0e-8):
        raise ValueError("Warp changed predicted power")
    return pf.Reading(s, g.spans, pf.interp(item.pos, p))


def verify(item, edited, g):
    """All unedited controls must be bit-identical after undoing the shift."""
    same = ~g.touched
    take = g.pos[same].astype(int)
    if not np.array_equal(g.pos[same], take) or not np.array_equal(
        item.pos[take], edited.pos[same]
    ):
        raise ValueError("Nonlocal timing change")
    for attr in FIELDS:
        if not np.array_equal(
            getattr(edited.src.control, attr)[same], getattr(item.src.control, attr)[take]
        ):
            raise ValueError("Nonlocal control change " + attr)
    for k in ("magnitude_h", "magnitude_n"):
        if not np.array_equal(getattr(edited.src, k)[same], getattr(item.src, k)[take]):
            raise ValueError("Nonlocal source change " + k)
    v, w = item.src.control.voiced, edited.src.control.voiced
    if not np.array_equal(v[np.r_[True, np.diff(v)]], w[np.r_[True, np.diff(w)]]):
        raise ValueError("Voicing run changed")
    if not np.array_equal(
        np.diff(item.spans[:, :2], axis=1), np.diff(edited.spans[:, :2], axis=1)
    ):
        raise ValueError("Onset duration changed")
