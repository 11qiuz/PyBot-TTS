"""Sub-frame redistribution of *commanded band power* along a syllable transition.

No source or synthesized sample is shifted. Despite the term advance, all outputs
are fresh syntheses at the old pulse instants. Power at each frequency is
conserved on the control grid, not after excitation, filtering or mixing.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from ..c0_dynamics.excitation import HZ
from . import loops as lp, channels


@dataclass(frozen=True)
class Step:
    shift: float = 1.0
    band: str = "high"
    route: str = "air"
    events: str = "sibilant"
    rule: str = "move"
    repeats: int = 1

    def __post_init__(self):
        if not -1.0 <= self.shift <= 1.0 or self.repeats not in (1, 2, 3):
            raise ValueError("Unbounded transfer")
        if self.rule not in (
            "move",
            "smooth",
            "balance",
            "weaken",
            "strengthen",
        ) or self.route not in ("air", "joint"):
            raise ValueError("Unsupported redistribution")


FIRST = Step()
TRIALS = dict(
    base=Step(0.0),
    early=FIRST,
    late=Step(-1.0),
    half=Step(0.5),
    ten=Step(1.0, repeats=2),
    symmetric=Step(rule="smooth"),
    low=Step(-1.0, "low", "joint"),
    high=Step(1.0, "high", "joint"),
    common=Step(1.0, "all", "joint"),
    both=Step(0.5, "both", "joint"),
    all=Step(1.0, "high", "air", "all"),
    other=Step(1.0, "high", "air", "other"),
    equal=Step(1.0, rule="balance"),
    flatter=Step(1.0, rule="weaken"),
    stronger=Step(1.0, rule="strengthen"),
)


def fade_windows(w, t, n, events):
    """Each transition owns a disjoint interval between rime centers."""
    ids, points = lp.runs(w, t, n)
    fam = lp.family(w)[ids + 1]
    if events == "all":
        take = np.ones(len(ids), bool)
    elif events == "other":
        take = fam != "sibilant"
    elif events in ("sibilant", "aspirated", "sonorant", "stop", "friction", "vowel"):
        take = fam == events
    else:
        raise ValueError("Unknown event")
    return np.column_stack((points[ids[take]], points[ids[take] + 1] + 1))


def tilt(mode):
    upper = channels.fade((HZ - 1810.0) / 1320.0)
    lower = channels.fade((950.0 - HZ) / 510.0)
    if mode == "high":
        return upper
    if mode == "low":
        return lower
    if mode == "all":
        return np.ones_like(HZ)
    if mode == "both":
        return upper - lower
    raise ValueError("Unsupported band")


def redistribute(m, w, t, setting):
    if m.ndim != 2 or m.shape[1] != len(HZ) or np.min(m) < 0 or not np.isfinite(m).all():
        raise ValueError("Expected nonnegative finite magnitudes")
    scale = tilt(setting.band) * setting.shift
    if not np.any(scale):
        return m
    pairs = fade_windows(w, t, len(m), setting.events)
    p = m * m
    for a, b in pairs:
        if b - a < 5:
            continue
        # Zero transfer at both endpoints protects the common knot.
        d = np.minimum(np.arange(b - a), np.arange(b - a)[::-1])
        gate = channels.fade(d / 4.5)
        gate[[0, -1]] = 0.0
        current = p[a:b].copy()
        before = current.sum(0)
        for _ in range(setting.repeats):
            if setting.rule in ("move", "smooth"):
                pr = scale[None, :] * gate[:, None]
                if setting.rule == "smooth":
                    early = 0.5 * abs(pr)
                    late = early.copy()
                else:
                    early = pr.clip(0.0, 1.0)
                    late = (-pr).clip(0.0, 1.0)
                # Tangency of the intervals allows their endpoints to be shared.
                early[1] = 0.0
                late[-2] = 0.0
                dest = (1.0 - early - late) * current
                dest[:-1] += early[1:] * current[1:]
                dest[1:] += late[:-1] * current[:-1]
                current = dest
            else:
                # No displacement. A level taper across the same opening is an alternative.
                z = current[1:-1]
                g = gate[1:-1, None] * abs(scale[None, :])
                if setting.rule == "balance":
                    delta = 3.4 * np.linspace(1.0, -1.0, len(z))[:, None]
                else:
                    sign = 1.0 if setting.rule == "strengthen" else -1.0
                    rho = 10 * np.log10((z + 1.0e-18) / (z.mean(0) + 1.0e-18))
                    delta = sign * 0.15 * rho.clip(-24.0, 24.0)
                h = z * 10 ** (0.1 * g * delta)
                z[:] = h * (z.sum(0) / h.sum(0).clip(1.0e-30))
        if np.any(current < 0.0) or not np.allclose(
            current.sum(0), before, rtol=2.0e-12, atol=1.0e-15
        ):
            raise ValueError("Changed commanded energy")
        if not np.array_equal(current[[0, -1]], p[[a, b - 1]]):
            raise ValueError("Shared endpoints moved")
        p[a:b] = current
    out = np.sqrt(p)
    return out


def apply(src, w, t, setting=FIRST):
    if setting.shift == 0.0:
        return src
    if setting.route == "air":
        return replace(src, magnitude_n=redistribute(src.magnitude_n, w, t, setting))
    mag = np.hypot(src.magnitude_n, src.magnitude_h)
    val = redistribute(mag, w, t, setting)
    # Preserve the *receiving* frame's voicing and energy fraction.
    ratio = np.divide(src.magnitude_h, mag, out=np.zeros_like(mag), where=mag > 0.0)
    q = np.divide(src.magnitude_n, mag, out=np.ones_like(mag), where=mag > 0.0)
    changed = mag != val
    return replace(
        src,
        magnitude_h=np.where(changed, ratio * val, src.magnitude_h),
        magnitude_n=np.where(changed, q * val, src.magnitude_n),
    )
