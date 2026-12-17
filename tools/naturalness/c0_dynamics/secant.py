"""What does a drifting harmonic spacing identify about unobserved magnitudes?

Only real levels are supplied. k is the odd harmonic to hide. The four
observed harmonics in each window are k-3, k-1, k+1 and k+3, all even.
Time is the middle dimension: previous, now, next.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .control import SR

OFFSETS = np.array([-3, -1, 1, 3])
FLANKS = [0, 2]


def echo(hz, cycles=160, reflection=0.5):
    """Magnitude of the stable causal filter (1-r)/(1-r z^-N), in dB."""
    if not isinstance(cycles, int) or cycles < 2 or not 0 <= reflection < 1:
        raise ValueError("Expected a stable positive feedback and an integer period")
    a = (1.0 - reflection) ** 2
    b = a + 4.0 * reflection * np.sin(np.pi * cycles * np.asarray(hz) / SR) ** 2
    return 10.0 * np.log10(a / b)


def inverse_power(hz, resonance, radius):
    """One real-conjugate pole pair. 1/|H|^2 is quadratic in cos(w)."""
    x = np.cos(np.asarray(hz) * 2.0 * np.pi / SR)
    mu = np.cos(np.asarray(resonance) * 2.0 * np.pi / SR)
    return ((1.0 + radius**2) * x - 2.0 * radius * mu) ** 2 + (1.0 - radius**2) ** 2 * (1.0 - x * x)


def matched_pair(r, low, high, test):
    """Normalize a pole pair so both endpoints measure zero dB."""
    u = (np.cos(2 * np.pi * low / SR) + np.cos(2 * np.pi * high / SR)) / 2
    resonance = np.arccos(2 * r * u / (1 + r**2)) * SR / (2 * np.pi)
    power = inverse_power(np.asarray(test), resonance, r)
    return 10 * np.log10(inverse_power(low, resonance, r) / power)


def constrain(k, f, db):
    f = np.asarray(f, dtype=float)
    k = np.asarray(k, dtype=float)
    db = np.asarray(db, dtype=float)
    n = len(k)
    if not n or k.shape != (n,) or f.shape != (n, 3) or db.shape != (n, 3, 4):
        raise ValueError("Expected a masked harmonic triplet")
    if not np.isfinite(db).all() or not np.isfinite(f).all() or np.any(f <= 0.0):
        raise ValueError("Invalid observation")
    if np.any(k % 2 != 1) or np.any(k < 5):
        raise ValueError("Only odd missing partials above the third are supported")
    return k, f, db


def geometry(k, f, db):
    """Difference of secants removes arbitrary common gain in every window."""
    k, f, db = constrain(k, f, db)
    ratio = f / f[:, [1]]
    movement = k[:, None] * (ratio[:, FLANKS] - 1.0)
    slope = (db[..., 2] - db[..., 1]) / (2.0 * ratio)
    diff = slope[:, FLANKS] - slope[:, [1]]
    chord = db[:, 1, 1:3].mean(axis=1)
    return chord, movement, diff


def bending(shift, slope, ridge=0.0):
    """Offset of the hidden sample from the chord, exact on a fixed log parabola."""
    if ridge < 0:
        raise ValueError("Ridge must be nonnegative")
    denom = (shift * shift).sum(1) + ridge
    numer = -0.5 * (shift * slope).sum(1)
    return np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 1.0e-12)


def outside(y):
    """The correction is exact for a cubic function on the equally spaced grid."""
    return ((y[..., 1] + y[..., 2]) - (y[..., 0] + y[..., 3])) / 16.0


@dataclass(frozen=True)
class Evidence:
    midpoint: np.ndarray
    cubic: np.ndarray
    drift: np.ndarray
    static: np.ndarray
    neighborhood: np.ndarray
    directed: np.ndarray


def evidence(k, f, db):
    """Nested features separate nearby spectra from pitch-dependent direction."""
    midpoint, movement, diff = geometry(k, f, db)
    right = db[:, :, 2] - db[:, :, 1]
    left = db[:, :, 1] - db[:, :, 0]
    end = db[:, :, 3] - db[:, :, 2]
    bend = outside(db)
    at = f[:, 1]
    position = np.log2(k * at / 1500.0)
    scale = np.log2(at / 160.0)
    wide = np.ptp(db, axis=-1)
    u = right[:, 1]
    s, t = left[:, 1], end[:, 1]
    b = bend[:, 1]
    p = np.column_stack(
        [
            np.ones(len(k)),
            position,
            position**2,
            scale,
            scale**2,
            position * scale,
            u,
            s,
            t,
            abs(u),
            abs(s),
            abs(t),
            b,
            abs(b),
            abs(s - u),
            abs(u - t),
            wide[:, 1],
            np.maximum(0.0, s - t),
            np.tanh(b),
            b * scale,
            b * position,
            b * abs(u),
            u * (s + t),
            u * abs(u),
            b * abs(b),
        ]
    )
    change = db[:, FLANKS] - db[:, [1]]
    gain = change.mean(axis=2)
    shape = np.sqrt(np.mean((change - gain[:, :, None]) ** 2, axis=2))
    shift = abs(movement)
    drift = bending(movement, diff, ridge=0.16)
    v = [
        shift.mean(1),
        shift.max(1),
        shape.mean(1),
        shape.max(1),
        abs(gain).mean(1),
        gain.mean(1),
        abs(diff).mean(1),
        (bend[:, FLANKS].mean(1) - b),
        np.std(bend, axis=1),
        right.mean(1) - u,
        wide.mean(1) - wide[:, 1],
        b * shape.mean(1),
        b * shift.mean(1),
    ]
    d1 = movement * diff
    local = -0.5 * d1 / (movement**2 + 0.16)
    stable = 1.0 / (1.0 + (shape / 4.0) ** 2)
    mid_shift = shift / (1.0 + shift**2)
    # The unsigned predictor knows both neighboring amplitudes and the
    # magnitudes of pitch shifts. Only w contains the signed co-movement.
    w = [
        drift,
        drift * position,
        drift * scale,
        drift * np.tanh(b),
        drift * abs(u),
        drift * abs(b),
        local.mean(1),
        (local * stable).mean(1),
        (local * mid_shift).mean(1),
        (local * stable * mid_shift).mean(1),
        (local * np.exp(-shift)).mean(1),
        (local * stable**2).mean(1),
        (local * np.exp(-abs(gain) / 4.0)).mean(1),
        (np.tanh(local / 4.0) * stable).mean(1),
        (np.tanh(local) * stable).mean(1),
    ]
    neighbors = np.column_stack([p, *v])
    all_features = np.column_stack([neighbors, *w])
    return Evidence(midpoint, b, drift, p, neighbors, all_features)


def masks(z):
    return [z.static, z.neighborhood, z.directed]


def apply(z, models):
    out = {
        "linear": z.midpoint,
        "cubic": z.midpoint + z.cubic,
        "sweep": z.midpoint + z.drift.clip(-8, 8),
        "inverted": z.midpoint - z.drift.clip(-8, 8),
    }
    for method, x, beta in zip(("static", "near", "signed"), masks(z), models, strict=True):
        out[method] = z.midpoint + (x @ beta).clip(-12, 12)
    model_direction = (
        z.directed[:, z.neighborhood.shape[1] :] @ models[-1][z.neighborhood.shape[1] :]
    )
    out["anti"] = z.midpoint + (z.directed @ models[-1] - 2.0 * model_direction).clip(-12, 12)
    return out
