"""A low-rate, real-valued energy and periodic covariance representation.

For each of 12 frequency bands retain integrated power and a signed cosine
moment at one pitch period. Only magnitude squared is read from the reference,
so an entire window and its time reversal produce identical measurements.
No real or complex spectral bins are retained by the encoder.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time

from scipy.fft import rfft
import numpy as np

from .control import SR, HOP, load, pack, select, stream, ANALYSIS, clean
from .corpus import CACHE, digest, fingerprint, reference

NFFT = 1536
WIDTH = 768
CENTERS = np.asarray((165, 335, 560, 850, 1230, 1700, 2330, 3160, 4320, 5900, 8000, 10400))
UNITS = len(CENTERS)
WINDOW = np.hanning(WIDTH)
WINDOW /= np.sqrt((WINDOW**2).sum())
FREQ = np.fft.rfftfreq(NFFT, 1 / SR)
FLOOR = 1.0e-14
IDENT = digest(ANALYSIS + fingerprint(Path(__file__)))
ROOT = CACHE / ("moments-" + IDENT[:12])


def partition(hz):
    x = np.interp(hz, CENTERS, np.arange(UNITS))
    return np.maximum(0.0, 1.0 - abs(x[:, None] - np.arange(UNITS)))


WEIGHTS = partition(FREQ)
WEIGHTS[[0, -1], :] *= 0.5
WEIGHTS *= 2.0 / NFFT


@dataclass(frozen=True)
class Moments:
    db: np.ndarray
    rho: np.ndarray

    def __post_init__(self):
        if (
            self.db.ndim != 2
            or self.db.shape[1] != UNITS
            or self.rho.shape != self.db.shape
            or not np.isfinite(self.db).all()
            or not np.isfinite(self.rho).all()
            or (abs(self.rho) > 1.0 + 1.0e-8).any()
        ):
            raise ValueError("Expected finite band levels and correlations")


@dataclass(frozen=True)
class Pair:
    power: np.ndarray
    scalar: np.ndarray

    def normalized(self):
        return Moments(
            10.0 * np.log10(self.power.clip(FLOOR)),
            np.clip(self.scalar / self.power.clip(FLOOR), -1.0, 1.0),
        )


@dataclass(frozen=True)
class Forms:
    hh: Pair
    hn: Pair
    nn: Pair

    def mix(self, h=1.0, n=1.0):
        def compose(x, y, z):
            return h * h * x + 2.0 * h * n * y + n * n * z

        return Pair(
            compose(self.hh.power, self.hn.power, self.nn.power),
            compose(self.hh.scalar, self.hn.scalar, self.nn.scalar),
        )


def _windows(wav, centers):
    y = np.asarray(wav, dtype=float)
    if y.ndim != 1 or centers.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("Mono audio and integer centres required")
    where = centers[:, None] + np.arange(WIDTH)
    if where.min() < 0 or where.max() >= len(y) + 2 * WIDTH:
        raise ValueError("Unknown frame origin")
    return np.pad(y, (WIDTH // 2, WIDTH + WIDTH // 2))[where] * WINDOW


def clock(f0):
    good = f0 > 55
    return np.where(
        good[:, None], np.cos((2.0 * np.pi / np.where(good, f0, 100.0))[:, None] * FREQ), 0.0
    )


def project(p, c):
    return Pair(p @ WEIGHTS, (p * c) @ WEIGHTS)


def describe(wav, f0, *, origin=0):
    """Reference-side encoder. Acoustic data may leave only as 24 real scalars/frame."""
    z = _windows(wav, origin + HOP * np.arange(len(f0)))
    power = abs(rfft(z, n=NFFT)) ** 2
    return project(power, clock(f0)).normalized()


def from_emission(y, f0, origin):
    """Two symmetric quadratic forms calculated entirely on generated channels."""
    centers = origin + HOP * np.arange(len(f0))
    h = rfft(_windows(y.periodic, centers), n=NFFT)
    n = rfft(_windows(y.air, centers), n=NFFT)
    c = clock(f0)
    return Forms(
        project(abs(h) ** 2, c), project((h * n.conjugate()).real, c), project(abs(n) ** 2, c)
    )


def read_controls(r):
    q = ROOT / (r["uid"] + ".npz")
    with np.load(q, allow_pickle=False) as z:
        if set(z.files) != {"db", "rho", "version", "source"} or (
            str(z["version"]),
            str(z["source"]),
        ) != (IDENT, r["source"]):
            raise ValueError(f"Stale band statistics {q}")
        stats = Moments(z["db"], z["rho"])
    if len(stats.db) != (r["n"] + HOP - 1) // HOP:
        raise ValueError("Control duration differs")
    return stats


def analyze(r):
    path = ROOT / (r["uid"] + ".npz")
    if not path.exists():
        c = load(r)
        raw = reference(r)
        encoded = describe(raw, c.f0_hz)
        pack(path, db=encoded.db, rho=encoded.rho, version=IDENT, source=r["source"])
    clean()
    return read_controls(r).db.shape


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fold", nargs="+", choices=("fit", "pilot", "test", "restore", "reserve"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    items = select(a.fold)
    print(IDENT, flush=True)
    start = time.monotonic()
    for i, shape in enumerate(stream(analyze, items, a.workers), 1):
        if i % 40 == 0 or i == len(items):
            print(i, shape, round(time.monotonic() - start, 1), flush=True)
