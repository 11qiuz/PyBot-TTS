"""One clock, multiple freshly generated airflow realizations. No measured audio."""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from ..c0_dynamics.control import HOP, SR
from ..c0_prediction.pitch_readout import alternate
from ..register_study import pulse_form as pf, pressure
from ..harmonic_study import mixture as m
from . import ear, wind

ARMS = ("moving", "raw", "right", "detune", "reverse", "lower")


def matched(x, changed, mask, distance=0.15):
    """Spherical projections. Equal total energy and dose over the same voiced support."""
    if not 0.0 < distance < 1.0 or not mask.any() or x.shape != mask.shape:
        raise ValueError("Invalid comparison support")
    v = x[mask]
    radius = np.linalg.norm(v)
    if radius <= 1.0e-15:
        raise ValueError("No emitted air")
    base = v / radius
    delta = changed[mask] - v
    ortho = delta - np.dot(delta, base) * base
    if np.linalg.norm(ortho) < 1.0e-10 * radius:
        raise ValueError("No usable direction")
    c = 1.0 - 0.5 * distance**2
    z = x.copy()
    z[mask] = radius * (base * c + np.sqrt(1.0 - c * c) * ortho / np.linalg.norm(ortho))
    if not np.isclose(
        np.linalg.norm(z[mask]) / radius, 1.0, atol=1.0e-10, rtol=0.0
    ) or not np.isclose(np.linalg.norm(v - z[mask]) / radius, distance, atol=1.0e-10, rtol=0.0):
        raise ValueError("Different air budget")
    return z


def versions(engine, layout):
    yield "moving", engine
    q = wind.adjust(engine, layout=layout)
    yield "raw", q
    support = layout.envelope > 0.999
    for name, z in (
        ("right", q),
        ("detune", wind.adjust(engine, layout=layout, ratio=1.28)),
        ("reverse", wind.adjust(engine, layout=layout, strength=-0.94)),
    ):
        yield name, replace(engine, air=matched(engine.air, z.air, support))
    yield "lower", replace(engine, air=engine.air * (1.0 - layout.envelope * 0.205672))


def correlation(y, t, f, lag, width=27):
    """Normalized correlation at a fractional lag, both windows equally far from t."""
    half = round(width * SR / 2000.0)
    window = np.hanning(2 * half)
    d = lag * SR / f
    a = np.pad(y.astype(float), half + SR // 34)
    center = half + SR // 34 + t[:, None] + np.arange(-half, half)

    def segment(shift):
        j = np.floor(shift).astype(int)[:, None]
        r = shift[:, None] - j
        return a[center + j] * (1.0 - r) + a[center + j + 1] * r

    x = segment(-d / 2.0) * window
    z = segment(d / 2.0) * window
    return (x * z).sum(1) / np.sqrt((x * x).sum(1) * (z * z).sum(1) + 1.0e-30)


def read(engine, support, hz):
    y = pf.render(engine)
    c = engine.src.control
    n = len(c.voiced)
    t = support * HOP + HOP // 2
    f = c.f0_hz[support]
    freq = ear.pitch(y, n, hz)[support]
    a = alternate(y, t)
    r1 = correlation(y, t, f, 1)
    r2 = correlation(y, t, f, 2)
    db, shape, bright = ear.spectrum(y, n)
    sem = ear.st(freq) - ear.st(f)
    ac = ear.st(a.pitch) - ear.st(f)
    result = dict(
        first=r1,
        second=r2,
        advantage=r2 - r1,
        excess=np.maximum(0.0, r2 - r1),
        rise=bright[support],
        level=db[support],
        shape=shape[support],
        strength=a.strength,
        missing=(freq == 0).astype(float),
        bad=(abs(sem) > 2).astype(float),
        extra=((freq > 0) & (abs(sem) > 2)).astype(float),
        half=(abs(sem + 12.0) < 1.5).astype(float),
        half_alt=(abs(ac + 12.0) < 1.5).astype(float),
        bad_alt=(abs(ac) > 2).astype(float),
        error=np.clip(abs(sem), 0.0, 2.0),
    )
    return result, y


def sites(src):
    c = src.control
    db = pressure.db(m.power(src))
    mask = c.voiced & (db > np.percentile(db, 90.0) - 27.0)
    index = np.flatnonzero(mask)
    if len(index) < 10:
        raise ValueError("Insufficient voiced regions")
    return index


def summarize(rows, reference):
    keys = rows[0]
    x = {k: np.stack([r[k] for r in rows]) for k in keys}

    def diff(k):
        return float(np.sqrt(np.mean((x[k] - np.stack([r[k] for r in reference])) ** 2)))

    def spread(k):
        return float(np.sqrt(np.mean(np.var(x[k], axis=0, ddof=1))))

    return dict(
        **{k: float(np.mean(q)) for k, q in x.items() if k != "shape"},
        cycle_spread=spread("advantage"),
        level_spread=spread("level"),
        strength_spread=spread("strength"),
        shape_spread=spread("shape"),
        color=diff("shape"),
        level_change=diff("level"),
        strength_change=diff("strength"),
        high_tail=float(np.percentile(x["advantage"], 98.0)),
        flip=float(np.mean(x["advantage"] > 0.06)),
        n=int(x["level"].size),
    )
