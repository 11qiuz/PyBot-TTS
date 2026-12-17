"""W26a. Factorial deletion of pitch, Rd and amplitude-shape motion in voiced runs."""

from __future__ import annotations
from dataclasses import replace
from itertools import product
import numpy as np
from ..c0_dynamics.control import HOP, validate
from . import (
    source,
    register,
    calibrate,
    delivery,
    lingual,
    performance,
    pressure,
    readout,
    budget_test,
)

KEYS = ("clock", "rd", "filter")
FLAGS = tuple("".join(v) for v in product("01", repeat=len(KEYS)))
ALL = "111"


def base(c, s, w, b):
    a = source.prepare(c, s)
    yield "r52", a, b
    yield "w1", register.apply(a, calibrate.load("welt")), b
    u, q = delivery.spoken.prepare(c, w, b)
    m = lingual.project(b, c)
    yield "linked", delivery.signals(u, q, w, m, s, delivery.TRIALS["linked"]), m
    _, m, d, _ = performance.prepare(c, s, w, b, performance.STAGE)
    yield "stage", d, m


def intervene(a, flags):
    """Change only the final emission. Hold quasi-static power and unvoiced magnitudes fixed."""
    if flags not in FLAGS:
        raise ValueError(flags)
    if flags == ALL:
        return a
    clock, rd, shape = (x == "1" for x in flags)
    c = a.control.copy()
    v = c.voiced
    want = pressure.predict(a)["comb"]
    if not clock:
        c.f0_hz[v] = 103.0
    if not rd:
        c.rd[v] = np.median(c.rd[v])
    h, n = a.magnitude_h.copy(), a.magnitude_n.copy()
    if not shape:
        use = v & (want >= 0.01 * np.percentile(want[v], 90))
        denom = np.sqrt(want[use, None]).clip(1.0e-15)
        for mag in (h, n):
            q = np.sqrt(np.mean((mag[use] / denom) ** 2, axis=0))
            mag[v] = np.sqrt(want[v, None]) * q[None, :]
    out = replace(a, control=validate(c), magnitude_h=h, magnitude_n=n)
    prior = pressure.predict(out)["comb"]
    g = np.sqrt(np.divide(want, prior, out=np.ones_like(want), where=prior > 0))
    if max(g) > 20 or not np.isfinite(g).all() or not np.all(g[~v] == 1.0):
        raise ValueError("Unstable power compensation")
    x = replace(out, magnitude_h=h * g[:, None], magnitude_n=n * g[:, None])
    if not np.allclose(pressure.predict(x)["comb"], want, rtol=1.0e-7, atol=1.0e-14):
        raise ValueError("Power mismatch")
    return x


def render(k, src):
    if k in ("r52", "w1"):
        return source.render(src).normalized
    return budget_test.render(src, "bands")


def strength(y, c, t):
    """50 ms Hann. Absolute frequency bands and apertures tracking command harmonics."""
    nt = len(c.voiced)
    centers = np.minimum(len(y) - 1, np.arange(nt) * HOP + HOP // 2)
    spec = readout.power(y, centers)

    def power(lo, hi):
        return readout.band(spec, lo, hi)

    hz = readout.F[: np.searchsorted(readout.F, 1250.0)]
    partial = hz[None, :] / c.f0_hz[:, None].clip(50.0)
    spec_low = spec[:, : len(hz)]

    def harmonic(j):
        return (spec_low * (abs(partial - j) < 0.44)).sum(1)

    bands = dict(
        body=power(55, 400),
        top=power(1200, 3800),
        low=power(55, 190),
        mid=power(350, 2700),
        air=power(3000, 7300),
        first=harmonic(1),
        second=harmonic(2),
        third=harmonic(3),
        energy=power(55, 8000),
    )
    syllable = np.full(nt, -1, int)
    rime = np.zeros(nt, bool)
    for i, (a, m, b) in enumerate(t):
        syllable[a:b] = i
        rime[m:b] = True
    return bands, syllable, rime, c


def ratio(bands, mask):
    def power(k):
        return float(bands[k][mask].sum())

    def compare(a, b):
        return float(10 * np.log10(max(a, 1.0e-20) / max(b, 1.0e-20)))

    m = power("mid")
    p = power("first") + power("second")
    return dict(
        dark=compare(power("body"), power("top")),
        low=compare(power("low"), m),
        air=compare(power("air"), m),
        h1=compare(power("first"), m),
        h2=compare(power("second"), m),
        h12=compare(p, m),
        cut=compare(power("low"), p),
        h123=compare(p + power("third"), m),
        balance=compare(power("first"), power("second")),
    )


def segment(info, lo, hi):
    bands, sy, rime, c = info
    a, b = np.flatnonzero((sy >= lo) & (sy < hi))[[0, -1]]
    region = np.arange(len(sy))
    mask = (region >= a) & (region <= b)
    r = mask & rime & c.voiced
    if not r.any():
        raise ValueError("No voiced rime")
    allbands = ratio(bands, mask)
    result = {k: allbands[k] for k in ("dark", "low", "air")}
    for k, v in ratio(bands, r).items():
        result["r_" + k] = v
    result["f0"] = float(np.median(c.f0_hz[r]))
    result["r_duration"] = float(5 * r.sum())
    result["length"] = float(5 * mask.sum())
    e = bands["energy"]
    result["nonrime"] = float(100 * e[mask & ~rime].sum() / e[mask].sum())
    if not np.isclose(result["r_low"], result["r_cut"] + result["r_h12"]):
        raise ValueError("Harmonic aperture does not close")
    return result


def gap(d, e):
    if d.keys() != e.keys():
        raise ValueError("Mismatched measurements")
    return {k: e[k] - v for k, v in d.items()}


def allocation(panel):
    """Shapley values for differences of log ratios. Keep the all-off remainder."""
    from itertools import permutations
    import math

    if set(panel) != set(FLAGS):
        raise ValueError("Incomplete factorial")
    columns = list(panel[ALL])
    v = {k: np.array([d[j] for j in columns]) for k, d in panel.items()}
    credits = np.zeros((3, len(columns)))
    for order in permutations(range(3)):
        a = "000"
        for i in order:
            b = a[:i] + "1" + a[i + 1 :]
            credits[i] += (v[b] - v[a]) / math.factorial(3)
            a = b
    if not np.allclose(credits.sum(0) + v["000"], v[ALL]):
        raise ValueError("Attribution did not sum")
    return {
        **{k: dict(zip(columns, row, strict=True)) for k, row in zip(KEYS, credits, strict=True)},
        "remainder": panel["000"],
        "observed": panel[ALL],
    }
