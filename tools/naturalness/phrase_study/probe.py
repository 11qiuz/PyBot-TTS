"""Probe how well a generated voice conveys a small prescribed pitch interval.

The renderer generates both sides of the interval. The analysis never feeds
a measured waveform, residual or phase back into synthesis.
"""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from ..c0_dynamics.control import HOP, SR, DB
from ..c0_dynamics.public import pcm_hash
from ..register_study import channels, pressure, legato, coherent
from ..harmonic_study import mixture, flow
from ..source_study import acting, ear, room, articulation as ar, local_engine as le

BEND = 1.35


def shares(src):
    """Expected post-filter periodic, air and total power."""
    g = np.exp(-DB * channels.loss(src, np.clip(pressure.HZ, 1.0, SR / 2 - 0.1)))
    g[0] = 0.0
    noise = pressure.integral((src.magnitude_n * g) ** 2)
    power = mixture.power(src)
    voice = np.maximum(0.0, power - noise)
    return voice, noise, power


def hnr(src):
    h, n, _ = shares(src)
    return pressure.db(h) - pressure.db(n)


def intervene(a, base, mode):
    if mode == "off":
        return base
    if mode in ("hp", "jitter", "level"):
        c = base.control.copy()
        if mode == "jitter":
            c.jitter_frac[:] = 0.0
            c.shimmer_frac[:] = 0.0
        if mode == "level":
            # All rimes receive the same lift. A loudness control is
            # explicitly separate from all the equal-energy comparisons.
            from scipy.ndimage import gaussian_filter1d

            boost = np.zeros_like(c.f0_hz)
            for _, b, e in a.stage.t:
                boost[b:e] = 6.0
            g = np.exp(DB * gaussian_filter1d(boost, 1.9))[:, None]
            return replace(
                base, magnitude_h=base.magnitude_h * g, magnitude_n=base.magnitude_n * g
            )
        src = replace(base, control=c, highpass=45.0 if mode == "hp" else base.highpass)
        return legato.power(src, mixture.power(base))
    src = mixture.select(a, mode)
    return flow.voice(a, "moving", source=src)


def support(a, src):
    c = src.control
    level = pressure.db(mixture.power(src))
    valid = c.voiced & (level > np.percentile(level, 90) - 24.0)
    _, post = coherent.numbering(a.words)
    rime = np.full(len(valid), -1)
    for (_, b, e), k in zip(a.stage.t, post, strict=True):
        rime[b:e] = k
    return dict(
        tail=valid & (rime == 0),
        penult=valid & (rime == 1),
        earlier=valid & (rime > 1),
    )


def contrast(y, f, g):
    """Correlations at the intended vs competing periods without F0 tracking."""
    y = np.asarray(y, float)
    points = HOP * np.arange(len(f)) + HOP // 2
    pad = np.pad(y, (1800, 1800))
    t = points[:, None] + 1800 + np.arange(-420, 420)

    def at(freq):
        lag = SR / np.maximum(freq, 55.0)
        step = lag[:, None] * 0.5

        def samples(x):
            i = np.floor(x).astype(int)
            return pad[i] + (pad[i + 1] - pad[i]) * (x - i)

        left, right = samples(t - step), samples(t + step)
        w = np.hanning(t.shape[1])[None, :]
        d = np.sqrt(np.sum(w * left * left, axis=1) * np.sum(w * right * right, axis=1))
        return np.sum(w * left * right, axis=1) / np.maximum(d, 1e-16)

    return at(f) - at(g)


def response(orig, src, words, hz, *, change=None):
    grid = ar.plan(orig, ())
    vectors = []
    hashes = []
    sounds = []
    pitches = []
    for bend in (-BEND, 0.0, BEND):
        if change is None:
            shift = np.full(len(orig.pos), bend)
        else:
            shift = change * bend
        q = acting.retune(src, shift)
        item = replace(orig, src=q)
        z = le.build(orig, item, "both")
        y = room.render(orig, item, z, grid)
        hashes.append(pcm_hash(y))
        sounds.append(y)
        pitches.append(q.control.f0_hz)
        vectors.append(ear.detect(y, item, words, hz))
    low, mid, high = vectors
    f, _, g = pitches
    interval = ear.st(g) - ear.st(f)

    def pair(attr):
        a = getattr(low, attr)
        b = getattr(high, attr)
        ok = (a > 0) & (b > 0)
        delta = ear.st(b) - ear.st(a)
        valid = (
            ok
            & (abs(delta - interval) <= 1.0)
            & (abs(ear.st(a) - ear.st(f)) <= 1.5)
            & (abs(ear.st(b) - ear.st(g)) <= 1.5)
        )
        return ok, valid

    both, hit = pair("pitch")
    alt_both, alt_hit = pair("alt")
    margin = 0.5 * (contrast(sounds[0], f, g) + contrast(sounds[2], g, f))
    return (
        hashes,
        mid,
        dict(
            both=both,
            hit=hit,
            alt_both=alt_both,
            alt_hit=alt_hit,
            margin=margin,
            hnr=hnr(src),
            track=(mid.pitch > 0.0),
            strength=mid.strength,
            level=mid.level,
        ),
    )


def summarize(values, groups):
    out = {}
    for k, v in groups.items():
        slot = {j: float(np.mean(x[v])) for j, x in values.items()} if v.any() else {}
        out[k] = dict(frames=int(v.sum()), **slot)
    return out


def means(rows, modes, groups):
    result = {}
    for m in modes:
        result[m] = {}
        for g in groups:
            q = [r["scores"][m][g] for r in rows if r["scores"][m][g]["frames"] > 0]
            if not q:
                raise ValueError("Empty support")
            z = {k: float(np.mean([v[k] for v in q])) for k in q[0] if k != "frames"}
            result[m][g] = dict(lines=len(q), frames=sum(v["frames"] for v in q), **z)
    return result
