"""W15. Pitch, partial balance, and high-frequency energy in one text-to-speech experiment.

The fit consumes only twelve enrollment summaries. At speaking time a
single text clock drives all quantities. No per-utterance target or
alignment is used. The heavier voice is an explicit preference control.
"""

from __future__ import annotations
from dataclasses import replace, dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import DB, level
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.excitation import HZ
from . import (
    corpus,
    body,
    breath_time,
    release,
    source,
    meter,
    channels,
    partials,
    continuity,
    states,
    calibrate,
    cadence,
)

PROFILE = corpus.DOCS / "posture-welt.json"
CENTERS = np.array([87.0, 103.0, 123.0])
LIMIT = np.array([3.4, 3.1, 2.6, 3.2])
ARMS = ("start", "bend", "hold", "fixed", "back", "tuned", "edge", "heavy")


@dataclass(frozen=True)
class Course:
    old: object
    pitch: object
    strong: object
    spans: np.ndarray
    high: np.ndarray
    gate: np.ndarray
    release: object
    pause: list


def weights(f):
    offset = 12.0 * np.log2(np.maximum(60.0, f[:, None]) / CENTERS[None, :])
    p = np.exp(-0.5 * (offset / 1.48) ** 2)
    return p / p.sum(1, keepdims=True).clip(min=1e-18)


def features(y):
    t = meter.observe(y)
    p = meter.spectrum(y, t.frames)
    hs = meter.harmonics(p, t.f)[:, :3]
    other = p.sum(1) - np.exp(2 * DB * hs).sum(1)
    odds = hs - meter.db(other.clip(min=1e-18))[:, None]
    dark = meter.db(meter.power(p, 55, 400)) - meter.db(meter.power(p, 1200, 3800))
    x = np.column_stack([odds, dark])
    x = np.clip(x, [-20, -20, -20, -5], [18, 18, 18, 37])
    gate = channels.fade((t.level - np.percentile(t.level, 90) + 13.0) / 6.0) * (
        (t.f >= 65) & (t.f < 170)
    )
    a = weights(t.f) * gate[:, None]
    h = states.summarize(y)
    return dict(
        num=a.sum(0).tolist(),
        total=(a.T @ x).tolist(),
        edge=float(meter.db(h["uv_hf"]) - meter.db(h["v_hf"])),
    )


def setup(c, s, w, b):
    u, t, info = breath_time.place(c, w, b)
    a = body.excitation(u, s, "welt")
    p = release.load()
    gate = release.envelope(w, t, len(u.voiced), p)
    profile = calibrate.load("welt")
    high = continuity.rise(a.control, profile.hz)
    q = continuity.contour(a, -1.82 * high - 0.20, t)
    stronger = continuity.contour(a, -2.7 * continuity.rise(a.control, 0.94 * profile.hz), t)
    end = replace(p, low=0.54 * p.low, upper=0.73 * p.upper, speed=0.65 * p.speed, air=0.80 * p.air)
    return Course(a, q, stronger, t, high, gate, end, info)


def close(x, src):
    return release.adjust(src, x.gate, x.release, "joint")


def anchored(x, heavy=False, bend=False):
    # Retain the first partial most strongly. Let the third vary with the vowel.
    q = x.strong if heavy else x.pitch
    before = partials.partition(x.old)
    if bend:
        return continuity.power(q, before.total)
    now = partials.partition(q)
    g = np.clip(before.odds - now.odds, -7.0, 7.0) * np.array([0.90, 0.72, 0.31])
    return partials.move(q, g, before.total)


def profile_features(r):
    from . import lingual

    if r not in corpus.rows("enroll", "welt"):
        raise ValueError("Non-enrollment case")
    w, b = lingual.load(r)
    x = setup(corpus.load(r, True), r["seed"], w, b)
    y = source.render(close(x, anchored(x))).normalized
    return dict(
        uid=r["uid"], sha256=r["source"], ref=features(corpus.reference(r)), start=features(y)
    )


def aggregate(items, k):
    n = np.asarray([z[k]["num"] for z in items])
    t = np.asarray([z[k]["total"] for z in items])
    # Limit one long utterance's influence, then softly pool sparse cells.
    gain = np.minimum(1.0, 40.0 / n.clip(0.01))
    mass = np.sum(n * gain, axis=0)
    if mass.min() < 10.0:
        raise ValueError("Too few voiced samples")
    m = np.sum(t * gain[:, :, None], axis=0) / mass[:, None]
    return m, mass


def fit(items):
    a, n = aggregate(items, "ref")
    b, m = aggregate(items, "start")
    count = np.minimum(n, m)
    raw = (a - b) * (count / (count + 52.0))[:, None]
    delta = np.clip(gaussian_filter1d(raw, 0.43, axis=0, mode="nearest"), -LIMIT, LIMIT)
    d = np.array([v["ref"]["edge"] - v["start"]["edge"] for v in items])
    strength = float(np.clip(np.median(d) * len(d) / (len(d) + 3.0), -3.0, 4.8))
    return dict(
        items=items,
        ref=a.tolist(),
        start=b.tolist(),
        support=count.tolist(),
        change=delta.tolist(),
        strength=strength,
    )


def load():
    d = read(PROFILE)
    if [v["sha256"] for v in d["items"]] != [r["source"] for r in corpus.rows("enroll", "welt")]:
        raise ValueError("Changed voice profile")
    q = np.asarray(d["change"])
    if (
        q.shape != (3, 4)
        or not np.isfinite(q).all()
        or np.any(abs(q) > LIMIT)
        or not -3.0 <= d["strength"] <= 4.8
    ):
        raise ValueError("Profile out of range")
    return q, d["strength"]


def instruction(src, mode, change):
    c = src.control
    v = c.voiced
    d = weights(c.f0_hz) @ change
    d = channels.within(d, v, 3.0)
    if mode == "fixed":
        d[v] = np.mean(d[v], 0)
    if mode == "back":
        for i, j in cadence.runs(v):
            d[i:j] = d[i:j][::-1]
    gate = gaussian_filter1d(v.astype(float), 1.2, mode="nearest")
    return gate[:, None] * d


def tint(a, x, k, change):
    if k == "heavy":
        weight = gaussian_filter1d(a.control.voiced.astype(float), 1.5)
        force = weight[:, None] * np.array([1.7, 2.1, 0.7])
        shade = weight * (0.5 + 0.5 * x.high) * 2.6
    else:
        d = instruction(a, k, change)
        force = d[:, :3]
        shade = d[:, 3]
    shape = np.interp(
        HZ,
        [0, 410, 950, 1530, 2580, 3240, 4400, 6400, 9300],
        [0, 0, 0.18, 0.81, 1, 0.9, 0.48, 0.09, 0],
    )
    u = np.exp(-DB * shade[:, None] * shape)
    x0 = partials.partition(a)
    b = replace(a, magnitude_h=u * a.magnitude_h, magnitude_n=u * a.magnitude_n)
    diff = x0.odds - partials.partition(b).odds
    return partials.move(b, np.clip(force + diff, -8.0, 8.0), x0.total)


def distribute(src, strength):
    # Share a fixed upper-band budget between steady vowels and turbulence.
    # Use the generated noise fraction, not phonetic labels or microphone analysis.
    h, n = src.magnitude_h, src.magnitude_n
    p = h * h + n * n
    zone = channels.fade((HZ - 2300.0) / 1350.0) * (1.0 - channels.fade((HZ - 7600.0) / 2400.0))
    mix = (n**2 @ zone) / (p @ zone).clip(1e-22)
    c = src.control
    e = level(c.log_env) / DB
    alive = channels.fade((e - np.percentile(e, 92) + 40.0) / 15.0)
    a = gaussian_filter1d(0.69 * (~c.voiced) + 0.31 * mix, 1.8, mode="nearest")
    desired = np.exp(DB * (strength * alive * (a - 0.5))[:, None] * zone)
    actual = np.sum(p * desired**2, axis=0)
    base = np.sum(p, axis=0)
    g = desired * np.sqrt(np.divide(base, actual, out=np.ones_like(base), where=actual > 0))
    if not np.allclose((p * g * g).sum(0), base, rtol=1.0e-9, atol=1.0e-16):
        raise ValueError("Frequency budget")
    return replace(src, magnitude_h=h * g, magnitude_n=n * g)


def branch(x, k, model=None):
    if k not in ARMS:
        raise ValueError("Unknown register experiment")
    if k == "start":
        return close(x, x.old)
    q = anchored(x, heavy=k == "heavy", bend=k == "bend")
    if k in ("hold", "bend"):
        return close(x, q)
    delta, strength = load() if model is None else model
    z = close(x, tint(q, x, k, delta))
    if k == "heavy":
        strength = max(2.8, strength)
    return distribute(z, strength) if k in ("edge", "heavy") else z


def infer(c, s, w, b, k="edge"):
    x = setup(c, s, w, b)
    return source.render(branch(x, k)).normalized


if __name__ == "__main__":
    from ..c0_dynamics.control import clean
    import argparse
    from ..c0_dynamics.control import stream

    par = argparse.ArgumentParser()
    par.add_argument("--workers", type=int, default=1)
    data = fit(
        list(stream(profile_features, corpus.rows("enroll", "welt"), par.parse_args().workers))
    )
    if not PROFILE.exists():
        save(PROFILE, data)
    if read(PROFILE) != data:
        raise ValueError("Changed posture")
    print(load())
    clean()
