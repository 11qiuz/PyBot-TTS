"""W25. Text-only phrasing and a preference control for darker readings.
No tokens specific to the feedback sentences except the generic isolated 唔 rule.
"""

from __future__ import annotations
from dataclasses import dataclass, replace
import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..c0_dynamics.control import DB, level, validate
from ..c0_dynamics.excitation import HZ
from . import (
    rhythm,
    lingual,
    retime,
    body,
    channels,
    coherent,
    hum,
    expression,
    spoken,
    acoustic_path,
    budget_test,
    legato,
    partials,
    cadence,
    kinetics,
)


@dataclass(frozen=True)
class Style:
    pace: float = 1.0
    planning: float = 0.62
    drag: float = 0.068
    finish: float = 0.115
    finish_units: float = 3.5
    bridge: float = 0.87
    release: float = 0.85
    pitch: float = 0.68
    exhale: float = 0.75
    move: str = "flex"
    tone: float = 0.62
    settle: float = 0.84
    drop: float = 0.72
    focus: float = 0.80
    reset: float = 0.98
    load: float = 0.88
    support: float = 0.75
    air: float = 0.62
    breath: float = 0.0
    nasal: str = "combined"
    timing: bool = True
    emission: str = "bands"
    motion: str = "unchanged"
    intonation: bool = True

    def __post_init__(self):
        if (
            not 0.80 <= self.pace <= 1.28
            or self.nasal not in hum.MODES
            or not 0.0 <= self.breath <= 1.0
        ):
            raise ValueError("Unknown reading option")


EVEN = Style(
    drag=0.036,
    drop=0.20,
    settle=0.35,
    air=0.92,
    focus=0.80,
    release=0.83,
    exhale=0.79,
    breath=0.0,
    nasal="single",
    finish=0.17,
    bridge=1.0,
    pitch=0.63,
    load=0.24,
    tone=0.7,
    reset=0.7,
)
STAGE = Style(
    drag=0.083,
    drop=0.50,
    tone=1.6,
    settle=0.68,
    load=0.54,
    air=1.0,
    focus=1.22,
    breath=0.0,
    release=0.94,
    finish=0.275,
    nasal="single",
    exhale=0.9,
    bridge=1.0,
    pitch=0.59,
    reset=1.1,
)
DUSK = Style(
    drag=0.075,
    drop=1.0,
    load=0.97,
    focus=1.0,
    settle=0.82,
    finish=0.21,
    air=0.95,
    move="balanced",
    breath=0.16,
    nasal="single",
    exhale=0.87,
    emission="twin",
    tone=0.72,
    bridge=1.0,
    pitch=0.81,
)
READINGS = {"even": EVEN, "stage": STAGE, "dusk": DUSK}


def phase(w, b, n):
    t = np.arange(n) + 0.5
    i = np.searchsorted((b[:-1, 2] + b[1:, 0]) * 0.5, t)
    pre, post = coherent.numbering(w)
    left = b[np.arange(len(w)) - pre, 0]
    right = b[np.arange(len(w)) + post, 2]
    x = (t - left[i]) / np.maximum(1.0, right[i] - left[i])
    return t, i, x.clip(0.0, 1.0), pre[i], post[i]


def tempo(c, w, b, p):
    z = rhythm.design(c, w, b)
    if not p.timing:
        return z.prior.copy()
    target = rhythm.slope(z, "direct")
    mix = z.prior + p.planning * (target - z.prior)
    t, ix, _, _, after = phase(w, b, len(mix))
    vocal = (t >= b[ix, 0]) & (t < b[ix, 2])
    late = channels.fade((p.finish_units - after) / max(1.0, p.finish_units - 0.8))
    main = np.array([q["strength"] for q in w])[ix]
    m = np.where(t >= b[ix, 1], 1.0, 0.51)
    active = gaussian_filter1d(vocal * (1.0 - z.pause), 1.0)
    base = p.pace * (1.0 + p.drag + p.finish * late * m + 0.088 * p.focus * main * m)
    v = mix * (1.0 + active * (base - 1.0))
    db = coherent.pressure_at(c)
    for i, (lo, h, end) in enumerate(b[:-1]):
        a, b2 = end, b[i + 1, 0]
        if b2 - a < 3:
            continue
        left = max(h, a - 6)
        right = min(b[i + 1, 1], b2 + 15)
        ids = np.arange(left, right)
        quiet = channels.fade((-25.0 - db[ids]) / 27.0) * (~c.voiced[ids])
        if not w[i]["punctuation"] and w[i]["pause"] >= 35:
            # No extra breath inside a weak syntactic break. Retain the fricative.
            v[ids] += p.bridge * quiet * (np.minimum(0.435, v[ids]) - v[ids])
        if w[i]["punctuation"]:
            q = v[ids] @ quiet
            if q > 170.0:
                v[ids] *= 1.0 - quiet * (1.0 - 170.0 / q)
    for i in hum.targets(w):
        if p.nasal != "old":
            lo, _, e = b[i]
            v[lo:e] *= 0.74
    return gaussian_filter1d(v, 0.72, mode="nearest").clip(0.31, 2.98)


def mask_hum(w, t, n):
    m = np.zeros(n)
    for i in hum.targets(w):
        a, _, b = t[i]
        m[a:b] = 1.0
    return m


def phonation(w, t, x, d, p):
    c = x.copy()
    n = len(c.voiced)
    hm = mask_hum(w, t, n) if p.nasal != "old" else np.zeros(n)
    out = expression.Command(d.db * (1.0 - hm), d.pitch * (1.0 - hm), d.absence * (1.0 - hm))
    if p.nasal != "old" and np.any(hm):
        c = hum.apply(c, w, t, p.nasal)
        for j in hum.targets(w):
            a, _, b = t[j]
            ix = np.arange(a, b)
            v = ix[c.voiced[ix]]
            if len(v) < 5:
                continue
            # Reduce the overshoot of the single-example pitch drop.
            c.f0_hz[v] = 95.0 * (c.f0_hz[v] / 104.0) ** 0.47
            pos = ((ix - v[0] + 0.5) / len(v)).clip(0.0, 1.0)
            out.db[ix] = -2.9 - 5.1 * channels.fade((pos - 0.56) / 0.51)
            out.absence[ix] = 0.10 + 0.78 * channels.fade((pos - 0.53) / 0.47)
    return validate(c), out


def inhalation(c, w, t, s, strength):
    if not strength:
        return c, []
    from pybot_cyber_larynx._breathing import _intake

    rng = np.random.default_rng(s + 82171)
    z = c.copy()
    db = coherent.pressure_at(c)
    reference = np.percentile(level(c.log_env) / DB, 90.0)
    last = -500
    at = []
    for j in range(len(w) - 1):
        if not w[j]["punctuation"]:
            continue
        begin, end = t[j, 2], t[j + 1, 0]
        if end - begin < 74 or begin - last < 450:
            continue
        window = (db[begin:end] < -53.0) & ~c.voiced[begin:end]
        regions = list(cadence.runs(window))
        if not regions:
            continue
        a, b = max(regions, key=lambda q: q[1] - q[0])
        count = min(64, b - a - 14)
        if count < 34:
            continue
        lo = int(begin + a + 0.36 * (b - a - count))
        hi = lo + int(count)
        _intake(z, lo, hi, reference - 36.8 + 20 * np.log10(max(0.03, strength)), 0.89, rng)
        at.append([lo, hi])
        last = hi
    return validate(z), at


def smooth(v, f, scale):
    return gaussian_filter1d(v * f, scale) / gaussian_filter1d(v.astype(float), scale).clip(1.0e-7)


def controls(x, w, t, p):
    n = len(x.voiced)
    frame, idx, part, pre, post = phase(w, t, n)
    v = x.voiced
    pitch = 12.0 * np.log2(x.f0_hz.clip(60.0) / 102.0)
    rise = channels.fade((smooth(v, pitch, 10.0) + 1.4) / 4.1)
    focus = np.array([q["strength"] for q in w])[idx]
    focus = gaussian_filter1d(focus, 4.0)
    # The last third of each phrase gradually settles. Protect questions marked in the text.
    statement = np.array([q["punctuation"] not in ("?", "？") for q in w])[idx + post]
    curve = 0.40 - 1.25 * part
    curve += 0.7 * (1.0 - statement) * channels.fade((part - 0.64) / 0.35)
    contour = p.tone * curve + p.focus * 1.55 * focus
    # A weak syntactic break should not be followed by a large register reset.
    turn = np.zeros(n)
    for j, u in enumerate(w[:-1]):
        if u["pause"] < 35.0 or u["punctuation"]:
            continue
        start = t[j + 1, 0]
        length = min(t[j + 1, 2] + 74, n)
        a = frame - start
        drift = channels.fade((a + 4.0) / 10.0) * channels.fade((length - frame) / 65.0)
        turn += 1.65 * drift
    delta = contour - p.drop - 1.70 * p.settle * rise - p.reset * turn
    # Make each acoustic syllable carry a single offset in semitones over its voiced rime.
    delta = gaussian_filter1d(delta, 3.0)
    isolated = set(hum.targets(w))
    anchors = []
    for j, (a, m, b) in enumerate(t):
        ids = np.arange(m, b)
        ids = ids[v[ids]]
        if not len(ids):
            continue
        if j in isolated and p.nasal != "old":
            d = 0.0
        else:
            d = float(np.mean(delta[ids]))
        anchors.append((ids[0], ids[-1], d))
    q = np.zeros_like(delta)
    if anchors:
        q = np.interp(
            frame - 0.5,
            np.array([[a, b] for a, b, d in anchors]).ravel(),
            np.repeat([d for a, b, d in anchors], 2),
        )
    keep = 1.0 - mask_hum(w, t, n) if p.nasal != "old" else np.ones(n)
    db = p.focus * 1.90 * focus - p.reset * 0.48 * turn
    return q * keep, db * keep, rise * keep, keep


def settle(src, w, t, p):
    c = src.control
    v = c.voiced
    if not v.any():
        return src
    st, db, rise, keep = controls(c, w, t, p)
    old = partials.partition(src)
    if p.intonation and np.any(st):
        d = c.copy()
        # Taper outside the usual low register, and respect one offset across the rime.
        st = st.copy()
        margin = 12.0 * np.log2(c.f0_hz.clip(60.0) / 60.0)
        for _, m, b in t:
            live = v[m:b]
            if live.any():
                st[m:b] = np.maximum(st[m:b], -np.min(margin[m:b][live]))
        d.f0_hz[v] = np.clip(c.f0_hz[v] * np.exp2(st[v] / 12.0), 60.0, 248.0)
        a = replace(src, control=validate(d))
    else:
        a = src
    if p.load:
        mask = gaussian_filter1d(v.astype(float), 1.25) * keep
        color = np.interp(
            HZ,
            [
                0.0,
                110.0,
                215.0,
                330.0,
                510.0,
                900.0,
                1500.0,
                2100.0,
                2800.0,
                3650.0,
                5000.0,
                7700.0,
                11000.0,
            ],
            [1.95, 1.86, 1.47, 0.68, 0.23, 0.0, -0.16, -0.9, -1.68, -1.48, -0.90, -0.1, 0.0],
        )
        gain = np.exp(DB * p.load * (mask * (0.72 + 0.67 * rise))[:, None] * color[None, :])
        a = replace(a, magnitude_h=a.magnitude_h * gain, magnitude_n=a.magnitude_n * gain)
    if p.support or p.load:
        now = partials.partition(replace(src, control=a.control))
        g = (old.odds - now.odds).clip(-6.0, 6.0) * np.array([1.0, 0.66, 0.22]) * p.support
        a = partials.move(a, g, old.total)
    else:
        a = legato.power(a, old.total)
    if p.air:
        band = np.interp(
            HZ,
            [0.0, 350.0, 570.0, 1120.0, 1550.0, 2100.0, 3400.0, 5000.0, 9900.0],
            [0.0, 0.25, 2.8, 3.6, 2.0, 0.5, 1.4, 0.0, 0.0],
        )
        a = channels.tilt(a, balance=p.air * (keep * (1.04 - 0.36 * rise))[:, None] * band)
        a = legato.power(a, old.total)
    return coherent.change(a, db)


def prepare(c, s, w, b, p=Style()):
    scale = tempo(c, w, b, p)
    u = retime.apply(c, scale)
    t = lingual.project(b, c, scale)
    q = acoustic_path.source(u, w, t)
    e = expression.predict(u, w, t)
    x = acoustic_path.realize(u, spoken.step(q, p.move), acoustic_path.Gains(1.0, 0.0, 0.0, 0.42))
    x = expression.pitch(x, e, p.pitch)
    x, e = phonation(w, t, x, e, p)
    x, intakes = inhalation(x, w, t, s, p.breath)
    a = settle(body.excitation(x, s, "welt"), w, t, p)
    src = expression.apply(a, e, p.release, p.exhale)
    if p.motion != "unchanged":
        src = kinetics.actuate(src, kinetics.command(src, p.motion))
    return u, t, src, intakes


def infer(c, s, w, b, p=Style()):
    _, _, src, _ = prepare(c, s, w, b, p)
    return budget_test.render(src, p.emission)
