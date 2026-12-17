"""Syllable-scale measurements for checking local high-band and vowel contrasts."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.fft import rfft
from ..c0_dynamics.control import HOP, SR
from ..c0_prediction.pitch_readout import alternate
from . import accents, body, lingual, pronunciation, coherent, path_fit, extended, matching, corpus

EDGES = np.array(
    [
        55.0,
        187.0,
        320.0,
        475.0,
        660.0,
        965.0,
        1320.0,
        1850.0,
        2550.0,
        3300.0,
        4450.0,
        6100.0,
        8200.0,
    ]
)
FREQUENCIES = np.sqrt(EDGES[1:] * EDGES[:-1])
SIZE = len(FREQUENCIES)
# Repeat the analysis using different window lengths and different band edges.
CHECK = EDGES * np.array(
    [1.05, 1.08, 0.94, 1.05, 0.94, 1.05, 0.95, 1.04, 0.95, 1.04, 0.95, 1.04, 1.04]
)
SIBILANTS = frozenset("zh ch sh j q x z c s".split())


def db(p):
    return 10.0 * np.log10(np.maximum(1.0e-22, p))


def make_cells(w, t):
    if not w or t.shape != (len(w), 3) or np.min(np.diff(t.ravel())) < 0:
        raise ValueError("Invalid spans")
    return np.stack([t[:, [0, 1]], t[:, [1, 2]]], axis=1).reshape(-1, 2)


@dataclass(frozen=True)
class Chart:
    bands: np.ndarray
    valid: np.ndarray
    note: np.ndarray
    trusted: np.ndarray
    curve: np.ndarray
    widths: np.ndarray

    def voice(self):
        return self.bands[1::2]

    def consonant(self):
        return self.bands[::2]


def timeline(y, n, real, check):
    centers = np.minimum(np.arange(n) * HOP + (0 if real else HOP // 2), len(y) - 1)
    edges = CHECK if check else EDGES
    window = np.blackman(1080) if check else np.hanning(792)
    k = len(window)
    z = np.pad(y, k // 2)[centers[:, None] + np.arange(k)]
    freq = np.fft.rfftfreq(2048, 1 / SR)
    p = abs(rfft(z * window, n=2048)) ** 2
    intervals = np.searchsorted(freq, edges)
    levels = np.add.reduceat(p, intervals, axis=1)[:, :-1]
    prior = np.percentile(levels.sum(1), 90.0)
    if prior <= 0:
        raise ValueError("Silent line")
    profile = levels / prior
    a = alternate(y, centers)
    valid = (a.pitch >= 62.0) & (a.pitch <= 178.0) & (db(profile.sum(1)) > -23.0)
    return profile, 12.0 * np.log2(a.pitch.clip(55.0) / 102.0), valid


def chart(y, n, w, t, real=False, check=False):
    if min(t.ravel()) < 0 or max(t.ravel()) > n:
        raise ValueError("Clock mismatch")
    power, pitch, ok = timeline(y, n, real, check)
    cells = make_cells(w, t)
    values, notes, mask, tone, profiles = [], [], [], [], []
    for i, (a, b) in enumerate(cells):
        ids = np.arange(a, b)
        if len(ids):
            # Mean acoustic power, not the level of a geometric-mean spectral envelope.
            bands = power[ids].mean(0)
        else:
            bands = np.zeros(SIZE)
        levels = db(bands.sum())
        values.append(np.r_[levels, db(bands) - levels].clip(-55.0, 15.0))
        mask.append(len(ids) >= 3 and levels > -31.0)
        if i % 2:
            good = ids[ok[ids]]
            center = float(np.median(pitch[good])) if len(good) else 0.0
            notes.append(center)
            accept = len(good) >= 4 and len(good) >= 0.25 * len(ids)
            tone.append(accept)
            parts = np.array_split(good, 3)
            profiles.append([np.median(pitch[p]) if len(p) else center for p in parts])
    return Chart(
        np.array(values),
        np.array(mask),
        np.array(notes),
        np.array(tone),
        np.array(profiles),
        5.0 * np.diff(cells, axis=1)[:, 0],
    )


def aligned(r, c, w, b, method):
    if r["part"] in ("enroll", "more"):
        ref = extended.labels(r)
    else:
        from .line_meter import observation

        ref = observation(r)[0]
    u = body.control(c, "welt")
    t = lingual.project(b, c)
    if method == "soft":
        if r not in matching.train_rows():
            raise ValueError("No training correspondence")
        at = path_fit.load(r).ref_at
        q = np.rint(np.interp(t - 0.5, np.arange(len(at)), at) + 0.5).astype(int)
    else:
        q, _ = accents.align(ref, u, t, method)
    q = q.clip(0, len(ref.voiced))
    return len(ref.voiced), q


def reference(r, c, w, b, method="soft", check=False):
    n, t = aligned(r, c, w, b, method)
    return chart(corpus.reference(r), n, w, t, True, check)


def contrasts(v):
    """Rows [level, relative dBs in 12 bands]."""
    a = 10.0 ** (0.1 * v[:, 1:])

    def between(i, j):
        return db(np.sum(a[:, i:j], axis=1))

    return dict(
        pressure=v[:, 0],
        body=between(0, 3) - between(6, 10),
        bass=between(0, 1) - between(2, 8),
        edge=between(8, SIZE) - between(2, 8),
        top=v[:, 0] + between(8, SIZE),
        core=v[:, 0] + between(2, 8),
        upper=between(7, 10) - between(2, 6),
    )


def group(w):
    on = np.array([q["onset"] for q in w])
    retro = np.isin(on, ["sh", "zh", "ch"])
    sib = np.isin(on, list(SIBILANTS))
    return dict(retro=retro, front=sib & ~retro, sib=sib, other=(on != "") & ~sib)


def categorical(pool, items):
    return pronunciation.onehot(len(pool), [pronunciation.index(pool, k) for k in items])


def design(w):
    """All features are formed from the text plan and position, before rendering."""
    pre, post = coherent.numbering(w)
    on = categorical(pronunciation.INITIALS, [q["onset"] or "_" for q in w])
    rime = categorical(pronunciation.FINALS, [q["rime"] for q in w])
    tone = categorical(pronunciation.TONE, [q["tone"] for q in w])
    context = np.array(
        [
            [
                q["light"],
                q["word_end"],
                q["strength"],
                q["boundary"] >= 2,
                q["pause"] >= 35.0,
                bool(q["punctuation"]),
            ]
            for q in w
        ],
        float,
    )

    def shift(x, m):
        k = np.roll(x, m, axis=0)
        k[pre == 0 if m > 0 else post == 0] = 0.0
        return k

    pos = np.column_stack(
        (
            np.exp(-pre / 1.6),
            np.exp(-post / 1.6),
            pre == 0,
            post == 0,
            (pre + 1.0) / (pre + post + 1.0),
            context,
        )
    )
    return dict(
        intercept=np.ones((len(w), 1)),
        position=pos,
        phone=np.column_stack((on, rime)),
        tone=tone,
        adjacent=np.column_stack((shift(on, -1), shift(rime, 1), shift(tone, -1), shift(tone, 1))),
    )
