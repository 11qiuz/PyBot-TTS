"""Estimate separate articulation and internal pause durations from aggregate enrollment.

Retime numerical control frames only. All streams share the same source positions.
No alignment, waveform or per-utterance duration target is needed at inference.
"""

from __future__ import annotations
from dataclasses import dataclass
import argparse
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.control import DB, HOP, SR, level, validate
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.public import FIELDS
from ..c0_dynamics.render import speech
from . import corpus

VOICES = corpus.VOICES[:3]
ARMS = ("original", "tempo", "pauses", "both", "uniform")
FILTER = butter(3, (60.0, 8200.0), btype="bandpass", output="sos", fs=SR)
STEP = HOP / SR


def runs(x):
    return np.flatnonzero(np.diff(np.r_[False, x, False])).reshape(-1, 2)


def level_curve(x):
    y = sosfiltfilt(FILTER, np.asarray(x, float))
    samples = len(y) // HOP
    if samples < 10 or not np.isfinite(y).all():
        raise ValueError("Short or corrupt clip")
    energy = np.mean(y[: samples * HOP].reshape(samples, HOP) ** 2, axis=1) + 1e-15
    v = 10 * np.log10(np.convolve(energy, np.ones(5) / 5, mode="same"))
    return v - np.percentile(v, 92)


def timing(v, threshold=25, minimum=21):
    live = v >= -threshold
    if not np.any(live):
        raise ValueError("No speech")
    a, b = np.flatnonzero(live)[[0, -1]]
    mid = v[a : b + 1]
    pauses = [int(end - start) for start, end in runs(mid < -threshold) if end - start >= minimum]
    p = sum(pauses)
    ratio = p / len(mid)
    active = v[live]
    return dict(
        open_time=float((len(mid) - p) * STEP),
        pause_time=float(p * STEP),
        pause_ratio=ratio,
        pause_count=len(pauses),
        inner=float(len(mid) * STEP),
        duration=float(len(v) * STEP),
        p10=float(np.percentile(active, 10)),
        p50=float(np.median(active)),
        muted=float(np.mean(mid < -60)),
        range40=float(np.ptp(np.percentile(np.maximum(mid, -40), [15, 85]))),
    )


def measures(x):
    v = level_curve(x)
    out = timing(v)
    for tag, db, steps in (("shallow", 20, 25), ("deep", 30, 25)):
        t = timing(v, db, steps)
        out.update({tag + "_" + k: t[k] for k in ("open_time", "pause_time", "pause_ratio")})
    return out


@dataclass(frozen=True)
class Pace:
    sound: float
    pause: float

    def __post_init__(self):
        if not 0.775 <= self.sound <= 1.25 or not 0.65 <= self.pause <= 2.5:
            raise ValueError("Unsupported rate changes")


def estimate(records):
    # Robust line-level ratios. A few extremely short lines cannot set an unlimited speed.
    pairs = [(r["ref"], r["base"]) for r in records]
    s = [np.log(a["open_time"] / b["open_time"]) for a, b in pairs]
    p = [
        np.log(a["pause_time"] / b["pause_time"])
        for a, b in pairs
        if min(a["pause_time"], b["pause_time"]) >= 0.105
    ]
    ratio = float(np.exp(np.median(s)))
    pause = float(np.exp(np.median(p))) if len(p) >= 3 else 1.0
    strength = len(s) / (len(s) + 2.0)
    trust = len(p) / (len(p) + 2.0)
    pace = Pace(
        float(np.clip(ratio**strength, 0.79, 1.19)), float(np.clip(pause**trust, 0.8, 2.15))
    )
    return dict(
        sound=pace.sound, pause=pace.pause, raw_sound=ratio, raw_pause=pause, paired_pauses=len(p)
    )


def path(sp):
    if sp not in VOICES:
        raise ValueError("No cadence information for this voice")
    return corpus.DOCS / ("pace-" + sp + ".json")


def load(sp):
    data = read(path(sp))
    if data["sp"] != sp or data["enroll"] != [r["source"] for r in corpus.rows("enroll", sp)]:
        raise ValueError("Enrollment mismatch")
    return Pace(data["estimate"]["sound"], data["estimate"]["pause"])


def train(sp):
    rows = corpus.rows("enroll", sp)
    records = []
    for r in rows:
        y = speech(corpus.load(r, True), r["seed"])
        records.append(dict(uid=r["uid"], ref=measures(corpus.reference(r)), base=measures(y)))
    out = dict(
        sp=sp, enroll=[r["source"] for r in rows], measurements=records, estimate=estimate(records)
    )
    if not path(sp).exists():
        save(path(sp), out)
    if read(path(sp)) != out:
        raise ValueError("Pace estimate changed")
    print(sp, out["estimate"], flush=True)


def scale(c, pace, mode):
    if mode not in ARMS:
        raise ValueError("Unknown cadence arm")
    v = c.voiced
    s = np.ones(len(v))
    if mode == "original":
        return s
    lev = level(c.log_env) / DB
    lev -= np.percentile(lev, 92)
    live = np.flatnonzero(lev >= -26.0)
    if len(live) < 2:
        return s
    x, y = live[0], live[-1] + 1
    if mode != "pauses":
        s[x:y] = pace.sound
    # Keep edges and abrupt consonant releases relatively intact.
    trans = np.r_[False, v[1:] != v[:-1]] | (np.abs(np.diff(lev, prepend=lev[0])) > 7.0)
    guard = gaussian_filter1d(trans.astype(float), 1.45, mode="nearest")
    s += (1.0 - s) * np.minimum(0.75, 1.4 * guard)
    for a, b in runs((lev < -30.0) & (~v)):
        if b - a >= 22 and a >= x and b <= y:
            s[a:b] = 1.0 if mode == "tempo" else min(pace.pause, max(1.0, 0.88 / ((b - a) * STEP)))
    s = gaussian_filter1d(s, 1.25, mode="nearest")
    if mode == "uniform":
        s[:] = s.mean()
    return s


def grid(s, v):
    # Allocate an integer number of frames to every voiced/unvoiced run.
    # Preserve all runs, including even a single isolated frame.
    edges = np.r_[0, 1 + np.flatnonzero(v[1:] != v[:-1]), len(v)]
    t = np.r_[0.0, np.cumsum(s)]
    target = max(int(round(t[-1])), len(edges) - 1)
    knots = [0]
    for j, u in enumerate(edges[1:-1], 1):
        knots.append(int(np.clip(round(t[u]), knots[-1] + 1, target - (len(edges) - 1 - j))))
    knots.append(target)
    pos = []
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        n = knots[i + 1] - knots[i]
        q = (np.arange(n) + 0.5) * (t[b] - t[a]) / n + t[a]
        u = np.interp(q, t[a : b + 1], np.arange(a, b + 1)) - 0.5
        pos.append(np.clip(u, a, b - 1))
    return np.concatenate(pos)


def transform(c, pace, mode="both"):
    s = scale(c, pace, mode)
    if np.all(s == 1):
        return c.copy()
    p = grid(s, c.voiced)
    a = p.astype(int)
    b = np.minimum(a + 1, len(s) - 1)
    m = p - a
    if np.any((m > 0) & (c.voiced[a] != c.voiced[b])):
        raise ValueError("Voicing crossed")
    z = c.copy()
    for k in FIELDS:
        x = getattr(c, k)
        w = m if x.ndim == 1 else m[:, None]
        value = x[a].copy() if k == "voiced" else x[a] + w * (x[b] - x[a])
        setattr(z, k, value)
    z.n_samples = c.n_samples + HOP * (len(p) - len(s))
    if not np.array_equal(
        z.voiced[np.r_[True, z.voiced[1:] != z.voiced[:-1]]],
        c.voiced[np.r_[True, c.voiced[1:] != c.voiced[:-1]]],
    ):
        raise ValueError("Voice boundaries lost")
    return validate(z)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sp", choices=VOICES)
    args = p.parse_args()
    corpus.verify()
    for sp in ([args.sp] if args.sp else VOICES):
        train(sp)
