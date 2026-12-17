"""Numerical diagnostics on emitted speech. Never imported by the renderer."""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from ..c0_dynamics.control import SR, HOP
from ..c0_dynamics.corpus import REPO, fingerprint
from ..c0_prediction.pitch_readout import alternate
from ..register_study import pressure
from ..harmonic_study import checks

SITE = REPO / "exp_20_pybot_larynx/samples/expressive_research/praat_eval/Lib/site-packages"
LIB = SITE / "parselmouth.cp313-win_amd64.pyd"
PIN = "4241eae45f10aae479f67b4a831123a394e9407be1337c3323285f8602e96ee4"


@lru_cache(maxsize=1)
def praat():
    if fingerprint(LIB) != PIN:
        raise ValueError("Changed E25 Praat evaluator")
    sys.path.append(str(SITE))
    try:
        import parselmouth as pm
    finally:
        sys.path.pop()
    if Path(pm.__file__).resolve() != LIB or pm.__version__ != "0.4.7":
        raise ValueError("Unexpected Praat module")
    return pm


def pitch(y, n, ref=102.0, sr=SR):
    # One instrument per pitch register, never a prior changing frame by frame.
    floor = float(np.clip(ref * 0.45, 58.0, 120.0))
    high = float(np.clip(ref * 2.40, 310.0, 625.0))
    sound = praat().Sound(np.asarray(y, float), sampling_frequency=sr)
    track = sound.to_pitch_ac(time_step=0.005, pitch_floor=floor, pitch_ceiling=high)
    h = track.selected_array["frequency"]
    index = np.rint(((np.arange(n) + 0.5) * 0.005 - track.x1) / track.dx).astype(int)
    return np.where((index >= 0) & (index < len(h)), h[index.clip(0, len(h) - 1)], 0.0)


def st(f):
    return 12.0 * np.log2(np.maximum(f, 1.0) / 102.0)


def median_pitch(q, ids):
    v = q[ids]
    good = v > 0
    if good.sum() * 2 < len(ids) or not good.any():
        return 0.0
    return float(np.median(v[good]))


def anchors(spans, w, v):
    points = []
    for (_, mid, end), word in zip(spans, w, strict=True):
        ids = np.flatnonzero(v[mid:end]) + mid
        if len(ids) < 7 or word["tone"] not in (1, 2, 3, 4):
            continue
        parts = np.array_split(ids, 3)
        points.append(parts)
    if not points:
        raise ValueError("No supported tones")
    return points


def sampled(pitch, points):
    return np.array([[median_pitch(pitch, ids) for ids in row] for row in points])


def movement(ref, test, threshold=1.0):
    left, right = np.triu_indices(3, k=1)
    fi = st(ref[:, right]) - st(ref[:, left])
    ti = st(test[:, right]) - st(test[:, left])
    use = (ref[:, right] > 0) & (ref[:, left] > 0) & (abs(fi) >= threshold)
    match = use & (test[:, right] > 0) & (test[:, left] > 0)
    d = ti * np.sign(fi)
    missing = int(np.sum(use & ~match))
    reverse = int(np.sum(match & (d < 0)))
    flat = int(np.sum(match & (d >= 0) & (d < 0.4 * abs(fi))))
    return dict(
        pairs=int(use.sum()),
        missing=missing,
        reverse=reverse,
        flat=flat,
        risk=(reverse + flat + missing) / max(1, int(use.sum())),
    )


def spectrum(y, n):
    t = np.arange(n) * HOP + HOP // 2
    w = np.hanning(960)
    a = np.pad(y.astype(float), len(w) // 2 + HOP)
    bins = np.array([55, 125, 210, 320, 470, 680, 980, 1360, 1900, 2700, 3800, 5300, 7500, 9700])
    edges = np.searchsorted(np.fft.rfftfreq(2048, 1.0 / SR), bins)
    p = []
    for j in range(0, n, 200):
        frame = a[t[j : j + 200, None] + np.arange(len(w))] * w
        pow = np.abs(np.fft.rfft(frame, 2048, axis=1)) ** 2
        p.append(np.add.reduceat(pow, edges, axis=1)[:, :-1])
    x = np.vstack(p)
    db = pressure.db(x.sum(1))
    level = db - np.percentile(db, 90.0)
    shape = np.maximum(pressure.db(x) - db[:, None], -50.0)
    brightness = pressure.db(x[:, 8:12].sum(1)) - pressure.db(x[:, 1:8].sum(1))
    return level, shape, brightness


@dataclass(frozen=True)
class Speech:
    pitch: np.ndarray
    alt: np.ndarray
    strength: np.ndarray
    level: np.ndarray
    shape: np.ndarray
    brightness: np.ndarray
    words: np.ndarray
    tones: np.ndarray
    command: np.ndarray
    voice: np.ndarray
    pos: np.ndarray


def detect(y, item, w, hz):
    c = item.src.control
    n = len(c.voiced)
    level, shape, bright = spectrum(y, n)
    f = pitch(y, n, hz)
    points = np.arange(n) * HOP + HOP // 2
    alt = alternate(y, points.clip(0, len(y) - 1))
    weights = 10.0 ** (0.034 * level.clip(-55.0, 10.0))
    rows = []
    for (_, i, j), word in zip(item.spans, w, strict=True):
        ix = np.arange(min(i, n - 1), max(min(i, n - 1) + 1, j))
        v = ix[c.voiced[ix]]
        s = v if len(v) >= 3 else ix
        weights_i = weights[s]

        def avg(q):
            return np.average(q[s], weights=weights_i, axis=0)

        rows.append(
            np.r_[
                median_pitch(f, s), avg(level), avg(bright), avg(alt.strength), j - i, avg(shape)
            ]
        )
    return Speech(
        f,
        alt.pitch,
        alt.strength,
        level,
        shape,
        bright,
        np.array(rows),
        np.asarray([q["tone"] for q in w]),
        c.f0_hz,
        c.voiced,
        item.pos,
    )


def at_original(obs, n):
    i = np.arange(n)
    j = np.searchsorted(obs.pos, i).clip(0, len(obs.pos) - 1)
    return np.where(abs(obs.pos[j] - i) < abs(obs.pos[(j - 1).clip(0)] - i), j, (j - 1).clip(0))


def match(x, old, points):
    j = at_original(x, len(old.pos))
    idx = np.flatnonzero(x.voice & (x.level > -32.0))
    u = x.pitch[idx] > 0
    err = st(x.pitch[idx]) - st(x.command[idx])
    active = x.voice & (x.level > -25.0)
    r = old.words[:, 0]
    reliable = (r > 0) & (x.words[:, 0] > 0)
    formant = x.words[:, 5:] - old.words[:, 5:]
    delta = st(x.words[:, 0][reliable]) - st(r[reliable])
    shift = st(x.command[j][old.voice]) - st(old.command[old.voice])

    def compare(k):
        return movement(sampled(getattr(old, k), points), sampled(getattr(x, k)[j], points))

    return dict(
        **compare("pitch"),
        **{"alt_" + k: v for k, v in compare("alt").items()},
        read_failure=1.0 - float(u.mean()),
        gross=float(np.mean((abs(err) >= 2.0) & u)),
        power_gap=checks.rmse(x.words[:, 1] - old.words[:, 1]),
        air_gap=checks.rmse(x.words[:, 3] - old.words[:, 3]),
        spectral=checks.rmse(formant),
        high_gap=checks.rmse(x.words[:, 2] - old.words[:, 2]),
        shade=float(np.median(x.brightness[active])),
        sharp=float(np.percentile(x.brightness[active], 95.0)),
        pitch95=float(np.percentile(x.pitch[idx][u], 95.0)),
        bias=float(np.median(delta)) if len(delta) else 0.0,
        measured=float(np.std(delta)) if len(delta) else 0.0,
        words_ok=int(len(delta)),
        movement=float(np.std(shift)),
        shift=float(np.median(shift)),
        duration=float(len(x.pos) * 0.005),
        rate=float(np.mean(x.words[:, 4] - old.words[:, 4]) * 5.0),
        strong=float(np.mean(x.strength[active])),
    )
