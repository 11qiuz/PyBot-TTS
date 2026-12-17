"""Cross-grid interpolation with every odd harmonic hidden, including at nearby times."""

from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import argparse
import numpy as np
from scipy.fft import rfft
from scipy.ndimage import minimum_filter1d

from .control import HOP, SR, ANALYSIS, load, select, pack, stream, clean
from .corpus import CACHE, SPEAKERS, reference, digest, fingerprint
from .secant import OFFSETS, evidence, masks

NFFT = 8192
MAX_ORDER = 64
SHIFT = 10
OVERLAP = 2
HORIZONS = (SHIFT, OVERLAP)
REG = 0.025
BUILD = digest(
    ANALYSIS + fingerprint(Path(__file__)) + fingerprint(Path(__file__).with_name("secant.py"))
)
ROOT = CACHE / ("sweep-" + BUILD[:12])
GRAM = ROOT / "fit.npz"


def amplitudes(wave, centers, pitch):
    """Three-period Hann. Interpolate linear magnitudes on a dense zero-padded FFT."""
    wave = np.asarray(wave, float)
    pitch = np.asarray(pitch, float)
    centers = np.asarray(centers, int)
    if len(pitch) != len(centers) or np.any((pitch < 80.0) | (pitch > 400.0)):
        raise ValueError("Invalid harmonic centers")
    out = np.zeros((len(centers), MAX_ORDER + 1))
    wave = np.pad(wave, 480)
    v = np.arange(-456, 456)
    for left in range(0, len(centers), 48):
        group = slice(left, left + 48)
        f = pitch[group, None]
        cycles = v[None, :] * f / SR
        w = 1.0 + np.cos(np.pi * np.clip(cycles / 1.5, -1.0, 1.0))
        w /= w.sum(1, keepdims=True)
        signals = wave[centers[group, None] + 480 + v]
        power = np.abs(rfft(w * signals, n=NFFT, axis=1))
        where = f * np.arange(MAX_ORDER + 1) * (NFFT / SR)
        a = where.astype(int).clip(0, NFFT // 2 - 1)
        b = np.clip(where - a, 0, 1)
        ix = np.arange(len(a))[:, None]
        out[group] = np.where(where < NFFT / 2, (1 - b) * power[ix, a] + b * power[ix, a + 1], 0.0)
    return 20.0 * np.log10(out.clip(1.0e-10))


def encode(r):
    if r["fold"] not in ("fit", "pilot", "sampling"):
        raise ValueError("Not a sampling study row")
    path = ROOT / (r["uid"] + ".npz")
    if not path.exists():
        c = load(r)
        ok = c.voiced & (c.f0_hz >= 80) & (c.f0_hz <= 400)
        ix = np.flatnonzero(ok)
        levels = np.full((len(ok), MAX_ORDER + 1), -200.0)
        levels[ix] = amplitudes(reference(r), ix * HOP, c.f0_hz[ix])
        # Store only the real amplitude statistics, separating the answer from input.
        pack(path, even=levels[:, ::2], odd=levels[:, 1::2], source=r["source"], build=BUILD)
    clean()
    return r["uid"]


def open_case(r):
    c = load(r)
    with np.load(ROOT / (r["uid"] + ".npz"), allow_pickle=False) as a:
        if (str(a["source"]), str(a["build"])) != (r["source"], BUILD):
            raise ValueError("Stale spectral measurement")
        return c.f0_hz, a["even"], a["odd"]


@dataclass(frozen=True)
class Sample:
    time: np.ndarray
    odd: np.ndarray
    pitch: np.ndarray
    db: np.ndarray
    floor: np.ndarray

    def held(self, answer):
        return np.maximum(answer[self.time, self.odd // 2], self.floor)

    def data(self):
        return evidence(self.odd, self.pitch, self.db)


def select_hidden(f, even, horizon):
    """Choose a common sample for both lags. Odd magnitudes never enter selection."""
    if horizon not in HORIZONS or even.shape != (len(f), MAX_ORDER // 2 + 1):
        raise ValueError("Invalid observation grid")
    ok = (f >= 80) & (f <= 400)
    if not ok.any():
        raise ValueError("No valid pitch")
    loud = even[:, 1:7].max(1)
    continuous = minimum_filter1d(ok.astype(int), size=2 * SHIFT + 1, mode="constant", cval=0) > 0
    ix = np.flatnonzero(continuous & (loud >= np.percentile(loud[ok], 90) - 24.0))
    all_times = ix[:, None] + np.array([-SHIFT, -OVERLAP, OVERLAP, SHIFT])
    ratio = f[all_times] / f[ix, None]
    ix = ix[(np.abs(np.log2(ratio)) < 0.30).all(1)]
    choices = np.arange(5, MAX_ORDER - 2, 2)
    i, j = np.nonzero((f[ix, None] * choices <= 4500.0) & (f[ix, None] * choices >= 450.0))
    if len(i) == 0:
        raise ValueError("Insufficient continuous speech")
    center = ix[i]
    k = choices[j]
    times = center[:, None] + np.array([-horizon, 0, horizon])
    orders = (k[:, None] + OFFSETS) // 2
    observed = even[times[:, :, None], orders[:, None, :]]
    floor = loud[times] - 55.0
    return Sample(center, k, f[times], np.maximum(observed, floor[:, :, None]), floor[:, 1])


def moments(r):
    if r["fold"] != "fit":
        raise ValueError("Fit only on TRAIN fit")
    f, even, odd = open_case(r)
    result = []
    dims = []
    for h in HORIZONS:
        case = select_hidden(f, even, h)
        z = case.data()
        dims = [x.shape[1] for x in masks(z)]
        x = np.column_stack([z.directed, (case.held(odd) - z.midpoint).clip(-21, 21)])
        result.append(x.T @ x / len(x))
    return r["sp"], np.stack(result), dims


def train(workers):
    if not GRAM.exists():
        cases = list(stream(moments, select(["fit"]), workers))
        xy = np.stack([np.mean([a for s, a, _ in cases if s == sp], axis=0) for sp in SPEAKERS])
        pack(GRAM, build=BUILD, xy=xy, dims=cases[0][2])


@lru_cache(maxsize=12)
def models(sp, h):
    if sp not in SPEAKERS:
        raise ValueError("Unknown holdout")
    with np.load(GRAM, allow_pickle=False) as f:
        if str(f["build"]) != BUILD:
            raise ValueError("Old fit")
        q = f["xy"][[s != sp for s in SPEAKERS], HORIZONS.index(h)].mean(0)
        dims = f["dims"]
    var = (np.diag(q) - q[0] ** 2).clip(1e-6)
    var[0] = 0.0
    a = q + REG * np.diag(var)
    return tuple(np.linalg.solve(a[:d, :d], q[:d, -1]) for d in dims)


def parameters():
    return {
        s + "/" + str(h): sha256(np.concatenate(models(s, h)).tobytes()).hexdigest()
        for s in SPEAKERS
        for h in HORIZONS
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("train", "verify", "sampling"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if a.task == "train":
        print(
            "Measurements",
            len(list(stream(encode, select(["fit", "pilot"]), a.workers))),
            flush=True,
        )
        train(a.workers)
        print(BUILD, len(parameters()))
    elif a.task == "sampling":
        from .additional import rows

        print("Measurements", len(list(stream(encode, rows("sampling"), a.workers))))
    else:
        print(BUILD, len(parameters()))
