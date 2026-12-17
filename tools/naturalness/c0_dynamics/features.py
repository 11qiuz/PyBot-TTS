"""Output-only acoustic measurements. No waveform target is needed to score a trial."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
import time

import numpy as np
from scipy.fft import rfft
from scipy.spatial import cKDTree

from .control import HOP, SR, pack, load, select, stream, ANALYSIS, clean
from .corpus import CACHE, SPEAKERS, fingerprint, digest, reference
from .intervention import pad, PAD
from .render import speech

HERE = Path(__file__).parent
BANK_ID = digest(
    ANALYSIS
    + "".join(fingerprint(HERE / f) for f in ("features.py", "render.py", "intervention.py"))
)
EDGES = (90, 350, 750, 1300, 2100, 3300, 4800, 7500, 11000)
LENGTH = 480
NFFT = 512
WINDOW = np.hanning(LENGTH)
WINDOW /= np.sqrt((WINDOW**2).sum())
BIN = np.digitize(np.fft.rfftfreq(NFFT, 1 / SR), EDGES)
MATRIX = np.column_stack([BIN == k for k in range(1, len(EDGES))]).astype(float)


def bands(wave, frames, origin):
    """Eight band powers plus RMS in dB at explicitly specified frame centres."""
    x = np.asarray(wave, float)
    t = origin + np.arange(frames) * HOP
    index = t[:, None] + np.arange(-LENGTH // 2, LENGTH // 2)
    seg = np.pad(x, LENGTH)[index + LENGTH]
    seg -= np.sum(seg * WINDOW**2, axis=1, keepdims=True)
    seg *= WINDOW
    p = abs(rfft(seg, axis=1, n=NFFT)) ** 2
    energy = (seg * seg).sum(axis=1)
    out = np.column_stack([p @ MATRIX * (2.0 / NFFT), energy])
    return 10.0 * np.log10(np.maximum(1.0e-14, out))


def relative(b):
    return (b - np.percentile(b[:, -1], 90)).clip(-65, 18)


def context(b):
    """Band levels and centered 20 ms changes. No voicing mask or source identity as input."""
    z = relative(b)[:, :-1]
    x = np.pad(z, ((2, 2), (0, 0)), mode="edge")
    return np.column_stack((z, x[4:] - x[:-4]))


def observation(wav, c, *, start=PAD, offset=60):
    return bands(wav, len(c.voiced) - 2 * start, start * HOP + offset)


def build_row(r):
    path = CACHE / "observations" / (r["uid"] + ".npz")
    if not path.exists():
        c = pad(load(r))
        synth = speech(c, r["seed"])
        r0 = bands(reference(r), len(c.voiced) - 2 * PAD, 0)
        s0 = observation(synth, c)
        pack(path, real=r0, c0=s0, bank=BANK_ID, source=r["source"])
    return read_row(r).shape


def read_row(r):
    path = CACHE / "observations" / (r["uid"] + ".npz")
    with np.load(path, allow_pickle=False) as f:
        if str(f["bank"]) != BANK_ID or str(f["source"]) != r["source"]:
            raise ValueError(f"Changed observation {path}")
        return np.stack((f["real"], f["c0"]))


class Atlas:
    """Nearest observations in a reference-only bank of other sentences."""

    def __init__(self, data):
        data = np.vstack([context(b)[2:-2:2] for b in data])
        self.scale = data.std(axis=0).clip(2.0)
        self.index = cKDTree(data / self.scale, leafsize=32)

    def score(self, b):
        d, _ = self.index.query(context(b) / self.scale, k=[5], workers=1)
        return np.log((d[:, 0] / 4.0).clip(1.0e-5))


@lru_cache(maxsize=len(SPEAKERS))
def atlases(speaker):
    if speaker not in SPEAKERS:
        raise ValueError("Unknown reference speaker")
    data = [read_row(r) for r in select(["fit"]) if r["sp"] == speaker]
    return tuple(Atlas([b[i] for b in data]) for i in (0, 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    start = time.monotonic()
    rows = select(["fit"])
    for i, shape in enumerate(stream(build_row, rows, a.workers), 1):
        if i % 24 == 0 or i in (1, len(rows)):
            print(i, shape, round(time.monotonic() - start, 1), flush=True)
    clean()
