"""Phase-free encoding for two-lag C0 experiments and a pulse-concentration readout."""

from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .additional import BLOCKS, rows
from .aperture import Analysis, Target
from .control import SR, HOP, ANALYSIS, clean, pack, load, select, stream
from .corpus import CACHE, digest, fingerprint, reference
from .encoding import prepare as extend


BUILD = digest(
    ANALYSIS + fingerprint(Path(__file__)) + fingerprint(Path(__file__).with_name("aperture.py"))
)
ROOT = CACHE / ("lags-" + BUILD[:12])


def prepare(r):
    if r["fold"] not in ("fit", "pilot", "source", "replicate"):
        raise ValueError("Unexpected input")
    path = ROOT / (r["uid"] + ".npz")
    if not path.is_file():
        c = load(r)
        t = Analysis(c.f0_hz).encode(reference(r))
        pack(path, db=t.db, first=t.first, second=t.second, build=BUILD, source=r["source"])
    if r["fold"] in ("source", "replicate"):
        extend((r, False))
    clean()
    return len(read(r).db)


def read(r):
    with np.load(ROOT / (r["uid"] + ".npz"), allow_pickle=False) as z:
        if set(z.files) != {"db", "first", "second", "build", "source"} or (
            str(z["source"]),
            str(z["build"]),
        ) != (r["source"], BUILD):
            raise ValueError("Inconsistent two-lag observation")
        return Target(z["db"], z["first"], z["second"])


def concentration(wav, c, index, origin=0):
    """Modulation at F0 of high-band squared pressure, independent of cycle origin."""
    hf = sosfiltfilt(butter(4, (2500.0, 7500.0), fs=SR, btype="bandpass", output="sos"), wav)
    t = index * HOP + origin
    pitch = c.f0_hz[index]
    x = np.arange(-1024, 1024)
    phase = pitch[:, None] * x / SR
    w = 1.0 + np.cos(np.pi * (phase / 3.0).clip(-1.0, 1.0))
    w /= w.sum(1, keepdims=True)
    power = np.pad(hf, 1024)[t[:, None] + x + 1024] ** 2
    p = np.sum(w * power, axis=1, keepdims=True)
    normalized = power / p.clip(1.0e-18)
    kurtosis = np.sum(w * normalized**2, axis=1)
    mod = abs(np.sum(w * normalized * np.exp(2j * np.pi * phase), axis=1))
    return np.column_stack([np.log(kurtosis.clip(1.0e-6)), mod])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("block", choices=("fit", "pilot", "source", "replicate"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    items = rows(a.block) if a.block in BLOCKS else select([a.block])
    print(BUILD, sum(stream(prepare, items, a.workers)))
