"""Recreate R5.2 DEV22 numerical controls and verify PCM against the frozen editions."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import io
import time
import wave

import numpy as np

from .control import HOP, KEYS, clean, pack, validate
from .corpus import CACHE, read
from .render import speech

ARMS = ("Narration", "Calibrated")
FOLDS = ("dev10", "fresh12")
VERSION = "02e72d0e197ba6bc776582dd87b190116eb92579a7a9f3944a2ca5d35add57bd"
FIELDS = (*KEYS, "rd", "jitter_frac", "shimmer_frac", "glottal_tilt_db_per_oct")
ROOT = CACHE / "R52"


@dataclass(frozen=True)
class Example:
    sp: str
    uid: str
    seed: int
    samples: int
    digest: str
    corpus: str

    @property
    def path(self):
        return ROOT / (self.sp + "_" + self.uid + ".npz")


def pcm_hash(x):
    y = np.rint(x.astype(float) * (1 << 23)).clip(-(1 << 23), (1 << 23) - 1).astype("<i4")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 3, 24000, 0, "NONE", "not compressed"))
        f.writeframes(y.view(np.uint8).reshape(-1, 4)[:, :3].tobytes())
    return sha256(buf.getvalue()).hexdigest()


def example(r):
    if r["version"] != VERSION or r["corpus"] not in FOLDS:
        raise ValueError("Not part of R5.2 DEV22")
    return Example(r["sp"], r["uid"], r["seed"], r["frames"], r["sha256"], r["corpus"])


def examples():
    from tools.naturalness.cyber_r52.corpus import OUT

    result = [
        example(r) for a in ARMS for f in FOLDS for r in read(OUT / "mf" / (f + "_" + a + ".json"))
    ]
    if len(result) != 110 or len({r.path for r in result}) != 110:
        raise ValueError("Incomplete DEV22 grid")
    return result


def load_public(row, *, verify_pcm=False):
    from exp_20_pybot_larynx.larynx.synth import LarynxControl

    with np.load(row.path, allow_pickle=False) as f:
        if (str(f["version"]), str(f["digest"]), int(f["n"]), int(f["seed"])) != (
            VERSION,
            row.digest,
            row.samples,
            row.seed,
        ):
            raise ValueError(f"Incorrect source {row.uid}")
        c = LarynxControl(**{name: f[name] for name in FIELDS}, n_samples=row.samples)
    validate(c)
    if verify_pcm and pcm_hash(speech(c, row.seed)) != row.digest:
        raise ValueError(f"Controls cannot reproduce {row.path}")
    return c


def extract(arm):
    from tools.naturalness.cyber_r52.render import Voices
    from tools.naturalness.cyber_r52.freeze import verify
    from tools.naturalness.cyber_r52.corpus import OUT, grid

    if arm not in ARMS or verify() != VERSION:
        raise ValueError("Unexpected edition")
    voices = Voices()
    t = time.monotonic()
    for fold in FOLDS:
        rows = grid(OUT, fold, arm, VERSION)
        for i, r in enumerate(rows, 1):
            ex = example(r)
            if not ex.path.exists():
                result = voices.speak(arm, r)
                c = result.ctrl
                if (
                    pcm_hash(result.wav) != ex.digest
                    or not (len(c.voiced) - 1) * HOP < ex.samples <= len(c.voiced) * HOP
                ):
                    raise ValueError(f"Original render mismatch at {ex.uid}, {ex.sp}")
                pack(
                    ex.path,
                    version=VERSION,
                    seed=ex.seed,
                    digest=ex.digest,
                    n=ex.samples,
                    **{k: getattr(c, k) for k in FIELDS},
                )
            load_public(ex, verify_pcm=True)
            if i % 8 == 0 or i in (1, len(rows)):
                print(fold, i, len(rows), round(time.monotonic() - t, 1), flush=True)
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    extract(p.parse_args().arm)
