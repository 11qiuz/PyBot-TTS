"""Analyze TRAIN recordings once. Save only explicit acoustic controls."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import os
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np

from .corpus import CACHE, FOLD, EXP, REPO, fingerprint, inventory, reference

SR, HOP = 24000, 120
DB = np.log(10.0) / 20
KEYS = ("f0_hz", "voiced", "log_env", "bap")
BLOCKED = frozenset(
    (
        "torch",
        "tensorflow",
        "onnx",
        "onnxruntime",
        "pyworld",
        "torchaudio",
        "faster_whisper",
        "funasr",
        "distillmos",
        "utmosv2",
        "transformers",
        "modelscope",
        "speechbrain",
        "jax",
        "keras",
    )
)
INPUTS = (
    EXP / "larynx/synth_v2.py",
    EXP / "larynx/synth.py",
    REPO / "legacy/exp_v9_clarity_pro/hnm_v9.py",
    REPO / "legacy/exp_v12_natural_vocoder/v12_bank.py",
)
ANALYSIS = sha256(("c0-controls-1/" + "".join(fingerprint(f) for f in INPUTS)).encode()).hexdigest()


def clean():
    bad = sorted(BLOCKED.intersection(sys.modules))
    if bad:
        raise RuntimeError(f"Do not load evaluators or external vocoders here {bad}")


def level(env):
    """Log RMS with the one-sided Parseval endpoints included exactly once."""
    p = np.exp(2 * env)
    return 0.5 * np.log(
        (p[:, 0] + p[:, -1] + 2 * np.sum(p[:, 1:-1], axis=1)) / (2 * (p.shape[1] - 1))
    )


def split(env):
    lev = level(env)
    return lev, env - lev[:, None]


def compose(lev, shape):
    return shape + (lev - level(shape))[:, None]


def pack(path, **fields):
    if any(np.asarray(v).dtype.hasobject for v in fields.values()):
        raise ValueError("Only scalar strings and numerical arrays can enter this archive")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="wb") as f:
        np.savez(f, **fields)
    os.replace(f.name, path)


def validate(c):
    if not (len(c.voiced) - 1) * HOP < c.n_samples <= len(c.voiced) * HOP:
        raise ValueError("Inconsistent control clock")
    if not all(np.isfinite(getattr(c, k)).all() for k in KEYS):
        raise ValueError("Non-finite controls")
    if (c.f0_hz[c.voiced] <= 0).any() or (c.bap < 0).any() or (c.bap > 1).any():
        raise ValueError("Invalid pitch or BAP")
    clean()
    return c


def analyse(x):
    from exp_20_pybot_larynx.larynx.synth import LarynxControl
    from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env

    clean()
    env, f0, v, bap = analyze_true_harmonic_env(x)
    return validate(LarynxControl(np.where(v, f0, 0.0), v, env, bap, n_samples=len(x)))


def load(r):
    from exp_20_pybot_larynx.larynx.synth import LarynxControl

    path = CACHE / "ctrl" / (r["uid"] + ".npz")
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(KEYS) | {"analysis", "source", "n"} or (
            str(z["analysis"]),
            str(z["source"]),
            int(z["n"]),
        ) != (ANALYSIS, r["source"], r["n"]):
            raise ValueError(f"Unexpected acoustic archive {path}")
        return validate(LarynxControl(**{k: z[k] for k in KEYS}, n_samples=r["n"]))


def prepare(r):
    path = CACHE / "ctrl" / (r["uid"] + ".npz")
    if not path.exists():
        c = analyse(reference(r))
        pack(
            path,
            analysis=ANALYSIS,
            source=r["source"],
            n=r["n"],
            **{k: getattr(c, k) for k in KEYS},
        )
    c = load(r)
    return len(c.voiced), int(np.sum(c.voiced))


def stream(fn, items, workers):
    if not 1 <= workers <= 10:
        raise ValueError("Expected one to ten processes")
    if workers == 1:
        yield from map(fn, items)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            yield from pool.map(fn, items, chunksize=1)


def select(folds, slot=0, total=1):
    if (
        not folds
        or len(folds) != len(set(folds))
        or set(folds) - FOLD.keys()
        or not 0 <= slot < total
    ):
        raise ValueError("Unexpected split or partition")
    rows = inventory()
    return [r for f in folds for r in rows if r["fold"] == f][slot::total]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fold", nargs="+", choices=FOLD)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    start = time.monotonic()
    items = select(args.fold)
    n = v = 0
    for i, (a, b) in enumerate(stream(prepare, items, args.workers), 1):
        n += a
        v += b
        if i % 24 == 0 or i in (1, len(items)):
            print(
                f"{i}/{len(items)} {v}/{n} voiced frames, {time.monotonic()-start:.1f}s", flush=True
            )
    clean()
