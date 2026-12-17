"""Separate six-band aperiodicity observation conventions from the renderer's control.

In D the value is approximately 1 - correlation; in H it is half
the square root of a related quantity. Their time windows, clipping,
smoothing, frequency bands and alignment procedures also differ.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import time
import numpy as np

from .control import load, pack, select, clean, stream
from .corpus import CACHE, SPEAKERS, REPO, reference, digest, fingerprint
from .encoding import read
from .expected import calculate
from .moment_fit import HASH, solve, predict
from .moments import Moments

D_SOURCE = REPO / "pybot_cyber_larynx/clone.py"
BUILD = digest(HASH + fingerprint(Path(__file__)) + fingerprint(D_SOURCE))
ROOT = CACHE / ("ap-" + BUILD[:12])
GRAM = ROOT / "models.npz"
TYPES = ("native_d", "blind")
CENTER = np.array([0.08, 0.27, 0.37, 0.43, 0.456, 0.46])


def analyze(r):
    from pybot_cyber_larynx.clone import analyze_coherence_d4c_bap6

    if r["fold"] not in ("fit", "pilot", "units"):
        raise ValueError("Unexpected aperiodicity analysis split")
    c = load(r)
    path = ROOT / (r["uid"] + ".npz")
    if not path.is_file():
        d = analyze_coherence_d4c_bap6(reference(r), c.f0_hz, c.voiced)
        pack(path, loss=d, source=r["source"], build=BUILD)
    clean()
    return len(observation(r, c))


def observation(r, c):
    with np.load(ROOT / (r["uid"] + ".npz"), allow_pickle=False) as z:
        if (str(z["build"]), str(z["source"])) != (BUILD, r["source"]):
            raise ValueError("Unknown aperiodicity unit")
        d = z["loss"]
        if d.shape != c.bap.shape or not np.isfinite(d).all() or np.min(d) < 0.0 or np.max(d) > 1.0:
            raise ValueError("Invalid D observation")
        return d


def recode(c, values, method):
    """Replace only the predictor's BAP input. Never change the input to the renderer."""
    if np.shape(values) != c.bap.shape or not np.isfinite(values).all():
        raise ValueError("Expected six bounded aperiodicity values")
    if values.min() < 0 or values.max() > 1:
        raise ValueError("Expected aperiodicity in [0,1]")
    q = c.copy()
    v = q.voiced
    if method == "raw":
        q.bap[v] = values[v]
    elif method == "half":
        q.bap[v] = 0.5 * values[v]
    elif method == "clip":
        q.bap[v] = np.minimum(values[v], 0.5 * np.sqrt(0.985))
    elif method in ("root", "native_d"):
        q.bap[v] = 0.5 * np.sqrt(values[v])
    elif method == "blind":
        q.bap[v] = CENTER
    elif method == "reverse":
        from .intervention import runs

        for a, b in runs(v):
            q.bap[a:b] = 0.5 * np.sqrt(values[a:b][::-1])
    else:
        raise ValueError(method)
    return q


def design(x):
    return np.concatenate([x.static, x.motion], axis=2)


def gram(r):
    if r["fold"] != "fit":
        raise ValueError("Fit only")
    c, target = read(r)
    d = observation(r, c)
    outputs = []
    for method in TYPES:
        features = calculate(recode(c, d, method))
        y = (target.rho - features.analytic.rho)[:, :, None]
        z = np.concatenate([design(features), np.zeros_like(y), y], axis=2)
        w = features.active * c.voiced
        samples = np.ascontiguousarray(
            (z * np.sqrt(w / w.sum().clip(1.0))[:, None, None]).transpose(1, 0, 2)
        )
        outputs.append(samples.transpose(0, 2, 1) @ samples)
    return r["sp"], np.stack(outputs)


def train(workers):
    if not GRAM.exists():
        pairs = list(stream(gram, select(["fit"]), workers))
        raw = np.stack([np.mean([v for s1, v in pairs if s1 == s], axis=0) for s in SPEAKERS])
        pack(GRAM, build=BUILD, gram=raw)
    return parameters()


@lru_cache(maxsize=14)
def model(speaker, method):
    if speaker not in (*SPEAKERS, "transfer") or method not in TYPES:
        raise ValueError("Unknown calibration")
    with np.load(GRAM, allow_pickle=False) as f:
        if str(f["build"]) != BUILD:
            raise ValueError("Wrong calibration")
        g = f["gram"]
    mix = g[[s != speaker for s in SPEAKERS], TYPES.index(method)].mean(0)
    return solve(mix, mix.shape[-1] - 2)[..., 1]


def parameters():
    return {
        s + "/" + m: sha256(np.ascontiguousarray(model(s, m)).tobytes()).hexdigest()
        for s in (*SPEAKERS, "transfer")
        for m in TYPES
    }


def estimate(c, values, speaker, method):
    x = calculate(recode(c, values, method))
    if method not in TYPES:
        return predict(x, speaker).rho
    delta = np.einsum("tbk,bk->tb", design(x), model(speaker, method))
    return np.where(c.voiced[:, None], (x.analytic.rho + delta).clip(-0.95, 0.995), 0.0)


def with_rho(c, values, speaker, method, base):
    return Moments(base.db, estimate(c, values, speaker, method))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["train", "verify", "units"])
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    start = time.monotonic()
    if a.task == "train":
        n = sum(stream(analyze, select(["fit", "pilot"]), a.workers))
        print("AP observations", n, round(time.monotonic() - start, 1), flush=True)
        print("Fitted", len(train(a.workers)))
    elif a.task == "units":
        from .additional import rows

        print("AP observations", sum(stream(analyze, rows("units"), a.workers)))
    else:
        print(BUILD, len(parameters()))
