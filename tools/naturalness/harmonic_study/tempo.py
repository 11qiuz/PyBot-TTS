"""W43. Separate time-varying detail from time-persistent structure at equal contrast."""

from __future__ import annotations
from functools import lru_cache
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter1d
from ..c0_dynamics.corpus import read, fingerprint
from ..register_study import stats, ridges as rd
from . import (
    study as st,
    mixture as m,
    factorial as fa,
    structure as sh,
    persistence as ps,
    recover,
)

NAME = "tempo"
MILD = 0.70
REGIONS = ("mild", "slow", "fast", "flip")
MAIN = (
    "mic_error_middle_50_ms",
    "mic_error_middle_20_ms",
    "mic_error_middle_speed",
    "c0_error_middle_bend_shared",
    "mic_error_middle_bend",
    "mic_error_low_50_ms",
)
PAIRS = (("fast", "mild"), ("fast", "slow"), ("fast", "flip"), ("fast", "clear"))
PRIMARY = tuple((a, b, k) for a, b in PAIRS for k in MAIN)
EXTRA = tuple(
    (a, b, k)
    for a, b in (*PAIRS, ("fast", "plan"), ("fast", "both"), ("mild", "clear"))
    for k in dict.fromkeys((*MAIN, *recover.EXTRA, "mic_error_middle_valley", "middle_bend_air"))
    if (a, b, k) not in PRIMARY
)


def tag(record=False):
    return st.lock(
        NAME,
        ("mixture", "structure", "factorial", "persistence", "recover", "tempo"),
        record,
        (st.DOCS / "recover.json", st.DOCS / "recover-lock.json"),
    )


def match(x, z):
    """One scalar per harmonic group for a whole line. Softly cap exceptional peaks."""
    out = np.zeros_like(x)
    for a, b in sh.BANDS:
        ref = x[:, a:b]
        target = np.linalg.norm(ref)
        if target < 1.0e-12:
            continue
        delta = z[:, a:b]
        scale = target / np.linalg.norm(delta)
        if not np.isfinite(scale):
            raise ValueError("Degenerate detail")
        for _ in range(32):
            q = 6.8 * np.tanh((scale / 6.8) * delta)
            q -= q.mean(1, keepdims=True)
            factor = target / np.linalg.norm(q)
            scale *= factor
            if abs(factor - 1.0) < 1.0e-9:
                break
        if not np.isclose(np.linalg.norm(q), target, rtol=1.0e-7, atol=1.0e-10):
            raise ValueError("Different energy of log contrast")
        out[:, a:b] = q
    return out


def moves(src):
    c = src.control
    x = MILD * sh.boost(src)
    smooth = np.zeros_like(x)
    gate = sh.protection(c)
    for i, j in np.flatnonzero(np.diff(np.r_[False, c.voiced, False])).reshape(-1, 2):

        def blur(q):
            return gaussian_filter1d(q, 4.0, axis=0, mode="constant")

        support = gate[i:j, None]
        smooth[i:j] = support * blur(x[i:j]) / np.maximum(blur(support), 1.0e-7)
    slow = match(x, 0.15 * x + 0.85 * smooth)
    fast = match(x, x - 0.85 * smooth)
    return dict(mild=x, slow=slow, fast=fast, flip=sh.wrong_time(c, fast))


@lru_cache(maxsize=1)
def prior():
    return read(st.DOCS / "recover.json")


def reused(r):
    path = st.CACHE / "recover" / (r["uid"] + ".json")
    if fingerprint(path) != prior()["cases"][r["uid"]]:
        raise ValueError("Changed parent metrics")
    obj = read(path)
    if obj["uid"] != r["uid"] or obj["version"] != prior()["version"]:
        raise ValueError("Changed W42c cache")
    return obj


def augment(scores, old):
    c0 = old["scores"]["c0"]
    anchor = {k: v for k, v in c0.items() if not k.startswith(("mic_", "c0_"))}
    mic = {
        k[4:]: v for k, v in c0.items() if k.startswith("mic_") and not k.startswith("mic_error_")
    }
    recover.relative(scores, anchor, mic)
    if any(set(v) != set(c0) for v in scores.values()):
        raise ValueError("Different measures")


def compare(r):
    old = reused(r)
    a = m.setup(*st.utterance(r))
    less = sh.soft_air(a)
    d = rd.sites(less.control)
    scores = {}
    pcm = {}
    for key, command in moves(a.plan).items():
        src = sh.apply(less, command)
        pcm[key], obs, waves = fa.simulate(src, d)
        scores[key] = {**obs, **ps.stable(waves, d)}
        if not np.isclose(obs["power_air"], old["scores"]["clear"]["power_air"], atol=1.0e-10):
            raise ValueError("Air power changed")
    augment(scores, old)
    for k in ("plan", "clear", "both", "c0"):
        scores[k] = old["scores"][k]
        pcm[k] = old["pcm"][k]
    return dict(scores=scores, pcm=pcm)


def summary(rows):
    return stats.describe(rows, PRIMARY, EXTRA)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        result = st.run(NAME, t, compare, summary, a.workers, a.task == "report")
        for g, v in result.items():
            print(g, *MAIN)
            for arm, data in v["means"].items():
                print(arm, *[round(data[k], 4) for k in MAIN])


if __name__ == "__main__":
    main()
