"""Leave-one-speaker-out high-band depth regression on old parameters only."""

from __future__ import annotations
import argparse
from functools import lru_cache

import numpy as np
from ..c0_dynamics.coherence import interior
from ..c0_dynamics.control import clean, load, select, stream
from ..c0_dynamics.corpus import SPEAKERS, digest, fingerprint
from . import features, labels, trees
from .corpus import CACHE

VERSION = digest(
    labels.VERSION + "".join(fingerprint(x) for x in (__file__, features.__file__, trees.__file__))
)
ROOT = CACHE / ("depth-" + VERSION[:14])
VOICES = (*SPEAKERS, "transfer")
KINDS = ("pitch_only", "static", "motion")


def path(voice, kind):
    if voice not in VOICES or kind not in KINDS:
        raise ValueError("Unknown regressor")
    return ROOT / f"{voice}-{kind}.npz"


def files():
    return [path(v, k) for v in VOICES for k in KINDS]


def training(voice):
    if voice not in VOICES:
        raise ValueError("Invalid exclusion")
    eligible = [r for r in select(["fit"]) if r["sp"] != voice]
    if len(eligible) != (240 if voice == "transfer" else 200):
        raise ValueError("Wrong fit selection")
    return eligible


def fit(voice):
    todo = [k for k in KINDS if not path(voice, k).is_file()]
    if todo:
        tables = {k: [] for k in todo}
        labels_, weights = [], []
        for r in training(voice):
            basis = features.design(load(r))
            v = basis.voiced
            m = labels.fetch(r)[1]
            if v.sum() < 1 or len(m) != len(v):
                raise ValueError("Unusable TRAIN utterance")
            for key in todo:
                tables[key].append(getattr(basis, key)[v])
            labels_.append(m[v])
            weights.append(np.full(v.sum(), 1.0 / v.sum()))
        y, w = np.concatenate(labels_), np.concatenate(weights)
        for k in todo:
            x = np.vstack(tables[k])
            model = trees.fit(x, y, w)
            model.write(path(voice, k), VERSION)
    for k in KINDS:
        predictor(voice, k)
    clean()
    return voice


@lru_cache(maxsize=21)
def predictor(voice, kind):
    return trees.read(path(voice, kind), VERSION)


def estimate(c, voice, kinds=("motion",)):
    basis = features.design(c)
    return {
        kind: np.where(
            basis.voiced, predictor(voice, kind)(getattr(basis, kind)).clip(0.0, 1.0), 0.0
        )
        for kind in kinds
    }


def pilot():
    rows = []
    for r in select(["pilot"]):
        c = load(r)
        ix = interior(c)[::2]
        obs = labels.fetch(r)[1][ix]
        m = estimate(c, r["sp"], KINDS)
        err = []
        for v in m.values():
            x = v[ix]
            err.extend(
                [np.sqrt(((x - obs) ** 2).mean()), np.mean(x - obs), np.corrcoef(x, obs)[0, 1]]
            )
        rows.append([obs.mean(), obs.std(), *err])
    for k, x in zip(SPEAKERS, np.array(rows).reshape(6, 3, -1), strict=True):
        print(k, np.round(x.mean(0), 3))
    print("all", np.round(np.nanmean(rows, axis=0), 3))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("fit", "pilot"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.task == "fit":
        for s in stream(fit, VOICES, args.workers):
            print(VERSION[:14], s, flush=True)
    else:
        pilot()
