"""Blind acoustic contrasts with complete balanced sign grids. Save measurements, not input PCM."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import distance_transform_edt

from .control import DB, HOP, level, load, pack, select, stream
from .corpus import CACHE, digest, fingerprint
from .features import BANK_ID, observation, atlases
from .intervention import GROUPS, PAD, STEPS, apply, pad, plan
from .render import speech

HERE = Path(__file__).parent
ID = digest(BANK_ID + fingerprint(Path(__file__)) + fingerprint(HERE / "control.py"))
ROOT = CACHE / "factorial" / ID[:12]


@dataclass(frozen=True)
class Trial:
    kind: str
    step: int
    signs: str
    dc: bool = False

    @property
    def name(self):
        return self.kind + str(self.step) + self.signs + ("dc" if self.dc else "")


def grid():
    yield Trial("c0", 0, "")
    yield Trial("seed", 0, "")
    for kind, steps in STEPS.items():
        for step in steps:
            for signs in product("+-", repeat=len(GROUPS[kind])):
                yield Trial(kind, step, "".join(signs))
    for signs in product("+-", repeat=3):
        yield Trial("shift", 2, "".join(signs), True)


TRIALS = tuple(grid())
LOOKUP = {trial.name: i for i, trial in enumerate(TRIALS)}


def synth(c, seed, trial, cache):
    if trial.kind == "c0":
        return speech(c, seed)
    if trial.kind == "seed":
        return speech(c, seed + 47271)
    k = trial.kind, trial.step
    if k not in cache:
        cache[k] = plan(c, *k)
    altered = apply(c, cache[k], trial.signs, dc=trial.dc)
    return speech(altered, seed)


def materialize(r):
    path = ROOT / (r["uid"] + ".npz")
    if not path.exists():
        c = pad(load(r))
        cache = {}
        values = []
        for trial in TRIALS:
            wav = synth(c, r["seed"], trial, cache)
            values.append(observation(wav, c))
        pack(path, source=r["source"], version=ID, values=np.stack(values))
    return len(measurements(r))


def measurements(r):
    with np.load(ROOT / (r["uid"] + ".npz"), allow_pickle=False) as z:
        v = z["values"]
        n = (r["n"] + HOP - 1) // HOP
        if (
            str(z["version"]) != ID
            or str(z["source"]) != r["source"]
            or v.shape != (len(TRIALS), n, 9)
            or not np.isfinite(v).all()
        ):
            raise ValueError(f"Stale measurements {r['uid']}")
        return v


def masks(c):
    idx = np.arange(len(c.voiced))
    keep = (idx >= PAD + 8) & (idx < len(idx) - PAD - 8)
    vo = c.voiced & (c.f0_hz > 55)
    switches = np.r_[False, np.diff(vo)] | np.r_[np.diff(vo), False]
    dist = distance_transform_edt(~switches)
    db = level(c.log_env) / DB
    active = db > np.percentile(db[PAD:-PAD], 90) - 26
    inner = keep & vo & active & (dist >= 9)
    local = plan(c, "local", 2).support
    return {
        k: x[PAD:-PAD]
        for k, x in dict(
            full=keep,
            edge=keep & (dist <= 4),
            inside=inner,
            uv=keep & ~vo & (dist >= 9) & active,
            local=local,
            core=local & inner,
        ).items()
    }


def paired_values(values, kind, step, dc=False):
    """Average opposite minus same signs, marginalizing all remaining factors."""
    names = GROUPS[kind]
    keys = [j for j, t in enumerate(TRIALS) if (t.kind, t.step, t.dc) == (kind, step, dc)]
    if len(keys) != 2 ** len(names):
        raise ValueError("Incomplete factorial")
    x = values[keys]
    s = np.asarray([[1 if a == "+" else -1 for a in TRIALS[j].signs] for j in keys])
    for i, j in combinations(range(len(names)), 2):
        matched = s[:, i] == s[:, j]
        yield names[i] + names[j], x[~matched].mean(axis=0) - x[matched].mean(axis=0)
    # Jointly aligned versus a single discordant family.
    same = (s == s[:, [0]]).all(axis=1)
    for i, name in enumerate(names):
        rest = np.delete(s, i, axis=1)
        only = (rest == rest[:, [0]]).all(axis=1) & ~same
        yield name, x[only].mean(axis=0) - x[same].mean(axis=0)


def scores(r):
    c = pad(load(r))
    ann = masks(c)
    b = measurements(r)
    path = ROOT / (r["uid"] + "-scores.npz")
    if not path.exists():
        z = np.stack([np.stack([a.score(x) for a in atlases(r["sp"])]) for x in b])
        pack(path, version=ID, source=r["source"], values=z)
    with np.load(path, allow_pickle=False) as f:
        z = f["values"]
        if (
            str(f["version"]) != ID
            or str(f["source"]) != r["source"]
            or z.shape != (len(b), 2, b.shape[1])
            or not np.isfinite(z).all()
        ):
            raise ValueError("Inconsistent acoustic scores")
    return z, ann


def run_measure(r):
    z, m = scores(r)
    return [int(x.sum()) for x in m.values()]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("synth", "measure"))
    p.add_argument("block", choices=("pilot", "test"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if a.block == "test":
        from .register import verify

        verify()
    rows = select([a.block])
    fn = materialize if a.task == "synth" else run_measure
    t = time.monotonic()
    print(a.task, len(rows), len(TRIALS), ID, flush=True)
    for i, x in enumerate(stream(fn, rows, a.workers), 1):
        print(i, rows[i - 1]["uid"], x, round(time.monotonic() - t, 1), flush=True)
