"""W21b. Does estimating the rate over overlapping vowel intervals help?"""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import analyse, clean
from ..c0_dynamics.public import pcm_hash
from . import (
    rhythm as rhy,
    corpus,
    extended,
    body,
    source,
    open_controls,
    lingual,
    coherent,
    cadence,
    pacing,
    accents,
    spoken_test,
    delivery_test,
    context_pair,
)
from .freeze import lock

NAME = "rhythm_test"
ROOT = corpus.CACHE / NAME
METRICS = (
    "bands_beat",
    "events_beat",
    "bands_pattern",
    "events_pattern",
    "allocation",
    "bands_mouth",
    "events_mouth",
)
PRIMARY = tuple(
    (a, b, k)
    for a, b, keys in (
        ("events", "old", METRICS + ("bands_tail", "events_tail", "bands_legs", "events_legs")),
        ("events", "uniform", METRICS[:5]),
        ("events", "swap", METRICS[:5]),
        ("events", "sound", METRICS[:5]),
        ("events", "local", METRICS[:3]),
        ("events", "direct", METRICS[:4]),
        ("pause", "old", ("allocation", "err_pause_time", "shallow_allocation", "deep_allocation")),
        ("ease", "old", ("bands_beat", "bands_tail", "bands_rushed", "bands_late", "allocation")),
    )
    for k in keys
)
EXTRA = tuple(
    (a, "old", k)
    for a in rhy.MODES[1:]
    for k in (
        *METRICS,
        "bands_late",
        "bands_rushed",
        "bands_bias",
        "bands_tail",
        "events_tail",
        "bands_mean",
        "err_open_time",
        "err_pause_time",
        "shallow_allocation",
        "deep_allocation",
        "bands_legs",
        "events_legs",
        "duration",
    )
    if (a, "old", k) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": delivery_test.verify()},
        ("rhythm", "rhythm_test", "context_pair"),
        record=record,
        observed=ROOT.exists(),
        extras=(rhy.FILE, context_pair.INDEX),
    )


def positions(x, c, t, real=False):
    a = accents.tensor(x, len(c.voiced), real)
    return 5 * rhy.centers(a[:, 0], t)


def steps(w):
    i, j, n = np.asarray(list(rhy.intervals(w)), int).T
    end = coherent.numbering(w)[1][j]
    return dict(
        i=i,
        j=j,
        nonstop=n == 0,
        beat=(n == 0) & (j - i == 1),
        tail=(n == 0) & (j - i == 1) & (end <= 1),
        cross=n > 0,
        legs=(n == 0) & (j - i >= 2),
        long=(n == 0) & (j - i > 2),
    )


def errors(centers, target, group):
    i, j = group["i"], group["j"]
    h = centers[j] - centers[i]
    t = target[j] - target[i]
    d = h - t
    hit = group["beat"]
    k = j - i

    def mean(x, mask):
        if not np.any(mask):
            raise ValueError("No intervals")
        return float(np.mean(x[mask]))

    return dict(
        beat=mean(abs(d), hit),
        mean=mean(h, hit),
        bias=mean(d, hit),
        tail=mean(abs(d), group["tail"]),
        mouth=mean(abs(d), k == 1),
        legs=mean(abs(d) / np.sqrt(k), group["legs"]),
        pattern=mean(abs(d) / np.sqrt(k), group["nonstop"]),
        late=mean(np.maximum(d - 25.0, 0.0), hit),
        rushed=mean(np.maximum(-d - 25.0, 0.0), hit),
    )


def inspect(r, w, anchor, t):
    y = corpus.reference(r)
    ref = analyse(y) if r["part"] in ("eval", "longcheck") else open_controls.load(r)
    targets = {}
    for key in ("bands", "events"):
        q, _ = accents.align(ref, anchor, t, key)
        targets[key] = positions(y, ref, q, True)
    return cadence.measures(y), targets


def observe(meas, targets, wave, c, t, group):
    obs = pacing.compare(meas, cadence.measures(wave))
    pos = positions(wave, c, t)
    for key, v in targets.items():
        obs.update({key + "_" + name: a for name, a in errors(pos, v, group).items()})
    return obs, pos


def measure(r, tag):
    c = corpus.load(r, True)
    w, b = extended.plan(r)
    group = steps(w)
    anchor = body.control(c, "welt")
    t = lingual.project(b, c)
    mech, ref = inspect(r, w, anchor, t)
    hashes = {}
    detail = {k: v.tolist() for k, v in ref.items()}
    scores = {}
    for k in rhy.MODES:
        u, t = rhy.place(c, w, b, k)
        y = source.render(body.excitation(u, r["seed"], "welt")).normalized
        hashes[k] = pcm_hash(y)
        if k == "old" and hashes[k] != pcm_hash(body.infer(c, r["seed"], "welt")):
            raise ValueError("Timing identity check")
        scores[k], p = observe(mech, ref, y, u, t, group)
        detail[k] = p.tolist()
    if len(set(scores[k]["duration"] for k in ("events", "uniform", "swap"))) != 1:
        raise ValueError("Clock length differs")
    clean()
    return dict(
        uid=r["uid"],
        source=r["source"],
        sp=r["sp"],
        part=r["part"],
        hashes=hashes,
        version=tag,
        positions=detail,
        scores=scores,
    )


def run(tag, workers, report, part="probe", name=NAME):
    if (part == "probe") != (name == NAME):
        raise ValueError("Separate registration required")
    spoken_test.study(tag, workers, report, part, name, measure, PRIMARY, EXTRA)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
