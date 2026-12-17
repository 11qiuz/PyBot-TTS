"""W46. How much does a same-utterance skeleton help on top of sparse shape and level?"""

from __future__ import annotations
from dataclasses import dataclass
import argparse
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from ..c0_dynamics.excitation import prepare
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read
from ..register_study import stats, corpus, open_controls, extended, ridges as rd
from . import (
    study as st,
    mixture as m,
    performance as pf,
    readings as rr,
    paired,
    landmarks as lm,
    hint,
    factorial as fa,
)

NAME = "skeleton"
FACTORS = ("spectral", "pitch", "pace", "air")
MAIN = ("pitch", "rise", "spacing", "corr", "vowel", "loud", "tail")
ARMS = m.ARMS


def tag(record=False):
    return st.lock(
        NAME,
        (
            "skeleton",
            "performance",
            "readings",
            "checks",
            "paired",
            "mixture",
            "landmarks",
            "hint",
            "factorial",
        ),
        record,
        (st.DOCS / "hint.json",),
    )


@dataclass(frozen=True)
class Teacher:
    source: object
    pitch: np.ndarray
    scale: np.ndarray
    angle: np.ndarray
    ref: object
    spans: np.ndarray


def teacher(r, a, c):
    if r not in st.panel():
        raise ValueError("Closed branch")
    z = paired.pair(r, a, c, secondary=False)
    v = open_controls.load(r) if r["part"] == "probe" else extended.labels(r)
    grid, coeff = hint.profile(a, z, "thirds")
    shaped = lm.apply(a.plan, lm.expand(grid, coeff), lm.support(a.plan, a.stage.t))
    # Log pitch with isolated tracking errors limited. The text voicing flags stay fixed.
    f = v.f0_hz
    track = pf.interpolate_missing(f, v.voiced & (f >= 58.0) & (f <= 205.0))
    notes = 12.0 * np.log2(track / 102.0)
    robust = np.clip(
        notes,
        median_filter(notes, 7, mode="nearest") - 2.5,
        median_filter(notes, 7, mode="nearest") + 2.5,
    )
    goal = paired.sample(gaussian_filter1d(robust, 0.85), z.primary)
    base = a.plan.control
    contour = pf.smooth_v(
        (goal - 12.0 * np.log2(base.f0_hz.clip(58.0) / 102.0)).clip(-8.0, 8.0), base.voiced, 0.95
    )
    # An average derivative, not a lookup/reordering of audio.
    scale = gaussian_filter1d(np.gradient(z.primary), 5.0, mode="nearest").clip(0.45, 2.35)
    radius = m.ratio(prepare(v, r["seed"]))
    radius[~v.voiced] = np.pi / 2.0
    target = paired.sample(gaussian_filter1d(radius, 1.05, axis=0, mode="nearest"), z.primary)
    angle = (0.97 * target + 0.03 * m.ratio(a.plan)).clip(0.0, np.pi / 2.0)
    spans = (
        np.rint(np.interp(a.stage.t - 0.5, np.arange(len(a.want)), z.primary) + 0.5)
        .astype(int)
        .clip(0, z.count)
    )
    return Teacher(shaped, contour, scale, angle, v, spans)


def version(a, teacher, arm):
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    spectral, pitch, pace, air = map(int, arm)
    src = teacher.source if spectral else a.plan
    if air:
        src = m.redistribute(src, teacher.angle)
    if pitch:
        src = pf.repitch(src, teacher.pitch)
    return pf.time(src, a.stage.t, teacher.scale if pace else None)


def play(item):
    return rd.pf.render(rd.pf.build(item.src, "bands"))


def compare(r):
    info = st.utterance(r)
    a = m.setup(*info)
    s = teacher(r, a, info[0])
    target = rr.observe(corpus.reference(r), a.words, s.spans, len(s.ref.voiced), True)
    scores = {}
    pcm = {}
    for arm in ARMS:
        item = version(a, s, arm)
        y = play(item)
        pcm[arm] = [pcm_hash(y)]
        obs = rr.observe(y, a.words, item.spans, len(item.src.control.voiced))
        scores[arm] = {**rr.compare(target, obs), "frames": len(item.src.control.voiced)}
    prior = read(st.DOCS / "hint.json")["pcm"][r["uid"]]
    if pcm["0000"] != prior["plan"] or pcm["1000"] != prior["thirds"]:
        raise ValueError("Unexpected starting sound")
    return dict(scores=scores, pcm=pcm)


def summary(rows):
    out = stats.describe(rows, ())
    effects = {}
    for k in rows[0]["scores"]["0000"]:
        x = {arm: np.array([r["scores"][arm][k] for r in rows]) for arm in ARMS}
        effects[k] = {}
        for name, diff in fa.split(x).items():
            if name in m.KEYS:
                label = FACTORS[m.KEYS.index(name)]
                effects[k][label] = st.paired(rows, diff, len(MAIN) * 4 if k in MAIN else 1)
        effects[k]["all"] = st.paired(rows, x["1111"] - x["0000"])
    out.update(effects=effects)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        lines = [r for r in st.panel() if r["part"] != "more"]
        result = st.run(NAME, t, compare, summary, a.workers, a.task == "report", lines)
        for g, z in result.items():
            for k in MAIN:
                print(g, k, *[round(z["effects"][k][f]["mean"], 4) for f in FACTORS])
