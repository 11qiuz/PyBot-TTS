"""W50. Where in the moving vocal colour is the gap between C0 and the text plan?"""

from __future__ import annotations
from dataclasses import dataclass
import argparse
import numpy as np
from ..c0_dynamics.excitation import prepare
from ..c0_dynamics.public import pcm_hash
from ..register_study import (
    open_controls,
    extended,
    corpus,
    stats,
    listener,
    listener_fit,
    oracle,
    pulse_form,
)
from . import (
    study as st,
    mixture as m,
    paired,
    facets as fc,
    factorial as fa,
    readings as rr,
)

NAME = "carve"
ORIGINS = ("c0", "plan")
MAIN = ("vowel", "vowel_step", "color", "detail_gap", "motion_gap")
EXTRA = (
    "level",
    "speed",
    "joint",
    "corr",
    "loud",
    "thickness",
    "thickness_step",
    "chest",
    "spread_gap",
    "bass_gap",
    "color_gap",
    "pitch_gap",
    "alt_color",
)
ARMS = (*fc.ARMS, "flip")


def tag(record=False):
    return st.lock(
        NAME,
        (
            "carve",
            "facets",
            "checks",
            "structure",
            "paired",
            "landmarks",
            "mixture",
            "factorial",
            "performance",
            "readings",
        ),
        record,
        (listener_fit.INDEX, st.DOCS / "skeleton.json"),
    )


def inverse(x, n):
    if np.any(np.diff(x) < 0):
        raise ValueError("Nonmonotone map")
    where, idx, freq = np.unique(x, return_index=True, return_counts=True)
    return np.interp(np.arange(n), where, idx + 0.5 * (freq - 1))


@dataclass(frozen=True)
class Pair:
    reference: object
    words: list
    ref_span: np.ndarray
    text_span: np.ndarray
    transfer: dict
    path: object


def build(r):
    if r not in st.panel() or r["part"] not in ("enroll", "probe"):
        raise ValueError("Not an open short prompt")
    info = st.utterance(r)
    a = m.setup(*info)
    z = paired.pair(r, a, info[0])
    ref = open_controls.load(r) if r["part"] == "probe" else extended.labels(r)
    src = prepare(ref, r["seed"])
    spans = (
        np.rint(np.interp(a.stage.t - 0.5, np.arange(len(a.want)), z.primary) + 0.5)
        .astype(int)
        .clip(0, z.count)
    )
    maps = dict(
        c0=fc.design(src, a.plan, inverse(z.primary, z.count)),
        plan=fc.design(a.plan, src, z.primary),
    )
    return Pair(src, a.words, spans, a.stage.t, maps, z)


def speech(ctrl, key, origin):
    if origin not in ORIGINS:
        raise ValueError("Unknown clock")
    return pulse_form.render(
        pulse_form.build(ctrl.version(key), "bands" if origin == "plan" else "base")
    )


def timbre(y):
    d = listener.read(y)
    return listener.vector(d, listener.select(d))


def distance(want, y):
    actual = timbre(y)
    out = {}
    for key, meter in listener_fit.load().items():
        shift = actual[key] - want[key]
        out[key + "_gap"] = float(
            np.sqrt(max(0.0, shift @ meter.precision @ shift / meter.scale))
        )
    return out


@dataclass(frozen=True)
class Target:
    ref: object
    shape: np.ndarray
    alt: np.ndarray
    vector: dict


def target(mic, pair, origin):
    z = pair.path
    ref = rr.observe(mic, pair.words, pair.ref_span, z.count, True)
    value = np.column_stack(oracle.analysis(mic, z.count, True))
    if origin == "plan":
        main = paired.sample(value, z.primary[::2] * 0.5)
        alt = paired.sample(value, z.alt[::2] * 0.5)
    else:
        main = alt = value
    return Target(ref, main, alt, timbre(mic))


def scores(ref, y, w, t, n):
    obs = rr.observe(y, w, t, n)
    val = np.column_stack(oracle.analysis(y, n))
    return {
        **rr.compare(ref.ref, obs),
        **paired.spectrum(ref.shape, val),
        "alt_color": paired.spectrum(ref.alt, val)["color"],
        **distance(ref.vector, y),
    }


def compare(r):
    pair = build(r)
    mic = corpus.reference(r)
    pcm = {}
    table = {}
    mass = {}
    for origin in ORIGINS:
        ctrl = pair.transfer[origin]
        ref = target(mic, pair, origin)
        sums = (ctrl.blocks**2 * ctrl.support[None, :, None]).sum((1, 2))
        mass[origin] = {k: float(v) for k, v in zip(fc.BLOCKS, sums / sums.sum())}
        for key in ARMS:
            name = origin + key
            y = speech(ctrl, key, origin)
            pcm[name] = [pcm_hash(y)]
            if key == "0000" and pcm[name][0] != fa.anchors()[r["uid"]][origin][0]:
                raise ValueError("Inconsistent old baseline " + name)
            t = pair.text_span if origin == "plan" else pair.ref_span
            table[name] = scores(ref, y, pair.words, t, len(ctrl.want))
    return dict(pcm=pcm, scores=table, mass=mass)


def summary(rows):
    out = stats.describe(rows, ())
    effects = {}
    budgets = {}
    total = len(MAIN) * len(ORIGINS) * 6
    for origin in ORIGINS:
        budgets[origin] = {
            k: float(np.mean([r["mass"][origin][k] for r in rows])) for k in fc.BLOCKS
        }
        effects[origin] = {}
        for name in (*MAIN, *EXTRA):
            x = {k: np.array([r["scores"][origin + k][name] for r in rows]) for k in ARMS}
            flip = x.pop("flip")
            split = fa.split(x)
            diffs = {k: split[old] for k, old in zip(fc.BLOCKS, m.KEYS)}
            diffs["all"] = split["total"]
            diffs["vs_flip"] = x["1111"] - flip
            effects[origin][name] = {
                k: st.paired(rows, v, total if name in MAIN else 1) for k, v in diffs.items()
            }
    return {**out, "effects": effects, "mass": budgets, "main": MAIN}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        lines = [r for r in st.panel() if r["part"] in ("enroll", "probe")]
        out = st.run(NAME, t, compare, summary, a.workers, a.task == "report", lines)
        print(out["probe"]["mass"])
        for origin, b in out["probe"]["effects"].items():
            for key in MAIN:
                print(origin, key, *[round(f["mean"], 4) for f in b[key].values()])
