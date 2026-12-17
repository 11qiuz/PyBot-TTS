"""W52a. Follow a static correction through the continuous model, the renderer and the microphone."""

from __future__ import annotations
import argparse
import numpy as np
from scipy.fft import rfft
from ..c0_dynamics.control import HOP
from ..c0_dynamics.excitation import prepare
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..register_study import extended, open_controls, oracle, corpus, pulse_form, stats, pressure
from . import (
    study as st,
    mixture as m,
    facets as fc,
    paired,
    flow as fl,
    examples as ex,
    factorial as fa,
)

NAME = "bias_audit"
SCALES = ("estimate", "analytic", "c0", "mic", "wide", "bankc0", "bankmic", "bankactive")
KEYS = ("cost", "match", "size", "gain")


def tag(record=False):
    return st.lock(
        NAME,
        (
            "bias_audit",
            "flow",
            "facets",
            "gesture",
            "performance",
            "paired",
            "mixture",
            "landmarks",
            "checks",
            "examples",
            "factorial",
        ),
        record,
        (fl.WEIGHTS, st.DOCS / "flow_test.json", st.DOCS / "flow_data.json"),
    )


def response(y, n, real=False, wide=False):
    centers = np.arange(0, n, 2) * HOP + (0 if real else HOP // 2)
    width = 1024 if wide else 720
    pad = np.pad(np.asarray(y, float), width // 2 + HOP)
    # Same 64 frequency windows and same floor as fc.shape(). Sample every 10 ms.
    p = (
        abs(
            rfft(
                pad[centers[:, None] + HOP + np.arange(width)] * np.hanning(width), n=1024, axis=1
            )
        )
        ** 2
    )
    db = pressure.db(p @ fc.SENSE)
    db = np.maximum(db, db.max(1, keepdims=True) - 58.0)
    return db - db.mean(1, keepdims=True)


def cost(goal, step, weight):
    if (
        goal.shape != step.shape
        or len(goal) != len(weight)
        or np.min(weight) < 0
        or weight.sum() <= 1e-10
    ):
        raise ValueError("Incommensurate speech measurements")

    def dot(a, b):
        return float(np.average((a * b).mean(1), weights=weight))

    size = dot(step, step)
    match = dot(goal, step)
    a, b = dot(goal, goal), dot(goal - step, goal - step)
    if not np.isclose(b - a, size - 2.0 * match, atol=1e-9):
        raise ValueError("Nonclosing bias budget")
    return dict(
        cost=b - a,
        match=match,
        size=size,
        gain=float(np.sqrt(a) - np.sqrt(b)),
        before=float(np.sqrt(a)),
        after=float(np.sqrt(b)),
        aligned=float(match / np.sqrt(max(a * size, 1e-22))),
    )


def collect(r):
    info = st.utterance(r)
    a = m.setup(*info)
    q = fl.voice(a, "average")
    y0 = ex.render(a.plan)
    y1 = ex.render(q)
    pcm = dict(before=[pcm_hash(y0)], after=[pcm_hash(y1)])
    nr = len(a.want)
    probe = r["part"] == "probe"
    if probe and pcm["after"] != read(st.DOCS / "flow_test.json")["pcm"][r["uid"]]["average"]:
        raise ValueError("Unmatched correction")
    # From here onward all measurements are diagnostic. The same-time command
    # and matched C0 render are never inputs to the ordinary test utterance.
    ref = open_controls.load(r) if probe else extended.labels(r)
    s = prepare(ref, r["seed"])
    y2 = pulse_form.render(pulse_form.build(s, "base"))
    pcm["c0"] = [pcm_hash(y2)]
    if any(
        pcm[k][0] != fa.anchors()[r["uid"]][name][0]
        for k, name in (("before", "plan"), ("c0", "c0"))
    ):
        raise ValueError("Historical starting point changed")
    mic = corpus.reference(r)
    align = paired.pair(r, a, info[0], secondary=False)
    ctrl = fc.design(a.plan, s, align.primary)
    mean = fl.load()["mean"]
    angle = fc.shape(a.plan)
    delta = paired.sample(fc.shape(s), align.primary) - angle
    est = ctrl.blocks[0, 0][None, :]
    scores = {}
    scores["estimate"] = cost(est, mean[None, :], np.ones(1))
    scores["analytic"] = cost(delta, fc.shape(q) - angle, ctrl.support)
    pos = align.primary[::2] / 2.0
    w = ctrl.support[::2]

    def mapped(z):
        return paired.sample(z, pos)

    means = dict(command=est[0].tolist())
    for wide in (False, True):
        raw = response(y0, nr, wide=wide)
        diff = response(y1, nr, wide=wide) - raw
        target = mapped(response(mic, align.count, True, wide)) - raw
        if wide:
            scores["wide"] = cost(target, diff, w)
            continue
        theory = mapped(response(y2, align.count)) - raw
        scores["c0"] = cost(theory, diff, w)
        scores["mic"] = cost(target, diff, w)
        means.update(
            rendered=fl.average(theory, w).tolist(),
            recorded=fl.average(target, w).tolist(),
            system=fl.average(target - theory, w).tolist(),
            applied=fl.average(diff, w).tolist(),
        )
    raw = oracle.analysis(y0, nr)[1]
    diff = oracle.analysis(y1, nr)[1] - raw
    lev, target = oracle.analysis(mic, align.count, True)
    scores["bankc0"] = cost(mapped(oracle.analysis(y2, align.count)[1]) - raw, diff, w)
    scores["bankmic"] = cost(mapped(target) - raw, diff, w)
    scores["bankactive"] = cost(mapped(target) - raw, diff, (mapped(lev) > -32.0).astype(float))
    if probe:
        old = read(st.CACHE / "flow_test" / (r["uid"] + ".json"))["scores"]
        if not np.isclose(
            old["plan"]["color"] - old["average"]["color"],
            scores["bankactive"]["gain"],
            atol=1e-10,
        ):
            raise ValueError("Original 32-band gap not reproduced")
    if set(scores) != set(SCALES):
        raise ValueError("Missing observation")
    return dict(scores=scores, pcm=pcm, mean=means)


def summary(rows):
    out = stats.describe(rows, ())
    size = len(SCALES) + 2
    contrasts = {
        key: st.paired(rows, [r["scores"][key]["cost"] for r in rows], size) for key in SCALES
    }
    for k, old in (("mic", "c0"), ("bankmic", "bankc0")):
        contrasts[k + "_minus_" + old] = st.paired(
            rows, [r["scores"][k]["cost"] - r["scores"][old]["cost"] for r in rows], size
        )
    return {
        **out,
        "changes": contrasts,
        "offsets": {
            k: np.mean([r["mean"][k] for r in rows], axis=0).tolist() for k in rows[0]["mean"]
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        out = st.run(NAME, t, collect, summary, a.workers, a.task == "report")
        print(*KEYS)
        for group, z in out.items():
            for key, b in z["means"].items():
                print(group, key, *[round(b[k], 5) for k in KEYS])
