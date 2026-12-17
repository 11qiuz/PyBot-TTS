"""W53a. Trace the level of the first harmonic relative to the second, in decibels."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import DB, HOP
from ..c0_dynamics.corpus import read
from ..c0_dynamics.excitation import prepare
from ..c0_dynamics.public import pcm_hash
from ..register_study import alignment, open_controls, corpus, meter, stats, pulse_form
from . import study as st, peaks, pulse

NAME = "audit"
STEPS = (
    "measured",
    "node",
    "interpolated",
    "repitched",
    "polished",
    "split",
    "shaped",
    "stationary",
    "filtered",
    "output",
)


def tag(record=False):
    return st.lock(NAME, ("peaks", "pulse", "audit"), record)


def compare(r):
    base = open_controls.load(r)
    src = prepare(base, r["seed"])
    c = src.control
    t, f = alignment.select(c)
    index = t // HOP
    if base.f0_hz[index].min() <= 2 * peaks.STEP:
        raise ValueError("Peak spacing too small")
    p = peaks.recover(base.log_env[index], base.f0_hz[index], 10)
    closed = peaks.formula(p, base.log_env[index, 0] / DB)
    mismatch = p.left - p.right
    error = p.log_read[:, :-1] - p.exact[:, :-1] - closed
    if np.max(abs(error)) > 1.0e-7:
        raise ValueError("Broken interpolation identity")
    hz = f[:, None] * np.arange(1, 3)

    def pick(z):
        return np.log(peaks.linear_sample(z[index], hz / peaks.STEP)) / DB

    y = pulse_form.render(pulse_form.build(src, "base"))
    h = pcm_hash(y)
    if [h] != read(st.hs.DOCS / "pitch_transfer.json")["pcm"][r["uid"]]["base"]:
        raise ValueError("Different voice")
    mic = corpus.reference(r)

    def read_pair(y, pos):
        return meter.harmonics(meter.spectrum(y, pos), f, n=2)

    data = dict(
        measured=read_pair(mic, t - HOP // 2),
        node=p.exact[:, :2],
        interpolated=p.linear_read[:, :2],
        repitched=pick(np.exp(base.log_env)),
        polished=pick(np.exp(c.log_env)),
        split=pick(src.magnitude_h),
        **pulse.measure(src, index),
        output=read_pair(y, t),
    )
    if tuple(data) != STEPS:
        raise ValueError("Unknown stage")
    base_pair = data["measured"][:, 0] - data["measured"][:, 1]
    prev = base_pair
    scores = {}
    for k, z in data.items():
        x = z[:, 0] - z[:, 1]
        d = x - base_pair
        gap = x - prev
        scores[k] = dict(
            ratio=float(np.mean(x)),
            bias=float(np.mean(d)),
            absolute=float(np.mean(abs(d))),
            increment=float(np.mean(gap)),
            magnitude=float(np.mean(abs(gap))),
            spread=float(np.std(gap)),
            sites=len(index),
        )
        prev = x
    if not np.isclose(
        sum(v["increment"] for v in scores.values()), scores["output"]["bias"], atol=1e-10
    ):
        raise ValueError("Inexact decomposition")
    grid = p.linear_read - p.exact
    z = dict(
        continuous_max=float(abs(mismatch).max()),
        formula_max=float(abs(error).max()),
        linear_h1=float(grid[:, 0].mean()),
        linear_h2=float(grid[:, 1].mean()),
        log_h1=float(closed[:, 0].mean()),
        log_h2=float(closed[:, 1].mean()),
        pitch=float(np.mean(f)),
    )
    return dict(scores=scores, grid=z, pcm=dict(base=[h]))


def summary(rows):
    out = stats.describe(rows, ())
    parts = {
        k: st.paired(rows, [r["scores"][k]["increment"] for r in rows], len(STEPS))
        for k in STEPS[1:]
    }
    parts["all"] = st.paired(rows, [r["scores"]["output"]["bias"] for r in rows], len(STEPS))
    grid = {
        k: float((np.max if k.endswith("max") else np.mean)([r["grid"][k] for r in rows]))
        for k in rows[0]["grid"]
    }
    return {**out, "grid": grid, "effects": parts}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        out = st.run(NAME, t, compare, summary, a.workers, a.task == "report")
        print(*STEPS[1:], "total")
        for k, v in out.items():
            print(k, *[round(d["mean"], 4) for d in v["effects"].values()])
            print(v["grid"])
