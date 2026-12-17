"""W47c. Measure conditional registers on open material, without a target at synthesis."""

from __future__ import annotations
from dataclasses import replace
import argparse
import numpy as np
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read
from ..register_study import stats, corpus, aspirate
from . import (
    study as st,
    mixture as m,
    performance as pf,
    readings as rr,
    checks,
    gesture as gs,
    chain,
    actuation as ac,
    examples as ex,
    predict,
)

NAME = "recite"
ARMS = ("plan", *chain.MODES, "pitch", "clock", "sound", "strong", "layer", "release")
MAIN = ("pitch", "rise", "spacing", "corr", "vowel", "vowel_step", "loud", "tail")
PAIRS = (
    ("regress", "plan"),
    ("mode", "plan"),
    ("mode", "regress"),
    ("mode", "independent"),
    ("mode", "rotated"),
    ("draw", "decoupled"),
    ("layer", "mode"),
)
PRIMARY = tuple((a, b, k) for a, b in PAIRS for k in MAIN)


def tag(record=False):
    return st.lock(
        NAME,
        (
            "recite",
            "actuation",
            "performance",
            "readings",
            "checks",
            "gesture",
            "mixture",
            "landmarks",
            "chain",
            "examples",
            "predict",
            "features",
            "structure",
            "recover",
            "tempo",
            "cross",
            "paired",
            "factorial",
            "persistence",
        ),
        record,
        (
            chain.WEIGHTS,
            st.DOCS / "chain_fit.json",
            st.DOCS / "skeleton.json",
            st.DOCS / "directions.npz",
        ),
    )


def release(item, w, key="soft"):
    """Use the W40 adjustment only on complete, wholly unvoiced /t/ gates."""
    src, t, pos = item.src, item.spans, item.pos
    for i, word in enumerate(w):
        if word["onset"] != "t":
            continue
        site = aspirate.locate(src, w, t, i)
        if site is None or t[i, 0] > site.rise:
            continue
        cue = aspirate.proposal(site, key)
        left, right = aspirate.positions(site, cue)
        pos = aspirate.sample(
            pos, np.r_[np.arange(site.first), left, right, np.arange(site.last, len(pos))]
        )
        src, t = aspirate.apply(src, t, site, cue)
    if len(pos) != len(src.control.voiced) or np.any(np.diff(pos) < 0.0):
        raise ValueError("Invalid gesture clock")
    return pf.Reading(src, t, pos)


def decode(a, mode="mode", inputs=None):
    if mode == "plan":
        return pf.time(a.plan, a.stage.t)
    if mode not in ARMS:
        raise ValueError("Invalid realization")
    q = gs.inputs(a) if inputs is None else inputs
    adjustment = chain.infer(q, mode if mode in chain.MODES else "mode", seed=a.plan.seed)
    gains = ac.STRONG if mode == "strong" else ac.NORMAL
    if mode == "pitch":
        gains = replace(gains, duration=0.0, level=0.0, air=0.0, body=0.0)
    if mode == "clock":
        gains = replace(gains, pitch=0.0, level=0.0, air=0.0, body=0.0)
    if mode == "sound":
        gains = replace(gains, pitch=0.0, duration=0.0)
    src = predict.from_text_stage(a, "mix") if mode == "layer" else a.plan
    out = ac.execute(a, adjustment, gains, src)
    return release(out, a.words) if mode == "release" else out


def final_word(y, item):
    n = len(item.src.control.voiced)
    a, mid, b = item.spans[-1]
    p = checks.power(y, n)
    level = 10.0 * np.log10(p[max(0, min(mid, n - 1)) : max(mid + 1, b)].sum(1).clip(1.0e-16))
    return dict(
        letter_ms=int(5 * (b - a)),
        rime_ms=int(5 * (b - mid)),
        peak=float(np.max(level)),
        median=float(np.median(level)),
        voiced=int(np.sum(item.src.control.voiced[mid:b])),
    )


def compare(r):
    if r["part"] != "probe":
        raise ValueError("Open probes only")
    info = st.utterance(r)
    a = m.setup(*info)
    q = gs.inputs(a)
    ys = {}
    positions = {}
    pcm = {}
    tian = {}
    final = {}
    for mode in ARMS:
        item = decode(a, mode, q)
        y = ex.render(item.src)
        ys[mode] = y
        positions[mode] = (item.spans, len(item.src.control.voiced))
        pcm[mode] = [pcm_hash(y)]
        final[mode] = final_word(y, item)
        if r["uid"] == "welt_probe_02":
            tian[mode] = checks.tian(y, a.words, item.spans)
    if pcm["plan"] != read(st.DOCS / "skeleton.json")["pcm"][r["uid"]]["0000"]:
        raise ValueError("Different historical speech")
    from . import paired

    z = paired.pair(r, a, info[0], secondary=False)
    t = (
        np.rint(np.interp(a.stage.t - 0.5, np.arange(len(a.want)), z.primary) + 0.5)
        .astype(int)
        .clip(0, z.count)
    )
    ref = rr.observe(corpus.reference(r), a.words, t, z.count, True)
    scores = {}
    for mode, y in ys.items():
        spans, n = positions[mode]
        obs = rr.observe(y, a.words, spans, n)
        scores[mode] = {
            **rr.compare(ref, obs),
            "frames": n,
            "span_error": float(
                abs(np.std(obs.pitch[ref.reliable]) - np.std(ref.pitch[ref.reliable]))
            ),
        }
    return dict(scores=scores, pcm=pcm, tian=tian, final=final)


def summary(rows):
    other = tuple(
        (a, b, k)
        for a, b in (
            *PAIRS,
            ("release", "mode"),
            ("layer", "plan"),
            ("strong", "plan"),
            ("independent", "plan"),
            ("draw", "plan"),
        )
        for k in rows[0]["scores"]["plan"]
        if (a, b, k) not in PRIMARY and k != "count"
    )
    return {
        **stats.describe(rows, PRIMARY, other),
        "tian": {r["uid"]: r["tian"] for r in rows if r["tian"]},
        "ends": {r["uid"]: r["final"] for r in rows},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        lines = [r for r in st.panel() if r["part"] == "probe"]
        out = st.run(NAME, t, compare, summary, a.workers, a.task == "report", lines)
        print(*MAIN)
        for arm, z in out["probe"]["means"].items():
            print(arm, *[round(z[k], 4) for k in MAIN])
