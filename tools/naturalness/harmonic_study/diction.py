"""W49. Test the combined text-only voice and matched-duration readings."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..register_study import stats, pressure
from . import (
    study as st,
    mixture as m,
    reading_style as rs,
    recite,
    readings as rr,
    examples as ex,
    checks,
    chain,
    evidence as ev,
)

NAME = "diction"
ARM = rs.ARMS
PROTECT = ("pitch", "rise", "corr", "lost", "vowel", "vowel_step", "loud", "tail")
TIME = ("spacing", "interval", "length", "rise", "lost", "tail")
PRIMARY = tuple(
    (a, b, k)
    for a, b, keys in (
        ("clear", "pitch", ("ac_lost", "cm_lost", "ac_drop", "cm_drop", "corr", "lost")),
        ("firm", "clear", ("ac_lost", "cm_lost", "ac_drop", "cm_drop", "corr", "lost")),
        ("hint", "clear", PROTECT),
        ("diction", "plan", PROTECT),
        ("broad", "constant", TIME),
        ("broad", "rotate", TIME),
    )
    for k in keys
)


def tag(record=False):
    return st.lock(
        NAME,
        (
            "diction",
            "reading_style",
            "recite",
            "evidence",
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
            st.DOCS / "directions.npz",
            st.DOCS / "recite.json",
            st.DOCS / "evidence.json",
        ),
    )


def compare(r):
    info = st.utterance(r)
    a = m.setup(*info)
    index = np.flatnonzero(pressure.active(a.plan.control))[::2]
    scores, pcm, heard, finals, stops = {}, {}, {}, {}, {}
    for key in ARM:
        item = rs.read(a, key)
        y = ex.render(item.src)
        scores[key] = dict(frames=len(item.pos), **ev.evaluate(y, item, index))
        heard[key] = rr.observe(y, a.words, item.spans, len(item.pos))
        finals[key] = recite.final_word(y, item)
        if r["uid"] == "welt_probe_02":
            stops[key] = checks.tian(y, a.words, item.spans)
        pcm[key] = [pcm_hash(y)]
    if len({scores[k]["frames"] for k in ("constant", "rotate", "broad")}) != 1:
        raise ValueError("Mismatched length")
    if pcm["pitch"] != read(st.DOCS / "evidence.json")["pcm"][r["uid"]]["000"]:
        raise ValueError("Pitch reference drift")
    if (
        r["part"] == "probe"
        and pcm["plan"] != read(st.DOCS / "recite.json")["pcm"][r["uid"]]["plan"]
    ):
        raise ValueError("Historical plan changed")
    ref = ev.reference(r, a, info[0])
    for k in ARM:
        scores[k].update(rr.compare(ref, heard[k]))
    return dict(scores=scores, pcm=pcm, final=finals, tian=stops)


def summary(rows):
    other = tuple(
        (a, b, k)
        for a, b in (
            ("pitch", "plan"),
            ("clear", "pitch"),
            ("firm", "clear"),
            ("hint", "clear"),
            ("diction", "hint"),
            ("diction", "plan"),
            ("broad", "plan"),
            ("broad", "diction"),
            ("broad", "constant"),
            ("broad", "rotate"),
            ("slow", "broad"),
        )
        for k in rows[0]["scores"]["plan"]
        if (a, b, k) not in PRIMARY and k not in ("sites", "count")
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
        out = st.run(NAME, t, compare, summary, a.workers, a.task == "report")
        for arm, z in out["probe"]["means"].items():
            print(arm, *[round(z[k], 4) for k in (*PROTECT, "spacing", "ac_lost", "cm_lost")])
