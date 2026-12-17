"""W49b. Full rerun after changing only the interpolation rule in the slower arms."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..register_study import pressure
from . import (
    diction,
    study as st,
    mixture as m,
    recite,
    readings as rr,
    examples as ex,
    checks,
    evidence as ev,
    energy_clock as ec,
)

NAME = "oratory"


def tag(record=False):
    diction.tag()
    return st.lock(
        NAME,
        ("energy_clock", "oratory", "reading_style", "diction"),
        record,
        (st.DOCS / "diction-lock.json",),
    )


def compare(r):
    info = st.utterance(r)
    a = m.setup(*info)
    index = np.flatnonzero(pressure.active(a.plan.control))[::2]
    scores, pcm, heard, finals, stops = {}, {}, {}, {}, {}
    for key in diction.ARM:
        item = ec.read(a, key)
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
    for k in diction.ARM:
        scores[k].update(rr.compare(ref, heard[k]))
    return dict(scores=scores, pcm=pcm, final=finals, tian=stops)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        out = st.run(NAME, t, compare, diction.summary, a.workers, a.task == "report")
        for arm, z in out["probe"]["means"].items():
            print(
                arm,
                *[round(z[k], 4) for k in (*diction.PROTECT, "spacing", "ac_lost", "cm_lost")],
            )
