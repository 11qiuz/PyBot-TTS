"""W54. Cross the text and analysis phonation indicators, radius and power on two clocks."""

from __future__ import annotations
import numpy as np
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..register_study import stats, corpus
from ..harmonic_study import carve
from . import study as st, switch as sw, profile, welt

NAME = "switch_test"
MAIN = ("strength", "strength_step", "joint", "speed", "vowel")
PAIRS = (("disagree", "0000"), ("agree", "0000"), ("shared", "quiet"), ("0010", "0000"))
REPORT = (
    *MAIN,
    "color",
    "level",
    "alt_strength",
    "alt_joint",
    "loud",
    "pitch",
    "rise",
    "notch",
    "onset",
    "tail",
    "disagreement",
    "near_joint",
    "far_joint",
    "near_strength",
    "far_strength",
)


def tag(record=False):
    return st.lock(
        NAME,
        ("switch", "switch_test", "profile", "welt"),
        record,
        (*welt.inputs(welt.panel()), st.hs.DOCS / "carve.json"),
    )


def compare(r):
    pair = carve.build(r)
    old = read(st.hs.DOCS / "carve.json")["pcm"][r["uid"]]
    mic = corpus.reference(r)
    pcm, scores, flags = {}, {}, {}
    for origin in carve.ORIGINS:
        x = sw.paired_clock(pair, origin)
        ref = profile.target(mic, pair, origin)
        t = pair.text_span if origin == "plan" else pair.ref_span
        flags[origin] = dict(
            empty=x.empty,
            diff=float(x.diff.mean()),
            native=float(x.base.control.voiced.mean()),
            donor=float(x.v.mean()),
        )
        for k in (*sw.ARMS, *sw.AUX):
            y = x.render(k)
            label = origin + k
            pcm[label] = [pcm_hash(y)]
            if k == "0000" and pcm[label] != old[label]:
                raise ValueError("Changed anchor")
            scores[label] = profile.score(ref, y, pair.words, t, len(x.v), x.diff)
    return dict(pcm=pcm, scores=scores, flags=flags)


def summary(rows):
    out = stats.describe(rows, ())
    effects = {}
    flags = {}
    total = 2 * len(MAIN) * (len(sw.FACTORS) + 1 + len(PAIRS))
    for origin in carve.ORIGINS:
        flags[origin] = {
            k: float(np.mean([z["flags"][origin][k] for z in rows]))
            for k in rows[0]["flags"][origin]
        }
        effects[origin] = {}
        for name in REPORT:
            x = {
                k: np.array([r["scores"][origin + k][name] for r in rows])
                for k in (*sw.ARMS, *sw.AUX)
            }
            e = sw.split({k: x[k] for k in sw.ARMS})
            e.update({a + "-" + b: x[a] - x[b] for a, b in PAIRS})
            effects[origin][name] = {
                k: st.paired(
                    rows,
                    v,
                    total if name in MAIN and not k.startswith(("alone_", "last_")) else 1,
                )
                for k, v in e.items()
            }
    return {**out, "flags": flags, "effects": effects, "main": MAIN, "tests": total}


def show(out):
    print(*sw.FACTORS)
    for grp, val in out.items():
        for origin, vs in val["effects"].items():
            print(grp, origin, val["flags"][origin])
            for key in MAIN:
                print(key, *[round(vs[key][k]["mean"], 4) for k in sw.FACTORS])


if __name__ == "__main__":
    welt.program(NAME, tag, compare, summary, welt.panel(), show)
