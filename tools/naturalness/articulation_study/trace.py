"""W69d. Measure text-only ian/ie, including control words, through frozen real-speech meters."""

from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy.stats import rankdata
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..harmonic_study import examples as ex
from . import study as st, panel, clocks, meter, validation

NAME = "trace"
MODES = ("path", "pole", "motion")
CLOCK = st.DOCS / "clocks.json"
INDEX = st.DOCS / (NAME + ".json")
DEPS = ("clocks", "panel", "meter", NAME, "validation", "rimes")


@lru_cache(maxsize=1)
def data():
    d = read(validation.INDEX)
    if not all(d["passed"][k] for k in MODES):
        raise ValueError("Diagnostic did not transfer")
    return d


@lru_cache(maxsize=1)
def prior():
    return read(CLOCK)


def inputs():
    return (CLOCK, validation.INDEX, *clocks.inputs())


def tag(record=False):
    if data()["version"] != validation.tag() or prior()["version"] != clocks.tag():
        raise ValueError("Changed inputs")
    return st.lock(NAME, DEPS, record, inputs())


def report(y, span):
    def at(t):
        return {
            k: z
            for k, z in meter.score(meter.observe(y, t), data()["models"]).items()
            if k in MODES
        }

    a, m, b = map(int, span)
    return dict(score=at(span), crop=at((a, m, b - 2)), on=at((a, m + 2, b)), dt=5 * (b - m))


def test(sp, uid):
    a, b = clocks.read_plan(sp, uid)
    selected = [i for i, w in enumerate(a.words) if w["rime"] in ("ian", "ie")]
    out = []
    pcm = {}
    if selected:
        for label, h in prior()["pcm"][st.key(sp, uid)].items():
            t = clocks.version(a, label)
            y = ex.render(t.src)
            if pcm_hash(y) != h:
                raise ValueError("Changed version")
            pcm[label] = h
            for i in selected:
                w = a.words[i]
                out.append(
                    dict(
                        index=i,
                        letter=w["hanzi"],
                        lex=w["pinyin"],
                        rime=w["rime"],
                        head=w["head"],
                        tail=w["tail"],
                        version=label,
                        **report(y, t.spans[i]),
                    )
                )
    return dict(pcm=pcm, items=out)


def auc(v, w):
    return float(np.mean(rankdata(np.r_[v, w])[: len(v)]) - (len(v) + 1) / 2) / len(w)


def summary(rows):
    out = {}
    for sp in st.SP:
        x = [dict(uid=r["uid"], **z) for r in rows for z in r["items"] if r["sp"] == sp]
        groups = {
            "ian": [t for t in x if t["uid"] != clocks.ORIG and t["rime"] == "ian"],
            "ie": [t for t in x if t["uid"] != clocks.ORIG and t["rime"] == "ie"],
        }
        metrics = {}
        for k in MODES:
            v, w = [np.array([u["score"][k] for u in g]) for g in groups.values()]
            av = {"ian": float(v.mean()), "ie": float(w.mean())}
            err = {
                q: float(np.mean([t[q][k] - t["score"][k] for t in x])) for q in ("crop", "on")
            }
            metrics[k] = dict(
                means=av, auc=auc(v, w), difference=float(v.mean() - w.mean()), sensitivity=err
            )
        lookup = {t["uid"]: t for t in x if t["uid"].startswith("sky_")}
        panel = {
            p: {k: lookup[p]["score"][k] - lookup["sky_c"]["score"][k] for k in MODES}
            for p in ("sky_a", "sky_d", "sky_b")
        }
        out[sp] = dict(
            n={k: len(g) for k, g in groups.items()}, metrics=metrics, anchor=panel, items=x
        )
    return dict(groups=out)


def show(q):
    for sp, g in q["groups"].items():
        print(sp, g["n"], g["metrics"]["path"], g["anchor"])


if __name__ == "__main__":
    panel.main(NAME, tag, clocks.CASES, test, summary, show)
