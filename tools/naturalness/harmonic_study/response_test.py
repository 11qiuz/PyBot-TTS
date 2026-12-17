"""W52c. Does an average correction transfer from a matched C0 to independent text?"""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..register_study import inspection, corpus, pulse_form, listener_fit, stats
from . import (
    study as st,
    calibration as cal,
    carve,
    examples as ex,
    flow,
    mixture as m,
    checks,
    factorial as fa,
)

NAME = "response_test"
AUDIT = ("color", "low_color", "vowel", "chest", "thickness", "err_entire", "detail_gap")
PAIRS = (
    ("c0fix", "c0base"),
    ("c0fix", "c0hp"),
    ("c0bass", "c0base"),
    ("textfix", "textbase"),
    ("textbass", "textbase"),
    ("textboth", "textaverage"),
    ("textboth", "textbase"),
    ("textobserved", "textbase"),
    ("textheal", "textmoving"),
)
PRIMARY = tuple((a, b, k) for a, b in PAIRS for k in AUDIT)


def tag(record=False):
    return st.lock(
        NAME,
        (
            "response_test",
            "response_fit",
            "calibration",
            "flow",
            "facets",
            "carve",
            "readings",
            "performance",
            "gesture",
            "paired",
            "checks",
            "examples",
            "landmarks",
            "mixture",
            "structure",
            "factorial",
        ),
        record,
        (
            cal.FILE,
            flow.WEIGHTS,
            listener_fit.INDEX,
            st.DOCS / "flow_test.json",
            st.DOCS / "response_fit.json",
        ),
    )


def all_scores(ref, y, w, t, n, baseline):
    scores = carve.scores(ref, y, w, t, n)
    for key, val in inspection.broad(y).items():
        scores[key] = val
        scores["err_" + key] = abs(val - baseline[key])
        scores["bias_" + key] = val - baseline[key]
    return scores


def compare(r):
    if r["part"] not in ("enroll", "probe"):
        raise ValueError("Not an open case")
    probe = r["part"] == "probe"
    model = (
        cal.load()
        if probe
        else {k[5:]: v for k, v in cal.load().items() if k.startswith("more_")}
    )
    a = m.setup(*st.utterance(r))
    d = flow.design(a)
    text = {k: ex.render(cal.text(a, k, model, d)) for k in cal.TEXT}
    pcm = {"text" + k: [pcm_hash(y)] for k, y in text.items()}
    if probe:
        prior = read(st.DOCS / "flow_test.json")["pcm"][r["uid"]]
        for k, old in (("base", "plan"), ("average", "average"), ("moving", "moving")):
            if pcm["text" + k] != prior[old]:
                raise ValueError("Old speech differs")
    # Only now load the individual matching analysis and measurements.
    p = carve.build(r)
    c0 = {
        k: pulse_form.render(pulse_form.build(cal.same(p.reference, k, model), "base"))
        for k in cal.C0
    }
    pcm.update({"c0" + k: [pcm_hash(y)] for k, y in c0.items()})
    if pcm["c0base"][0] != fa.anchors()[r["uid"]]["c0"][0]:
        raise ValueError("Unexpected C0")
    mic = corpus.reference(r)
    target = inspection.broad(mic)
    rt = carve.target(mic, p, "plan")
    rc = carve.target(mic, p, "c0")
    scores = {
        "text" + k: all_scores(rt, y, a.words, a.stage.t, len(a.want), target)
        for k, y in text.items()
    }
    scores.update(
        {
            "c0" + k: all_scores(rc, y, a.words, p.ref_span, p.path.count, target)
            for k, y in c0.items()
        }
    )
    tian = (
        {k: checks.tian(y, a.words, a.stage.t) for k, y in text.items()}
        if r["uid"] == "welt_probe_02"
        else {}
    )
    if len({tuple(row) for row in scores.values()}) != 1:
        raise ValueError("Different measurement fields")
    return dict(scores=scores, pcm=pcm, tian=tian, baseline=target)


def summary(rows):
    other = tuple(
        (a, b, k)
        for a, b in (
            *PAIRS,
            ("c0fix", "c0opposite"),
            ("c0high", "c0base"),
            ("c0rest", "c0base"),
            ("texthigh", "textbase"),
            ("textrest", "textbase"),
            ("textspeak", "textmoving"),
            ("textheal", "textbase"),
        )
        for k in rows[0]["scores"]["c0base"]
        if k != "count" and (a, b, k) not in PRIMARY
    )
    return {
        **stats.describe(rows, PRIMARY, other),
        "tian": {r["uid"]: r["tian"] for r in rows if r["tian"]},
        "baseline": {
            k: float(np.mean([r["baseline"][k] for r in rows])) for k in rows[0]["baseline"]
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
        lines = [r for r in st.panel() if r["part"] in ("enroll", "probe")]
        out = st.run(NAME, t, compare, summary, a.workers, a.task == "report", lines)
        print(*AUDIT)
        for key, z in out["probe"]["means"].items():
            print(key, *[round(z[k], 4) for k in AUDIT])
