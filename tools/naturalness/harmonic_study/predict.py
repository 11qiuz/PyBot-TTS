"""W45c. Fully text-generated speech with a frozen non-neural landmark model."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..register_study import stats, ridges as rd
from . import study as st, mixture as m, features as ft, landmarks as lm, cross, factorial as fa

NAME = "predict"
ARMS = (
    "plan",
    "phone",
    "acoustic",
    "joint",
    "context",
    "path",
    "smooth",
    "back",
    "flip",
    "shape",
    "volume",
    "bold",
    "mix",
)
MAIN = ("joint", "alt_joint", "vowel", "vowel_step", "speed")
PAIRS = (
    ("path", "plan"),
    ("path", "phone"),
    ("path", "acoustic"),
    ("path", "context"),
    ("path", "smooth"),
    ("path", "back"),
    ("path", "flip"),
    ("path", "shape"),
    ("path", "volume"),
)
PRIMARY = tuple((a, b, k) for a, b in PAIRS for k in MAIN)


def tag(record=False):
    return st.lock(
        NAME,
        (
            "features",
            "landmarks",
            "mixture",
            "checks",
            "factorial",
            "persistence",
            "recover",
            "structure",
            "tempo",
            "cross",
            "paired",
            "predict",
        ),
        record,
        (
            ft.WEIGHTS,
            st.DOCS / "directions.json",
            st.DOCS / "directions-lock.json",
            st.DOCS / "hint.json",
        ),
    )


def from_text_stage(a, which="path"):
    """Pure rendering branch. No reference, query ID, alignment or stored target required."""
    if which not in ARMS:
        raise ValueError("Unknown direction")
    if which == "plan":
        return a.plan
    mode = "path" if which in ("mix", "flip", "volume", "shape", "bold") else which
    g, y = ft.predict(a, mode)
    if which == "flip":
        y = lm.reverse(g, y)
    src = cross.create(a, "mix") if which == "mix" else a.plan
    amount = 1.60 if which == "bold" else 1.0
    return lm.apply(
        src,
        lm.expand(g, y),
        lm.support(a.plan, a.stage.t),
        volume=0.0 if which == "shape" else amount,
        color=0.0 if which == "volume" else amount,
    )


def generate(a, which="path"):
    return rd.pf.render(rd.pf.build(from_text_stage(a, which), "bands"))


def compare(r):
    if r["part"] != "probe" or r["uid"] in read(st.DOCS / "directions.json")["rows"]:
        raise ValueError("Not a new open line")
    info = st.utterance(r)
    a = m.setup(*info)
    # Finish all speech before any access to the corresponding recorded observations.
    ys = {k: generate(a, k) for k in ARMS}
    pcm = {k: [pcm_hash(y)] for k, y in ys.items()}
    if pcm["plan"][0] != fa.anchors()[r["uid"]]["plan"][0]:
        raise ValueError("Baseline mismatch")
    from . import paired, checks

    ref = paired.observed(r, info, a, paired.pair(r, a, info[0]))
    scores = {k: paired.evaluate(y, a, ref) for k, y in ys.items()}
    stop = (
        {k: checks.tian(y, a.words, a.stage.t) for k, y in ys.items()}
        if r["uid"] == "welt_probe_02"
        else {}
    )
    return dict(pcm=pcm, scores=scores, tian=stop)


def summary(rows):
    other = tuple(
        (a, b, k)
        for a, b in (
            *PAIRS,
            ("bold", "plan"),
            ("mix", "plan"),
            ("bold", "path"),
            ("mix", "path"),
            ("acoustic", "plan"),
            ("context", "plan"),
            ("joint", "plan"),
            ("phone", "plan"),
        )
        for k in rows[0]["scores"]["plan"]
        if (a, b, k) not in PRIMARY and k != "count"
    )
    return {
        **stats.describe(rows, PRIMARY, other),
        "tian": {r["uid"]: r["tian"] for r in rows if r["tian"]},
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
        result = st.run(NAME, t, compare, summary, a.workers, a.task == "report", lines)
        for key, z in result["probe"]["means"].items():
            print(key, *[round(z[k], 4) for k in (*MAIN, "level", "color", "thickness", "tail")])
