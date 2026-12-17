"""W51c. Pure estimates of the three movements and of the mean, scored only after rendering."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..register_study import corpus, stats, listener_fit
from . import study as st, mixture as m, flow as fl, carve, examples as ex, predict

NAME = "flow_test"
ARMS = (*fl.ARMS, "path")
MAIN = ("color", "vowel", "vowel_step", "detail_gap", "motion_gap", "thickness_spread")
PAIRS = (
    ("average", "plan"),
    ("average", "opposite"),
    ("oriented", "plan"),
    ("oriented", "average"),
    ("oriented", "linear"),
    ("oriented", "even"),
    ("oriented", "mirror"),
    ("oriented", "path"),
)
PRIMARY = tuple((a, b, k) for a, b in PAIRS for k in MAIN)


def tag(record=False):
    return st.lock(
        NAME,
        (
            "flow_test",
            "flow",
            "facets",
            "carve",
            "readings",
            "performance",
            "gesture",
            "paired",
            "checks",
            "examples",
            "predict",
            "features",
            "landmarks",
            "mixture",
            "structure",
            "recover",
            "tempo",
            "cross",
            "factorial",
            "persistence",
        ),
        record,
        (
            fl.WEIGHTS,
            listener_fit.INDEX,
            st.DOCS / "directions.npz",
            st.DOCS / "flow_fit.json",
            st.DOCS / "carve.json",
            st.DOCS / "predict.json",
        ),
    )


def generate(a, key, features=None):
    src = (
        predict.from_text_stage(a, "path")
        if key == "path"
        else fl.voice(a, key, features=features)
    )
    return ex.render(src)


def compare(r):
    if r["part"] != "probe" or r["uid"] in read(st.DOCS / "flow_fit.json")["rows"]:
        raise ValueError("Open comparison only")
    a = m.setup(*st.utterance(r))
    d = fl.design(a)
    waves = {k: generate(a, k, d) for k in ARMS}
    pcm = {k: [pcm_hash(y)] for k, y in waves.items()}
    anchors = read(st.DOCS / "predict.json")["pcm"][r["uid"]]
    if any(pcm[k] != anchors[k] for k in ("plan", "path")):
        raise ValueError("Inconsistent historical baselines")
    # Only the measuring side uses same-text data.
    pair = carve.build(r)
    ref = carve.target(corpus.reference(r), pair, "plan")
    scores = {k: carve.scores(ref, y, a.words, a.stage.t, len(a.want)) for k, y in waves.items()}
    avg = pair.transfer["plan"].blocks[0, 0]
    learned = fl.load()["mean"]
    return dict(
        scores=scores,
        pcm=pcm,
        bias=dict(
            rms=float(np.sqrt(np.mean(avg**2))),
            residual=float(np.sqrt(np.mean((avg - learned) ** 2))),
            cosine=float(learned @ avg / (np.linalg.norm(learned) * np.linalg.norm(avg))),
        ),
    )


def summary(rows):
    extra = tuple(
        (a, b, k)
        for a, b in (
            *PAIRS,
            ("even", "average"),
            ("linear", "even"),
            ("phone", "average"),
            ("tilt", "average"),
            ("core", "average"),
            ("vivid", "oriented"),
            ("moving", "plan"),
        )
        for k in rows[0]["scores"]["plan"]
        if k != "count" and (a, b, k) not in PRIMARY
    )
    return {**stats.describe(rows, PRIMARY, extra), "bias": {r["uid"]: r["bias"] for r in rows}}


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
        for key, z in out["probe"]["means"].items():
            print(key, *[round(z[k], 5) for k in MAIN])
