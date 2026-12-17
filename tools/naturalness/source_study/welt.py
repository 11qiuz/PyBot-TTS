"""Common inputs and entry points for new open-panel Welt experiments."""

from __future__ import annotations
import argparse
from ..register_study import corpus, extended, open_controls, lingual, path_fit
from ..c0_dynamics.corpus import REPO
from . import study as st


def panel():
    return [r for r in st.hs.panel() if r["part"] in ("enroll", "probe")]


def inputs(rows, with_analysis=True):
    names = []
    for r in rows:
        if r not in st.hs.panel():
            raise ValueError("Not an open item")
        old = r["part"] != "more"
        names.extend((corpus.path(r), lingual.path(r) if old else extended.path(r, "plan")))
        if with_analysis:
            names.append(open_controls.path(r) if old else extended.path(r, "analysis"))
            if r["part"] != "probe":
                names.append(path_fit.path(r))
    for path in (corpus.DOCS, st.hs.DOCS):
        names.extend(sorted(path.glob("*.npz")))
    names.append(REPO / "tools/naturalness/c0_prediction/pitch_readout.py")
    return tuple(names)


def program(name, tag, compare, summary, lines, show):
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        out = st.run(name, t, compare, summary, a.workers, a.task == "report", lines)
        show(out)
