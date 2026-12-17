"""W67d. Verify articulation, requested silences and threshold shoulders separately."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read
from ..source_study import local
from ..register_study import playlist
from . import study as st, player, strong as d

NAME = "strong_check"
INDEX = st.DOCS / (NAME + "-audio.json")
MODULES = (*d.MODULES, NAME)


def tag(record=False):
    d.tag()
    return st.lock(NAME, MODULES, record, (d.RECORD, local.SOURCE, st.DOCS / "strong-lock.json"))


def grid(doc):
    def offset(i):
        return sum(
            r["stop"] - r["start"] - r["old_stop"] + r["old_start"]
            for r in doc["rests"]
            if r["after"] <= i
        )

    t = tuple(
        tuple(w[k] - offset(i) for k in ("start", "rime", "end"))
        for i, w in enumerate(doc["units"])
    )
    return t, doc["frames"] - offset(len(t))


def run(check, live):
    expected = read(d.RECORD)["pcm"]
    readings = {}
    for sp in st.SP:
        engine = player.Actor(() if sp == "welt" else local.source(sp)) if live else None
        for group in d.SCENES.values():
            for v, u, k in group:
                if v == sp:
                    readings[v, u, k] = d.take(v, u, k, expected[st.key(v, u)][k], True, engine)
    output = []
    for name, group in d.SCENES.items():
        waves, docs = zip(*(readings[g] for g in group), strict=True)
        if (
            len({q["text"] for q in docs}) != 1
            or len({tuple((r["after"], r["requested"]) for r in q["rests"]) for q in docs}) != 1
            or any(r["stop"] - r["start"] != r["requested"] for q in docs for r in q["rests"])
        ):
            raise ValueError("Different script or pause")
        locked = len({g[:2] for g in group}) == 1
        if locked and len(set(map(grid, docs))) != 1:
            raise ValueError("Articulation changed")
        drift = [len(y) - len(waves[0]) for y in waves]
        if locked and max(map(abs, drift)) > 120:
            raise ValueError("Not the observed W67c case")
        row = playlist.publish(
            st.DEST,
            name,
            ["-".join(t) for t in group],
            waves,
            sp=group[0][0] if len({g[0] for g in group}) == 1 else "panel",
            uid=group[-1][1],
            text=docs[0]["text"],
            only_check=check,
        )
        output.append(dict(**row, matching_articulation=locked, relative_samples=drift))
    if check and not INDEX.exists():
        raise FileNotFoundError(INDEX)
    st.preserve(INDEX, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report", "live"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(tag(a.task == "record"), flush=True)
    if a.task in ("run", "report", "live"):
        run(a.task != "run", a.task == "live")
