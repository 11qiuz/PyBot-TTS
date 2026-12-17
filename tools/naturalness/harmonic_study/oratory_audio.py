"""Listening checks for speaking style and tempo."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read
from . import study as st, mixture as m, examples as ex, oratory, energy_clock as ec, recite

INDEX = st.DOCS / "oratory-audio.json"
CASES = (
    ("67-Sky", "welt_probe_02", ("plan", "diction", "broad")),
    ("68-Story", "fresh_03", ("constant", "rotate", "broad")),
    ("69-Remember", "fresh_02", ("plan", "broad", "slow")),
)


def run(check=False):
    report = read(st.DOCS / "oratory.json")
    if report["version"] != oratory.tag():
        raise ValueError("Wrong study")
    rows = []
    for name, uid, labels in CASES:
        r, info = ex.material(uid)
        a = m.setup(*info)
        waves = []
        endings = []
        for key in labels:
            item = ec.read(a, key)
            y = ex.render(item.src)
            waves.append(y)
            endings.append(recite.final_word(y, item))
        if name == "68-Story" and len(set(map(len, waves))) != 1:
            raise ValueError("Different lengths")
        row = ex.publish(name, r, labels, waves, check, report["pcm"].get(uid))
        row["ends"] = endings
        rows.append(row)
    if check and not INDEX.exists():
        raise ValueError("Missing listening manifest")
    st.preserve(INDEX, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
