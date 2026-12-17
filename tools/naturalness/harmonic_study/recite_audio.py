"""Open text comparisons for the W47 syllable-level registers."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read
from . import study as st, mixture as m, examples as ex, recite

INDEX = st.DOCS / "recite-audio.json"
CASES = (
    ("63-Register", "welt_probe_02", ("plan", "pitch", "mode", "release")),
    ("64-End", "welt_probe_03", ("plan", "regress", "mode")),
    ("65-Unsaid", "fresh_02", ("plan", "mode", "strong")),
    ("66-Story", "fresh_03", ("plan", "independent", "mode")),
)


def run(check=False):
    report = read(st.DOCS / "recite.json")
    if report["version"] != recite.tag():
        raise ValueError("Changed study version")
    examples = []
    for name, uid, labels in CASES:
        r, info = ex.material(uid)
        a = m.setup(*info)
        waves = []
        endings = []
        for key in labels:
            item = recite.decode(a, key)
            y = ex.render(item.src)
            waves.append(y)
            endings.append(recite.final_word(y, item))
        row = ex.publish(name, r, labels, waves, check, report["pcm"].get(uid))
        row["ends"] = endings
        examples.append(row)
    if check and not INDEX.exists():
        raise ValueError("Missing manifest")
    st.preserve(INDEX, examples)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
