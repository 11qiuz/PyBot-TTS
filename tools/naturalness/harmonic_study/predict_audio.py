"""Text-only W45 comparisons for a known and a previously unseen sentence."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read
from . import study as st, mixture as m, examples as ex, predict

INDEX = st.DOCS / "predict-audio.json"
KEYS = ("plan", "path", "mix")


def run(check):
    report = read(st.DOCS / "predict.json")
    if report["version"] != predict.tag():
        raise ValueError("Changed inputs")
    records = []
    for name, uid in (("58-Directions", "welt_probe_02"), ("59-Lights", "fresh_01")):
        r, info = ex.material(uid)
        a = m.setup(*info)
        waves = [predict.generate(a, k) for k in KEYS]
        row = ex.publish(name, r, KEYS, waves, check, report["pcm"].get(uid))
        records.append(row)
    if check and not INDEX.exists():
        raise ValueError("Missing audio manifest")
    st.preserve(INDEX, records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
