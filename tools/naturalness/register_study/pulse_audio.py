"""Two matched comparisons for the same narration. 43 uses text, 44 uses C0 analysis."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.control import clean
from ..c0_dynamics.excitation import prepare
from . import corpus, extended, open_controls, playlist, cycle_test as ct, pulse_text, pulse_form

INDEX = corpus.DOCS / "pulse-audio.json"
LABELS = ("base", "no_lf", "constant")


def run(check=False):
    r = corpus.rows("probe", "welt")[2]
    c = corpus.load(r, True)
    uid = r["uid"]
    s = r["seed"]
    _, q = pulse_text.build(c, s, *extended.plan(r))
    src = prepare(open_controls.load(r), s)
    a = read(corpus.DOCS / "pulse_text.json")["pcm"][uid]
    b = read(corpus.DOCS / "cycle_test_probe.json")["pcm"][uid]["0"]
    rows = []
    for name, k, eng, hashes in (
        ("43-Text", "text", q, a),
        ("44-C0", "analysis", pulse_form.build(src), b),
    ):
        waves = [ct.output(eng, "welt", label) for label in LABELS]
        row = playlist.publish(
            corpus.DEST,
            name,
            LABELS,
            waves,
            sp="welt",
            uid=uid,
            text=r["text"],
            kind=k,
            only_check=check,
        )
        for item in row["takes"]:
            if hashes[item["label"]] != item["input_sha256"]:
                raise ValueError("Scored output mismatch")
        rows.append(row)
        print(name, row["sha256"], flush=True)
    if not check and not INDEX.exists():
        save(INDEX, rows)
    if read(INDEX) != rows:
        raise ValueError("Changed comparison")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
