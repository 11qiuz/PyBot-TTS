"""Paired timing demonstrations for Sky and Pause. Always from text."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.control import clean
from . import (
    corpus,
    extended,
    pulse_text,
    infill as fi,
    playlist,
    intervals as it,
    interval_test,
    rhythm_test,
)

INDEX = corpus.DOCS / "interval-audio.json"


def run(check):
    d = read(corpus.DOCS / "infill_test.json")
    z = read(corpus.DOCS / "interval_test.json")
    rows = []
    for i, title, labels in [
        (2, "47-Bridge", ("base", "air", "both")),
        (0, "48-Pause", ("base", "held", "ease")),
    ]:
        r = corpus.rows("probe", "welt")[i]
        c = corpus.load(r, True)
        w, b = extended.plan(r)
        s = r["seed"]
        waves = []
        detail = []
        if i:
            a, q = pulse_text.build(c, s, w, b)
            h = fi.prepare(q, w, a.t)
            for label in labels:
                e = fi.apply(h, fi.TRIALS[label])
                waves.append(fi.pf.render(e))
                detail.append(dict(added=len(e.t) - len(q.t)))
            ref = d
        else:
            state = it.basis(c, s, w, b)
            record = read(interval_test.ROOT / (r["uid"] + ".json"))
            for label in labels:
                a, _, y = it.generate(c, s, w, b, state, label)
                if a.t.tolist() != record["notes"][label]:
                    raise ValueError("Timing changed")
                ticks = rhythm_test.positions(y, a.anchor, a.t)
                t = a.t[-4:]
                detail.append(
                    dict(
                        text="".join(p["hanzi"] for p in w[-4:]),
                        spans_ms=((t[:, 2] - t[:, 0]) * 5).tolist(),
                        first_ms=int((t[2, 2] - t[0, 0]) * 5),
                        last_ms=int((t[3, 2] - t[1, 0]) * 5),
                        centers_ms=np.diff(ticks[-4:]).tolist(),
                    )
                )
                waves.append(y)
            ref = z
        row = playlist.publish(
            corpus.DEST,
            title,
            labels,
            waves,
            sp="welt",
            uid=r["uid"],
            text=r["text"],
            kind="text",
            only_check=check,
        )
        for item, note in zip(row["takes"], detail, strict=True):
            k = item["label"]
            if item["input_sha256"] != ref["pcm"][r["uid"]][k]:
                raise ValueError("Changed audio")
            item["details"] = note
        rows.append(row)
        print(title, row["sha256"], flush=True)
    if not check and not INDEX.exists():
        save(INDEX, rows)
    if read(INDEX) != rows:
        raise ValueError("Changed comparisons")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
