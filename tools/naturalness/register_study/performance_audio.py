"""Feedback sentences in three text readings. No use of the corresponding recording."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.control import clean
from . import (
    performance as perf,
    delivery,
    posture_audio,
    playlist,
    budget_test,
    corpus,
    lingual,
    rhythm,
    readout,
    accents,
    heard,
)

INDEX = corpus.DOCS / "performance-audio.json"
LABELS = ("linked", "stage", "dusk")
NAMES = {16: "36-Reader", 17: "37-Pause", 1: "38-Question"}


def detail(y, t, w, u, src=None, sites=None):
    whole = readout.observe(y, 102.0)[0]
    centers = 5.0 * rhythm.centers(accents.tensor(y, len(u.voiced))[:, 0], t)
    voice = src.control if src is not None else u
    row = []
    for d, (a, m, b), loc in zip(w, t, centers):
        hz = voice.f0_hz[m:b][voice.voiced[m:b]]
        row.append(
            dict(
                char=d["hanzi"],
                start=int(a) * 5,
                mid=int(m) * 5,
                end=int(b) * 5,
                centroid=float(loc),
                mean_hz=float(hz.mean()) if len(hz) else None,
            )
        )
    item = dict(total=whole, words=row, intake=sites if sites else [])
    if len(w) == 11 and "".join(d["hanzi"] for d in w[7:10]) == "不可能":
        item["sections"] = [
            heard.summary(y, t[a, 0], t[b - 1, 2], 102.0) for a, b in [(0, 7), (7, 10)]
        ]
    return item


def takes(c, s, w, b):
    sounds = {}
    detail_rows = {}
    u, q = delivery.spoken.prepare(c, w, b)
    t = lingual.project(b, c)
    src = delivery.signals(u, q, w, t, s, delivery.TRIALS["linked"])
    y = budget_test.render(src, "bands")
    sounds["linked"] = y
    detail_rows["linked"] = detail(y, t, w, u, src)
    for k in LABELS[1:]:
        style = perf.READINGS[k]
        u, t, src, sites = perf.prepare(c, s, w, b, style)
        x = budget_test.render(src, style.emission)
        sounds[k] = x
        detail_rows[k] = detail(x, t, w, u, src, sites)
    return sounds, detail_rows


def run(check):
    out = []
    for old, label, d, c, w, b, s in posture_audio.examples():
        waves, details = takes(c, s, w, b)
        name = NAMES[old]
        record = playlist.publish(
            corpus.DEST,
            name,
            LABELS,
            [waves[k] for k in LABELS],
            sp="welt",
            uid=d["uid"],
            text=d["text"],
            only_check=check,
        )
        record["details"] = details
        out.append(record)
        print(name, record["sha256"], flush=True)
    if not check and not INDEX.exists():
        save(INDEX, out)
    if read(INDEX) != out:
        raise ValueError("Altered demonstration")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
