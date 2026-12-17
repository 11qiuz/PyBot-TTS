"""W20a. A single held-out instance of isolated 唔. Treat as a case comparison only."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import HOP, clean
from ..c0_dynamics.corpus import read, save
from . import body, corpus, hum, lingual, playlist, spoken_audio, spoken_test, source, meter
from .freeze import lock

NAME = "hum_test"
FILE = corpus.DOCS / (NAME + ".json")
SAMPLES = 12720
EDGES = (55, 200, 370, 810, 1650, 3300, 8000)


def verify(record=False):
    return lock(
        NAME,
        {"a": spoken_test.verify()},
        ("hum", "hum_test", "spoken_audio"),
        record=record,
        observed=FILE.exists(),
        extras=(hum.FILE, spoken_audio.INDEX),
    )


def describe(y):
    # Independent of the command pitch and of the alignment.
    track = meter.observe(y)
    t = track.frames
    if len(t) < 3:
        raise ValueError("Not enough stable sites")
    p = meter.spectrum(y, t)

    def db(a, b):
        return meter.db(meter.power(p, a, b))

    floor = db(55.0, 200.0)
    v = np.stack([db(a, b) - floor for a, b in zip(EDGES[1:-1], EDGES[2:], strict=True)])
    parts = np.array_split(track.f, 2)
    return dict(
        median=np.median(v, axis=1).tolist(),
        first=float(np.median(parts[0])),
        last=float(np.median(parts[1])),
        frames=len(t),
    )


def run(tag, check):
    r = corpus.rows("probe", "welt")[0]
    c = corpus.load(r, True)
    w, b = lingual.load(r)
    u = body.control(c, "welt")
    t = lingual.project(b, c)
    if hum.targets(w) != [0] or t[1, 0] * HOP < SAMPLES:
        raise ValueError("Not an isolated case")
    waves = []
    for k in hum.MODES:
        a = hum.apply(u, w, t, k)
        for key in ("voiced", "f0_hz", "log_env", "bap"):
            if not np.array_equal(getattr(u, key)[t[0, 2] :], getattr(a, key)[t[0, 2] :]):
                raise ValueError("Rest of the command changed")
        y = source.render(body.excitation(a, r["seed"], "welt")).normalized
        waves.append(y[:SAMPLES])
    item = playlist.publish(
        corpus.DEST,
        "33-Hum",
        hum.MODES,
        waves,
        sp="welt",
        uid=r["uid"],
        text="唔，",
        kind="text-opening",
        only_check=check,
    )
    # The comparison recording is observed only after generation. It is not published.
    ref = describe(corpus.reference(r)[:SAMPLES])
    scores = {}
    for k, y in zip(hum.MODES, waves, strict=True):
        q = describe(y)
        q["shape"] = float(np.mean((np.array(q["median"]) - ref["median"]) ** 2) ** 0.5)
        q["slope"] = q["last"] - q["first"]
        scores[k] = q
        print(k, round(q["shape"], 3), round(q["slope"], 3), flush=True)
    doc = dict(version=tag, item=item, ref=ref, scores=scores, source=r["source"])
    clean()
    if not check and not FILE.exists():
        save(FILE, doc)
    if read(FILE) != doc:
        raise ValueError("Publication changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "check"))
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "check"):
        run(tag, a.task == "check")
