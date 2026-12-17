"""Text-only readings of the three sentences given in feedback."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.control import clean
from ..c0_dynamics.public import pcm_hash
from . import posture, corpus, lingual, heard, body, source, playlist, calibrate, readout

INDEX = corpus.DOCS / "posture-audio.json"
LABELS = ("w3", "edge", "heavy")


def create(c, s, w, b):
    x = posture.setup(c, s, w, b)
    waves = {"w3": body.infer(c, s, "welt")}
    for k in LABELS[1:]:
        waves[k] = source.render(posture.branch(x, k)).normalized
    return x, waves


def examples():
    for old, j, name in [(16, 2, "27-Reader"), (17, 0, "28-Pause"), (1, None, "29-Question")]:
        prior = heard.heard(old)[0]
        if j is None:
            e, c, w, b = heard.question()
            s = e.seed
        else:
            r = corpus.rows("probe", "welt")[j]
            c = corpus.load(r, True)
            w, b = lingual.load(r)
            s = r["seed"]
        yield old, name, prior, c, w, b, s


def run(check=False):
    out = []
    p = calibrate.load("welt")
    for old, name, d, c, w, b, s in examples():
        x, waves = create(c, s, w, b)
        if old != 1 and pcm_hash(waves["w3"]) != d["takes"][0]["input_sha256"]:
            raise ValueError("Old reading changed")
        item = playlist.publish(
            corpus.DEST,
            name,
            LABELS,
            list(waves.values()),
            sp="welt",
            uid=d["uid"],
            text=d["text"],
            only_check=check,
        )
        item["measurements"] = {k: readout.observe(y, p.hz)[0] for k, y in waves.items()}
        item["timing"] = x.pause
        out.append(item)
        print(name, item["sha256"], flush=True)
    clean()
    if not check and not INDEX.exists():
        save(INDEX, out)
    if read(INDEX) != out:
        raise ValueError("Changed reading")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
