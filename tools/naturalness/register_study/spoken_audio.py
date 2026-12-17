"""W19d text-only matched speech with two strength choices."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.control import clean
from . import corpus, posture_audio, spoken, playlist

INDEX = corpus.DOCS / "spoken-audio.json"
LABELS = ("w3", "center", "full")


def run(check=False):
    observed = read(corpus.DOCS / "spoken_test.json")["pcm"]
    prior = read(posture_audio.INDEX)
    items = []
    for j, (_, name, old, c, w, b, s) in enumerate(posture_audio.examples()):
        uid = old["uid"]
        waves = [spoken.infer(c, s, w, b, k) for k in LABELS]
        x = playlist.publish(
            corpus.DEST,
            str(30 + j) + name[2:],
            LABELS,
            waves,
            sp="welt",
            uid=uid,
            text=old["text"],
            only_check=check,
        )
        if x["takes"][0]["input_sha256"] != prior[j]["takes"][0]["input_sha256"]:
            raise ValueError("Old take changed")
        if uid in observed and any(
            t["input_sha256"] != observed[uid][t["label"]] for t in x["takes"]
        ):
            raise ValueError("Study take changed")
        print(x["file"], x["sha256"], flush=True)
        items.append(x)
    clean()
    if not check and not INDEX.exists():
        save(INDEX, items)
    if read(INDEX) != items:
        raise ValueError("Publication changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
