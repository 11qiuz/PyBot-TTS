"""Publish energy-only repairs, keeping same-utterance diagnostics separate from TTS."""

from __future__ import annotations
import argparse
from ..c0_dynamics.control import clean
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from . import heard, corpus, playlist, realign, interruption

INDEX = corpus.DOCS / "motion-response.json"
CASES = {
    "20-Motion": ("0010", "near", "0110"),
    "21-Order": ("meanfix", "reversefix", "slowfix", "smooth"),
}


def run(check=False):
    tag = interruption.verify()
    r = corpus.rows("probe", "welt")[2]
    z = realign.make(r)
    known = read(corpus.DOCS / "interruption_bands.json")
    base = heard.heard(10)[0]
    if known["version"] != tag or r["uid"] != base["uid"]:
        raise ValueError("Changed controls")
    hashes = known["pcm"][r["uid"]]
    for item in base["takes"]:
        if hashes[item["label"]] != item["input_sha256"]:
            raise ValueError("Changed stimulus")
    ctrls = dict(realign.controls(z))
    data = []
    for name, labels in CASES.items():
        ys = [speech(ctrls[k], r["seed"]) for k in labels]
        if [pcm_hash(y) for y in ys] != [hashes[k] for k in labels]:
            raise ValueError("Wrong readout")
        item = playlist.publish(
            corpus.DEST,
            name,
            labels,
            ys,
            sp="welt",
            uid=r["uid"],
            text=r["text"],
            kind="same_utterance_diagnostic",
            only_check=check,
        )
        data.append(item)
        print(item["file"], item["sha256"])
    clean()
    if not check and not INDEX.exists():
        save(INDEX, data)
    if read(INDEX) != data:
        raise ValueError("Changed answers")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
