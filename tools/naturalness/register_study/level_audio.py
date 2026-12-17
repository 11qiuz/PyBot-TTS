"""Leave 20 intact. The middle take of 51 drops local target levels."""

from __future__ import annotations
import argparse
from ..c0_dynamics.control import clean
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from . import level_probe as lp, corpus, realign, playlist, motion_response

INDEX = corpus.DOCS / "level-audio.json"
TAKES = ("0010", "vote", "0110")


def run(check=False):
    row = corpus.rows("probe", "welt")[2]
    z = realign.make(row)
    manifest = read(lp.INDEX)
    if manifest["version"] != lp.verify():
        raise ValueError("Unexpected release")
    known = manifest["pcm"][row["uid"]]
    earlier = read(motion_response.INDEX)[0]
    playlist.check(corpus.DEST, earlier)
    x = {u["label"]: u["input_sha256"] for u in earlier["takes"]}
    if any(x[k] != known[k] for k in ("0010", "0110")):
        raise ValueError("Wrong comparators")
    cs = dict(lp.experiments(z))
    waves = [speech(cs[k], row["seed"]) for k in TAKES]
    if [pcm_hash(y) for y in waves] != [known[k] for k in TAKES]:
        raise ValueError("Unexpected readout")
    d = [
        playlist.publish(
            corpus.DEST,
            "51-Motion",
            TAKES,
            waves,
            sp="welt",
            uid=row["uid"],
            text=row["text"],
            kind="same_utterance_diagnostic",
            only_check=check,
        )
    ]
    if not check and not INDEX.exists():
        save(INDEX, d)
    if d != read(INDEX):
        raise ValueError("Changed readout")
    print(d[0]["file"], d[0]["sha256"])
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
