"""Side-by-side probes tied to pre-registered PCM, including negative findings."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.control import clean
from . import corpus, release, field_test, lingual, axis_test, playlist

FILE = corpus.DOCS / "release-audio.json"


def make(verify=False):
    out = []
    for j, name, keys in [
        (3, "13-Release", ("w3", "twin", "joint")),
        (5, "14-Ending", ("w3", "fade", "joint")),
        (1, "15-Field", ("split", "source", "midpoint")),
        (2, "16-Reader", ("w3", "axis", "moving")),
        (0, "17-Pause", ("w3", "joint")),
    ]:
        r = corpus.rows("probe", "welt")[j]
        uid = r["uid"]
        if j == 1:
            book = "field_test"
            _, waves = field_test.generate(r)
        elif j == 2:
            book = "axis_test"
            waves = {k: v for u, x in axis_test.generate(r) for k, v in x.items()}
        else:
            book = "release_test"
            w, t = lingual.load(r)
            c = corpus.load(r, True)
            waves = {k: release.infer(c, r["seed"], w, t, k) for k in keys}
        pcm = read(corpus.DOCS / (book + ".json"))["pcm"][uid]
        if not all(pcm[k] == pcm_hash(waves[k]) for k in keys):
            raise ValueError("Audio and table disagree")
        item = playlist.publish(
            corpus.DEST,
            name,
            keys,
            [waves[k] for k in keys],
            sp="welt",
            uid=uid,
            text=r["text"],
            only_check=verify,
        )
        item["table"] = book
        out.append(item)
        print(name, item["frames"] / 24000, flush=True)
    if not verify and not FILE.exists():
        save(FILE, out)
    if read(FILE) != out:
        raise ValueError("Changed examples")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    make(p.parse_args().check)
