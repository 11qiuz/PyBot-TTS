"""Numerical substitution examples. All of these require a target utterance."""

from __future__ import annotations
import argparse
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.render import speech
from ..c0_dynamics.listen import publish
from ..c0_prediction.audit_audio import check as check_file
from . import corpus, oracle, decompose, shadows

INDEX = corpus.DOCS / "oracle-audio.json"
LINES = (
    ("08-Shape", 3, ("0000", "1101", "0010", "1111")),
    ("09-Envelope", 5, ("0000", "friction", "vowel", "smooth", "1111")),
    ("10-Motion", 2, ("mean", "reverse", "slow", "0010")),
)


def make(check=False):
    tag = oracle.verify()
    report = read(corpus.DOCS / "oracle_bands.json")
    if report["version"] != tag:
        raise ValueError("Inconsistent oracle inputs")
    data = []
    for name, k, arms in LINES:
        r = corpus.rows("probe", "welt")[k]
        p = shadows.pair(r)
        signals = {a: speech(c, r["seed"]) for a, c in decompose.interventions(p) if a in arms}
        for a, y in signals.items():
            if pcm_hash(y) != report["pcm"][r["uid"]][a]:
                raise ValueError("Unexpected PCM")
        item = publish(
            corpus.DEST,
            name,
            list(arms),
            [signals[a] for a in arms],
            sp=r["sp"],
            uid=r["uid"],
            text=r["text"],
            kind="synchronized",
            check=check,
        )
        check_file(corpus.DEST, item)
        data.append(item)
        print(item["file"], item["frames"] / 24000, flush=True)
    if not check and not INDEX.exists():
        save(INDEX, data)
    if read(INDEX) != data:
        raise ValueError("Changed synchronized comparison")
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    make(p.parse_args().check)
