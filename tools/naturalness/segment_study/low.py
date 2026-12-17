"""W76d. Add di1 and ti1 to all eight old carriers and the isolated reading."""

from __future__ import annotations

from functools import lru_cache
from unittest.mock import patch
import argparse
from ..articulation_study import instructions, rimes
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.corpus import read, fingerprint
from . import study as st, material as ma, vowel, triples, duets

NAME = "low"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*vowel.DEPS, NAME)
CHOICE = (("梯", "ti1"), ("低", "di1"))


def templates():
    for j in range(9):
        for i, (letter, py) in enumerate(CHOICE):
            base = f"t_{j}_{i*2+1}" if j < 8 else "solo_" + str(i * 2 + 1)
            row = ma.CASES[base]
            name = f"low_{j}_{i}"
            yield name, dict(
                group="extra",
                pair=base,
                index=row["index"],
                text=row["text"].replace(row["letter"], letter),
                letter=letter,
                expected=py,
                seed=row["seed"],
                pin=True,
            )


ROWS = dict(templates())


def tag(record=False):
    if vowel.tag() != read(vowel.INDEX)["version"]:
        raise ValueError("Vowel check changed")
    return st.lock(
        NAME, DEPS, record, (ma.INDEX, triples.INDEX, duets.INDEX, vowel.INDEX, rimes.INDEX)
    )


def file(sp, u):
    if u not in ROWS or sp not in st.SP:
        raise ValueError("Unexpected syllable")
    return st.CACHE / NAME / (st.key(sp, u) + ".npz")


@lru_cache(maxsize=1)
def samples():
    return read(INDEX)["cases"]


def load(sp, u):
    p = file(sp, u)
    if fingerprint(p) != samples()[st.key(sp, u)]["file"]:
        raise ValueError("Changed case")
    return ma.decode(p)


@lru_cache(maxsize=1)
def inventory():
    return {
        r["uid"]
        for path in (triples.INDEX, duets.INDEX)
        for group in read(path)["groups"].values()
        for row in group
        for r in row
    }


def batch(job):
    sp, task = job
    person = None
    out = {}
    tokens = rimes.clocks.bz()
    # Supply just the text dictionary to the original W74a offline observer.
    # No new clock, voice or acoustic operation.
    with patch.object(ma, "CASES", ROWS):
        for u, row in ROWS.items():
            p = file(sp, u)
            if task == "live" or (task == "run" and not p.exists()):
                if task == "live" and not p.exists():
                    raise FileNotFoundError(p)
                if person is None:
                    person = instructions.enroll(sp)
                x = ma.observe(person, sp, u)
                st.write(p, ma.encode(x))
            z = ma.decode(p)
            result = ma.describe(z, sp, u)
            w = z.words[row["index"]]
            overlap = [k for k in ("head", "tail") if f"{tokens['uid'][w[k]]:06d}" in inventory()]
            all_units = sum(
                f"{tokens['uid'][word[k]]:06d}" in inventory()
                for word in z.words
                for k in ("head", "tail")
            )
            if u in ("low_0_1", "low_8_1"):
                earlier = "extra_0_6" if u == "low_0_1" else "extra_1_6"
                if result["pcm"] != ma.info()[st.key(sp, earlier)]["pcm"]:
                    raise ValueError("Old word changed")
            out[st.key(sp, u)] = dict(
                file=fingerprint(p), overlap=overlap, all_units=all_units, **result
            )
            print(sp, u, flush=True)
            clean()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report", "live"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report", "live"):
        if a.task != "run" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        jobs = [(s, a.task) for s in st.SP]
        rows = {k: v for result in stream(batch, jobs, a.workers) for k, v in result.items()}
        invalid = [
            k
            for k, r in rows.items()
            if r["overlap"] or r["tone"] != 1 or r["expected"] != r["actual"]
        ]
        st.preserve(INDEX, dict(version=h, cases=rows, invalid=invalid))
        print(len(rows), invalid)


if __name__ == "__main__":
    main()
