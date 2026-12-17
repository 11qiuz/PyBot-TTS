"""Text only. Match generated pressure and preserve all internal silences in each take."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.control import clean
from . import corpus, extended, scripts, playlist, clocks, falloff as fo, exhalation as ex

INDEX = corpus.DOCS / "falloff-audio.json"


def run(check=False):
    z = read(corpus.DOCS / "falloff_test.json")
    rows = []
    for i, r in enumerate([scripts.novel()[3], corpus.rows("probe", "welt")[2]]):
        if i:
            c = corpus.load(r, True)
            w, b = extended.plan(r)
            labels = ("base", "soft", "fit")
            name = "46-Sky"
        else:
            c, w, b = scripts.load(r)
            labels = ("base", "soft", "fit", "long")
            name = "45-Wait"
        a, _, y, curve = clocks.prepare(c, r["seed"], w, b)
        obs = ex.observe(y, len(curve))
        takes = [fo.apply(y, obs, r["seed"], fo.MODES[k]) for k in labels]
        row = playlist.publish(
            corpus.DEST,
            name,
            labels,
            takes,
            sp="welt",
            uid=r["uid"],
            text=r["text"],
            kind="text",
            only_check=check,
        )
        if i:
            for item in row["takes"]:
                if z["pcm"][r["uid"]][item["label"]] != item["input_sha256"]:
                    raise ValueError("Wrong evaluation audio")
        else:
            old = next(d for d in read(corpus.DOCS / "new-audio.json") if d["uid"] == r["uid"])
            if old["takes"][1]["input_sha256"] != row["takes"][0]["input_sha256"]:
                raise ValueError("Changed W28 audio")
        row["modified_frames"] = [[int(i), int(j)] for i, j in fo.windows(obs, fo.DEFAULT)]
        rows.append(row)
        print(name, row["sha256"])
    if not check and not INDEX.exists():
        save(INDEX, rows)
    if read(INDEX) != rows:
        raise ValueError("Mismatched audio")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
