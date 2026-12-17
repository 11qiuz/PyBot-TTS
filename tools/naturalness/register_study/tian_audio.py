"""Short matched-level text excerpts for the release and the rise of tian."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.control import clean, HOP
from ..c0_dynamics.public import pcm_hash
from . import aspiration_test as at, corpus, playlist

INDEX = corpus.DOCS / "tian-audio.json"
CHOICES = (
    ("49-Tian", ("short", "base", "time", "full")),
    ("50-Pressure", ("base", "press", "soft")),
)


def run(check=False):
    r = corpus.rows("probe", "welt")[2]
    j = 17
    case = next(z for z in read(at.CASES) if z["uid"] == r["uid"] and z["index"] == j)
    w, src, t, g = at.commands(r, j)
    if g is None or w[j]["pinyin"] != "tian1":
        raise ValueError("Wrong sound")
    # Include enough leading silence for the f release and keep all of ji.
    before = int(t[12, 0] - 12) * HOP
    result = []
    for title, names in CHOICES:
        waves = []
        for k in names:
            y, v, extra = at.render(src, t, g, k)
            if pcm_hash(y) != case["pcm"][k]:
                raise ValueError("Changed synthesis")
            waves.append(y[before:])
        note = playlist.publish(
            corpus.DEST,
            title,
            names,
            waves,
            sp="welt",
            uid=r["uid"],
            text="飞上更高的天际。",
            kind="text_excerpt",
            only_check=check,
        )
        for entry in note["takes"]:
            code = entry["label"]
            entry.update(
                full_pcm=case["pcm"][code],
                cut=before,
                timing={
                    k: case["scores"][code][k]
                    for k in ("extra", "delay", "alt_delay", "air", "peak")
                },
            )
        result.append(note)
        print(title, note["sha256"], flush=True)
    if not check and not INDEX.exists():
        save(INDEX, result)
    if read(INDEX) != result:
        raise ValueError("Wrong examples")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
