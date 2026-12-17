"""Four new, transcript-only comparisons. Each take starts with R5.2 text controls."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.control import clean
from ..c0_dynamics.render import speech
from . import inflection, playlist, budget_test, performance_audio, corpus, scripts

INDEX = corpus.DOCS / "new-audio.json"
NAMES = ("39-Return", "40-Time", "41-Wind", "42-Wait")
LABELS = ("R5.2", "plan", "large")


def generate(c, s, w, b):
    a = inflection.initialize(c, s, w, b)
    y = speech(c, s)
    waves = [y]
    details = {"R5.2": performance_audio.detail(y, b, w, c)}
    for k, name in zip(("base", "large"), LABELS[1:], strict=True):
        src = inflection.adjusted(a, w, inflection.TRIALS[k])
        y = budget_test.render(src, "bands")
        waves.append(y)
        details[name] = performance_audio.detail(y, a.t, w, a.anchor, src)
    return waves, details


def run(check):
    entries = []
    for r, name in zip(scripts.novel(), NAMES, strict=True):
        c, w, b = scripts.load(r)
        x, d = generate(c, r["seed"], w, b)
        item = playlist.publish(
            corpus.DEST, name, LABELS, x, sp="welt", uid=r["uid"], text=r["text"], only_check=check
        )
        item.update(details=d, seed=r["seed"])
        entries.append(item)
        print(item["file"], r["text"], item["sha256"], flush=True)
    if not check and not INDEX.exists():
        save(INDEX, entries)
    if read(INDEX) != entries:
        raise ValueError("Changed prospective script")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
