"""W41a. Event-level audit of user-reported locations in 20 and 48."""

from __future__ import annotations
import argparse
from . import (
    corpus,
    aspiration_test,
    tian_audio,
    interval_audio,
    motion_response,
    le_words,
    notches,
    le_test,
)
from .dental_cache import native
from .freeze import lock
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.control import clean

NAME = "locations"
INDEX = corpus.DOCS / (NAME + ".json")


def verify(record=False):
    return lock(
        NAME,
        {"a": aspiration_test.verify()},
        ("tian_audio", "le_words", "notches", "le_test", "locations"),
        extras=(
            aspiration_test.CASES,
            aspiration_test.INDEX,
            tian_audio.INDEX,
            interval_audio.INDEX,
            motion_response.INDEX,
            le_words.INDEX,
            corpus.DOCS / "feedback.md",
        ),
        record=record,
        observed=INDEX.exists(),
    )


def run(tag, report):
    notes = notches.run()
    print("motion", flush=True)
    le = le_test.run()
    d = native(dict(version=tag, motion=notes, pause=le))
    if not report and not INDEX.exists():
        save(INDEX, d)
    if d != read(INDEX):
        raise ValueError("Changed audit")
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.task == "report")
