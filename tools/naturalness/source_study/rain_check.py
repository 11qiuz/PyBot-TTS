"""W55c. Match the final syllable across alternate punctuation, never broadcast tails."""

from __future__ import annotations
import argparse
from dataclasses import replace
from ..harmonic_study import readings as rr
from . import study as st, texts, rain

NAME = "rain_check"


def tag(record=False):
    rain.tag()
    return st.lock(
        NAME,
        ("rain_check", "rain", "texts", "intervals"),
        record,
        (
            st.DOCS / "rain-lock.json",
            st.DOCS / "rain-audio.json",
            texts.INDEX,
            *(texts.path(u) for u in texts.LINES),
        ),
        False,
    )


def final(q):
    return replace(q, words=replace(q.words, finish=q.words.finish[-1:]))


def run(token, check):
    rows, readings = {}, {}
    for uid in texts.LINES:
        rows[uid], readings[uid] = rain.case(uid, True)
        if rows[uid]["plan"]["f0"] != rows[uid]["trim"]["f0"]:
            raise ValueError("Changed pitch at retained frames")
        print(uid, *(round(rows[uid][k]["seconds"], 3) for k in rain.KEYS), flush=True)
    ref = final(readings["rain"]["moving"])
    comparisons = {
        uid + "_" + k: rr.compare(ref, final(readings[uid][k]))
        for uid in list(texts.LINES)[:6]
        for k in rain.KEYS
    }
    dst = st.DOCS / (NAME + ".json")
    if check and not dst.exists():
        raise FileNotFoundError("No report")
    st.preserve(dst, dict(version=token, cases=rows, compared_to_rain=comparisons))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    t = tag(a.task == "record")
    print(t, flush=True)
    if a.task in ("run", "report"):
        run(t, a.task == "report")
