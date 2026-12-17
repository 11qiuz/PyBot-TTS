"""New TRAIN blocks for predicting omitted controls and falsifying competing mechanisms."""

from __future__ import annotations

import argparse
from functools import lru_cache
import wave

from ..c0_dynamics import additional
from ..c0_dynamics.control import prepare, stream
from ..c0_dynamics.corpus import (
    REPO,
    WORKSPACE,
    PINS,
    SPEAKERS,
    registry,
    inventory,
    normalized,
    digest,
    fingerprint,
    read,
    save,
)

DOCS = REPO / "docs/c0_prediction"
CACHE = WORKSPACE / ".cache/c0_prediction"
DEST = WORKSPACE / "Downloads/PyBotTTS-C0-Prediction"
HERE = REPO / "tools/naturalness/c0_prediction"
PATH = DOCS / "inventory.json"
BLOCKS = ("depth", "controls", "bridge")
COUNT = 12
ORDER = "c0-prediction/train-only/20261216/v1/"


def previous():
    return inventory() + [r for name in additional.BLOCKS for r in additional.rows(name)]


def selection():
    from ..cyber_r52.corpus import SETS, lines

    prior = previous()
    public = [r for fold in SETS for r in lines(fold)]
    ids = {x["uid"] for x in prior + public}
    texts = (
        {x["content"] for x in prior}
        | {digest(normalized(x["text"])) for x in public}
        | {digest("")}
    )
    sources = {x["source"] for x in prior}
    items = []
    data = registry()
    for speaker in SPEAKERS:
        taken = 0
        for uid in sorted(
            (u for u in data if u not in ids and data[u][0] == speaker),
            key=lambda x: digest(ORDER + x),
        ):
            sp, path, start, stop, label = data[uid]
            content = digest(normalized(label))
            if content in texts:
                continue
            if path.resolve() != path:
                raise ValueError("Untrusted TRAIN path")
            with wave.open(str(path), "rb") as w:
                hz = w.getframerate()
                end = w.getnframes() if stop is None else stop
                if (
                    (w.getnchannels(), w.getsampwidth()) != (1, 2)
                    or hz not in (24000, 48000)
                    or not 0 <= start < end <= w.getnframes()
                ):
                    raise ValueError("Unexpected input")
                step = hz // 24000
                n = (end - start + step - 1) // step
            if not 43200 <= n <= 103200:
                continue
            source = fingerprint(path)
            if source in sources:
                continue
            items.append(
                dict(
                    sp=sp,
                    fold=BLOCKS[taken // COUNT],
                    uid=uid,
                    content=content,
                    source=source,
                    n=n,
                    seed=5000 + int(digest(uid)[:7], 16),
                )
            )
            texts.add(content)
            sources.add(source)
            taken += 1
            if taken == COUNT * len(BLOCKS):
                break
        if taken != COUNT * len(BLOCKS):
            raise ValueError(f"Not enough eligible examples for {speaker}")
    return dict(
        order=ORDER, blocks=list(BLOCKS), count=COUNT, pins=PINS, excluded=len(prior), rows=items
    )


@lru_cache(maxsize=1)
def records():
    meta = read(PATH)
    items = meta["rows"]
    old = previous()
    union = old + items
    if len(old) != 786 or any(
        len({x[k] for x in union}) != len(union) for k in ("uid", "source", "content")
    ):
        raise ValueError("Overlapping selections")
    if len(items) != len(BLOCKS) * len(SPEAKERS) * COUNT or any(
        sum(x["fold"] == k and x["sp"] == s for x in items) != COUNT
        for k in BLOCKS
        for s in SPEAKERS
    ):
        raise ValueError("Unexpected number of examples")
    return items


def rows(name):
    if name not in BLOCKS:
        raise ValueError("Unknown block")
    return [r for r in records() if r["fold"] == name]


def verify():
    additional.verify()
    if selection() != read(PATH):
        raise ValueError("Changed TRAIN blocks")
    records.cache_clear()
    records()
    return fingerprint(PATH)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("select", "verify", *BLOCKS))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if a.task == "select" and not PATH.exists():
        save(PATH, selection())
    print(verify(), len(records()), flush=True)
    if a.task in BLOCKS:
        stats = list(stream(prepare, rows(a.task), a.workers))
        print(a.task, len(stats), sum(n for n, _ in stats), sum(m for _, m in stats))
