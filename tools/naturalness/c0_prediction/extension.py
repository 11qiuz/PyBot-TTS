"""Separate TRAIN blocks for within-cycle fluctuation and an independent follow-up."""

from __future__ import annotations
import argparse
import wave

from ..c0_dynamics.control import prepare, stream
from ..c0_dynamics.corpus import SPEAKERS, registry, read, save, fingerprint, normalized, digest
from . import corpus

ORDER = "c0-prediction/variation/20261216/"
BLOCKS = ("spread", "follow")
COUNT = 12
PATH = corpus.DOCS / "extension.json"


def select():
    from ..cyber_r52.corpus import SETS, lines

    old = corpus.previous() + corpus.records()
    other = [r for k in SETS for r in lines(k)]
    ids = {r["uid"] for r in old + other}
    sources = {r["source"] for r in old}
    texts = (
        {r["content"] for r in old} | {digest(normalized(r["text"])) for r in other} | {digest("")}
    )
    found = []
    db = registry()
    for sp in SPEAKERS:
        n = 0
        for uid in sorted(
            (u for u in db if u not in ids and db[u][0] == sp), key=lambda u: digest(ORDER + u)
        ):
            _, path, lo, hi, label = db[uid]
            text = digest(normalized(label))
            if text in texts:
                continue
            if path.resolve() != path:
                raise ValueError("Noncanonical source path")
            with wave.open(str(path), "rb") as w:
                hz = w.getframerate()
                end = hi if hi is not None else w.getnframes()
                if (
                    hz not in (24000, 48000)
                    or (w.getnchannels(), w.getsampwidth()) != (1, 2)
                    or not 0 <= lo < end <= w.getnframes()
                ):
                    raise ValueError("TRAIN format")
                k = hz // 24000
                size = (end - lo + k - 1) // k
            if not 39600 <= size <= 120000:
                continue
            source = fingerprint(path)
            if source in sources:
                continue
            found.append(
                dict(
                    fold=BLOCKS[n // COUNT],
                    sp=sp,
                    uid=uid,
                    source=source,
                    content=text,
                    n=size,
                    seed=5000 + int(digest(uid)[:7], 16),
                )
            )
            texts.add(text)
            sources.add(source)
            n += 1
            if n == COUNT * len(BLOCKS):
                break
        if n != COUNT * len(BLOCKS):
            raise ValueError("Exhausted TRAIN pool")
    return dict(excluded=len(old), order=ORDER, blocks=list(BLOCKS), count=COUNT, rows=found)


def rows(block):
    if block not in BLOCKS:
        raise ValueError("Invalid extension block")
    data = read(PATH)
    items = data["rows"]
    old = corpus.previous() + corpus.records()
    union = old + items
    if (
        len(old) != 1002
        or len(items) != len(BLOCKS) * len(SPEAKERS) * COUNT
        or any(len({r[k] for r in union}) != len(union) for k in ("uid", "content", "source"))
    ):
        raise ValueError("Overlapping TRAIN samples")
    group = [r for r in items if r["fold"] == block]
    if any(sum(r["sp"] == s for r in group) != COUNT for s in SPEAKERS):
        raise ValueError("Unbalanced block")
    return group


def verify():
    if read(PATH) != select():
        raise ValueError("Extension selection changed")
    for k in BLOCKS:
        rows(k)
    return fingerprint(PATH)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("select", "verify", *BLOCKS))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.task == "select" and not PATH.exists():
        save(PATH, select())
    print(verify(), flush=True)
    if args.task in BLOCKS:
        stats = list(stream(prepare, rows(args.task), args.workers))
        print(len(stats), sum(x for x, _ in stats), sum(x for _, x in stats))
