"""Disjoint follow-up blocks from the same TRAIN pools, before any outcome is seen."""

from __future__ import annotations

import argparse
import wave

from .control import prepare, stream
from .corpus import (
    DOCS,
    SPEAKERS,
    PINS,
    registry,
    inventory,
    fingerprint,
    digest,
    normalized,
    read,
    save,
)

BLOCKS = ("units", "sampling", "source", "replicate")
COUNT = 12
SEED = "c0-dynamics/second-wave/20261215/"
PATH = DOCS / "additional.json"


def selection():
    from tools.naturalness.cyber_r52.corpus import SETS, lines

    known = [x for name in SETS for x in lines(name)]
    old = inventory()
    blocked = {r["uid"] for r in [*old, *known]}
    occupied = {r["source"] for r in old}
    used = (
        {r["content"] for r in old} | {digest(normalized(x["text"])) for x in known} | {digest("")}
    )
    pool = registry()
    rows = []
    for sp in SPEAKERS:
        order = sorted(
            (u for u, row in pool.items() if row[0] == sp and u not in blocked),
            key=lambda u: digest(SEED + u),
        )
        count = 0
        for uid in order:
            _, path, start, stop, label = pool[uid]
            content = digest(normalized(label))
            if content in used:
                continue
            if path.resolve() != path:
                raise ValueError("Unexpected source")
            with wave.open(str(path), "rb") as w:
                sr = w.getframerate()
                end = stop if stop is not None else w.getnframes()
                if (
                    (w.getnchannels(), w.getsampwidth()) != (1, 2)
                    or sr not in (24000, 48000)
                    or not 0 <= start < end <= w.getnframes()
                ):
                    raise ValueError("Unexpected TRAIN audio")
                stride = sr // 24000
                n = (end - start + stride - 1) // stride
            if not 43200 <= n <= 103200:
                continue
            source = fingerprint(path)
            if source in occupied:
                continue
            rows.append(
                dict(
                    fold=BLOCKS[count // COUNT],
                    sp=sp,
                    uid=uid,
                    n=n,
                    source=source,
                    content=content,
                    seed=5000 + int(digest(uid)[:7], 16),
                )
            )
            used.add(content)
            occupied.add(source)
            count += 1
            if count == len(BLOCKS) * COUNT:
                break
        if count != len(BLOCKS) * COUNT:
            raise ValueError(f"Insufficient eligible TRAIN inventory {sp}")
    return dict(order=SEED, blocks=BLOCKS, size=COUNT, pins=PINS, rows=rows)


def rows(block):
    if block not in BLOCKS:
        raise ValueError("Unknown follow-up block")
    x = read(PATH)
    v = x["rows"]
    if (x["order"], tuple(x["blocks"]), x["size"], x["pins"]) != (SEED, BLOCKS, COUNT, PINS):
        raise ValueError("Unexpected metadata")
    union = inventory() + v
    if len(v) != len(BLOCKS) * COUNT * len(SPEAKERS) or any(
        len({r[k] for r in union}) != len(union) for k in ("uid", "content", "source")
    ):
        raise ValueError("Overlapping TRAIN items")
    result = [r for r in v if r["fold"] == block]
    if any(sum(r["sp"] == s for r in result) != COUNT for s in SPEAKERS):
        raise ValueError("Unbalanced selection")
    return result


def verify():
    x = selection()
    x["blocks"] = list(x["blocks"])
    if x != read(PATH):
        raise ValueError("Changed registry, exclusion or hash")
    return fingerprint(PATH)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("select", "verify", *BLOCKS))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if a.task == "select" and not PATH.exists():
        save(PATH, selection())
    print(verify(), flush=True)
    if a.task in BLOCKS:
        sizes = list(stream(prepare, rows(a.task), a.workers))
        print(a.task, len(sizes), sum(n for n, _ in sizes), "frames")
