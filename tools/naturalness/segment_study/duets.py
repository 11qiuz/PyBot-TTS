"""W76b. Independent ie vs i validation when exact triples are too sparse."""

from __future__ import annotations
import argparse
from collections import Counter
import numpy as np
from ..c0_dynamics.corpus import read
from ..articulation_study import rimes
from . import study as st, triples

NAME = "duets"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*triples.DEPS, NAME)


def tag(record=False):
    if triples.tag() != read(triples.INDEX)["version"]:
        raise ValueError("Triplet drift")
    return st.lock(NAME, DEPS, record, (triples.INDEX, rimes.INDEX, triples.ma.INDEX))


def candidates(g, bank):
    for key, table in g.items():
        if bank == "bz" and key[1] not in ("d", "t"):
            continue
        for a in table["ie"]:
            for b in table["i"]:
                delta = abs(a["dt"] - b["dt"])
                if a["content"] == b["content"] or delta > max(7, 0.25 * min(a["dt"], b["dt"])):
                    continue
                loss = delta + 3 * (a["nxt"] != b["nxt"]) + int(a["brk"] != b["brk"])
                yield (loss, a["index"], b["index"]), a, b


def select():
    blocked, seen = triples.exclusions()
    sources = set()
    for group in read(triples.INDEX)["groups"].values():
        for p in group:
            for a in p:
                blocked.add(a["uid"])
                seen.add(a["content"])
                sources.add(a["source"])
    groups = {}
    for bank in ("male", "bz"):
        rows = []
        edges = candidates(triples.pool(bank, blocked, seen), bank)
        for _, a, b in sorted(edges, key=lambda e: e[0]):
            if len(rows) >= 240:
                break
            if {a["content"], b["content"]} & seen:
                continue
            for r in (a, b):
                rimes.annotate(r)
                if r["source"] in sources:
                    raise ValueError("Repeated file")
                sources.add(r["source"])
                seen.add(r["content"])
            rows.append([a, b])
        groups[bank] = rows
    return groups


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report"):
        if a.task == "report" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        g = select()
        counts = {
            k: dict(
                n=len(v),
                speakers=dict(Counter(a["sp"] for a, b in v)),
                onset=dict(Counter(a["onset"] for a, b in v)),
                equal=sum(a["dt"] == b["dt"] for a, b in v),
                mean_ms=(np.mean([[a["dt"], b["dt"]] for a, b in v], axis=0) * 5).tolist(),
            )
            for k, v in g.items()
            if v
        }
        st.preserve(INDEX, dict(version=h, counts=counts, groups=g))
        print(counts)


if __name__ == "__main__":
    main()
