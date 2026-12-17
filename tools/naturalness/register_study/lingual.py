"""Read-only syllable landmarks from the resident R5.2 text plan."""

from __future__ import annotations
from functools import lru_cache
import numpy as np
from ..c0_dynamics.control import clean
from ..c0_dynamics.corpus import digest, save, read
from . import corpus, cadence, allocation, body, reader


def base_clock(c):
    return allocation.redistribute(c, cadence.load("welt"), body.load("welt").bonus)


def project(spans, c, scale=None):
    edges = cadence.grid(base_clock(c) if scale is None else scale, c.voiced)
    if np.min(np.diff(edges)) < 0:
        raise ValueError("Time order")
    return np.searchsorted(edges, np.asarray(spans) - 0.5)


def summary(u):
    out = []
    for w, (a, m, b) in zip(u.units, u.spans, strict=True):
        q = w["join"]
        out.append(
            dict(
                hanzi=str(w["hanzi"]),
                tone=int(w["tone"]),
                pinyin=str(w["pinyin"]),
                onset=str(w["onset"]),
                rime=str(w["final"]),
                light=bool(w["is_func_word"]),
                word_end=bool(w["is_word_final"]),
                strength=float(w["prominence"][0]),
                pause=float(w["pause_after_ms"]),
                punctuation=str(w["punct_after"]),
                boundary=int(w.get("prosodic_break", 0)),
                a=int(a),
                m=int(m),
                b=int(b),
                head=int(q.head),
                tail=int(q.tail),
                seam=int(w["cut_frame"]) if w["cut_frame"] is not None else -1,
                kind=str(q.kind),
            )
        )
    return out


def spans(c, u):
    from pybot_cyber_larynx.mandarin._timing import map_spans

    return map_spans(u.spans, u.control.voiced, c.voiced)


def landmarks(text, c, planner=None):
    if planner is None:
        planner = reader.reader().planner
    u = planner.plan(text)
    return summary(u), spans(c, u)


def path(r):
    if r["sp"] != "welt" or r not in corpus.rows(sp="welt"):
        raise ValueError("Only registered Welt texts")
    return corpus.CACHE / "landmarks" / (r["uid"] + ".json")


def load(r):
    data = read(path(r))
    if (data["uid"], data["content"], data["version"]) != (
        r["uid"],
        digest(r["text"]),
        corpus.VERSION,
    ):
        raise ValueError("Changed plan")
    return data["words"], np.asarray(data["base"], int)


@lru_cache(maxsize=1)
def frozen():
    return reader.reader().planner


def extract(r):
    p = path(r)
    u = frozen().plan(r["text"])
    c = corpus.load(r, True)
    d = dict(
        uid=r["uid"],
        content=digest(r["text"]),
        version=corpus.VERSION,
        words=summary(u),
        base=spans(c, u).tolist(),
        native=spans(reader.load(r), u).tolist(),
    )
    if not p.exists():
        save(p, d)
    if read(p) != d:
        raise ValueError("Plan changed")
    w, z = load(r)
    clean()
    return len(w), int(np.sum(z[:, 2] - z[:, 1] < 5)), sum(v["seam"] >= 0 for v in w)


if __name__ == "__main__":
    from collections import Counter

    total = Counter()
    for r in corpus.rows(sp="welt"):
        n, short, cut = extract(r)
        print(r["uid"], n, short, cut, flush=True)
        total.update(n=n, short=short, cut=cut)
    print(total)
