"""W32b. Hold the selected source transitions fixed while rebuilding the text trajectory."""

from __future__ import annotations
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
import argparse
import numpy as np
from ..c0_dynamics.control import clean, stream
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from . import (
    upstream,
    matching,
    extended,
    interband as ib,
    lingual,
    source_pairs as sp,
    source_test,
    corpus,
    loop_data as ld,
    stats,
    spoken_test,
)
from .freeze import lock

NAME = "pair_chain"
ROOT = corpus.CACHE / NAME
FILE = corpus.DOCS / "source_test.json"
STEPS = (
    ("donor", "mic"),
    ("store105", "donor"),
    ("flat", "store105"),
    ("join", "flat"),
    ("slow", "join"),
    ("length", "join"),
    ("prepared", "length"),
    ("prepared", "slow"),
    ("prepared", "join"),
    ("raw105", "prepared"),
    ("raw105", "store105"),
    ("base", "raw105"),
    ("plan", "base"),
    ("plan", "mic"),
    ("c0", "mic"),
)
METRICS = ("timing", "rate", "rel", "sweep", "path", "dip", "low", "cross")
PRIMARY = tuple((a, b, k) for a, b in STEPS for k in METRICS[:4])
EXTRA = tuple((a, b, k) for a, b in STEPS for k in METRICS[4:])


def verify(record=False):
    return lock(
        NAME,
        {"a": source_test.verify()},
        ("pair_chain",),
        record=record,
        observed=ROOT.exists(),
        extras=(FILE, corpus.DOCS / "loop_test.json"),
    )


class Frozen:
    """Reuse the selected path exactly, including which rimes cross a second source."""

    def __init__(self, p):
        self.v = p.path.v

    def route(self, group, p):
        return [x["join"] for x in group]


def controls(r, w):
    from pybot_cyber_larynx import _reading as native, _dialogue_plan as flow

    p = lingual.frozen()
    u = p.plan(r["text"])
    if lingual.summary(u) != w:
        raise ValueError("Different text selection")
    g = Frozen(p)
    selection = native._SELECTION
    raw = replace(selection, duration=0.0)
    for key, setting, rate in (
        ("flat", replace(raw, level=0.0), 1.0),
        ("join", raw, 1.0),
        ("slow", raw, 0.93),
        ("length", selection, 1.0),
        ("prepared", selection, 0.93),
    ):
        h = flow.articulate(g, deepcopy(u.units), rate, setting)
        yield key, upstream.fixed(upstream.augment(h.control)), np.array(h.spans, int)
    flow.transfer(p.events, h, native._CONFIG)
    if not np.array_equal(h.spans, u.spans) or any(
        not np.array_equal(getattr(h.control, k), getattr(u.control, k)) for k in upstream.FIELDS
    ):
        raise ValueError("Upstream reconstruction failed")
    yield "raw105", upstream.fixed(h.control), np.array(h.spans, int)


@lru_cache(maxsize=1)
def pairs():
    lookup = {}
    for src in sp.rows():
        if src["key"] == "007483":
            continue
        for item in src["items"]:
            code = str(item["right"])
            for uid, i in item["uses"]:
                if (uid, i) in lookup:
                    raise ValueError("Duplicate transition")
                lookup[uid, i] = code
    table = read(FILE)
    return lookup, table


def subset(events, idx):
    return {k: events.values[k][idx] for k in METRICS}


def measure(r, tag):
    lookup, q = pairs()
    w, _ = extended.plan(r)
    ids = ib.syllables(w)
    ix = [j for j, i in enumerate(ids) if (r["uid"], int(i)) in lookup]
    keys = [lookup[r["uid"], int(ids[j])] for j in ix]
    if not ix or not all(int(k) == w[ids[j]]["head"] for k, j in zip(keys, ix, strict=True)):
        raise ValueError("Unexpected plan selection")
    table = {}
    for name, which in (
        ("donor", "mic"),
        ("store", "store"),
        ("store105", "store105"),
        ("c105", "c105"),
    ):
        table[name] = {
            k: np.array([q["events"][which][row][q["columns"].index(k)] for row in keys])
            for k in METRICS
        }
    x = read(ld.INDEX)
    data, hashes = ld.load(r, x["version"])
    prior = read(corpus.DOCS / "loop_test.json")["pcm"][r["uid"]]
    # Use the independently generated and hashed 1 ms measurements of W31b.
    timing = read(corpus.CACHE / "loop_test" / (r["uid"] + ".json"))
    if (
        timing["hashes"] != hashes
        or prior != hashes
        or timing["source"] != r["source"]
        or timing["version"] != read(corpus.DOCS / "loop_test-lock.json")["sha256"]
    ):
        raise ValueError("Stale training measurement")
    for label, k in [("mic", "mic"), ("c0", "c0"), ("base", "r52"), ("plan", "plan")]:
        ev = ib.observations(w, data[k])
        ev.values["rate"] = np.array(timing["traces"][k]["rate"])
        table[label] = subset(ev, ix)
    for label, c, t in controls(r, w):
        y = speech(c, r["seed"])
        hashes[label] = pcm_hash(y)
        ev = ib.line(w, y, len(c.voiced), t)
        table[label] = subset(ev, ix)
    scores = {k: {m: float(a.mean()) for m, a in d.items()} for k, d in table.items()}
    for k, d in scores.items():
        d.update(n=len(keys))
    clean()
    return dict(
        uid=r["uid"],
        part=r["part"],
        version=tag,
        sp=r["sp"],
        source=r["source"],
        hashes=hashes,
        scores=scores,
    )


def run(tag, workers, report):
    rows = []
    for z in stream(
        spoken_test.one, [(r, tag, report, ROOT, measure) for r in matching.train_rows()], workers
    ):
        print(z["uid"], flush=True)
        rows.append(z)
    a = stats.describe(rows, PRIMARY, EXTRA)
    stats.export(NAME, rows, dict(version=tag, pcm={r["uid"]: r["hashes"] for r in rows}, **a))
    for k, v in a["means"].items():
        print(k, *[round(v[j], 3) for j in METRICS])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
