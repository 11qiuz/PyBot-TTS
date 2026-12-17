"""W38b. Paired source and rendered effects of the aperture."""

from __future__ import annotations
import argparse
from functools import partial
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.control import clean, stream
from . import corpus, join_test, aperture as ap, stats
from .freeze import lock

NAME = "aperture_test"
ROOT = corpus.CACHE / NAME
PRIMARY = tuple(
    (a, "base", stage + "_cut_mean_" + key)
    for a in ("pin", "wide")
    for stage in ("reader", "plan")
    for key in (
        ("speed", "corner") if stage == "reader" else ("speed", "corner", "wave", "drop", "repeat")
    )
)


def verify(record=False):
    return lock(
        NAME,
        {"a": join_test.verify()},
        ("aperture", "aperture_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(corpus.DOCS / "join_test.json",),
    )


def one(k, tag, report):
    p = ROOT / f"{k}.json"
    groups = ap.points(k)
    if not min(map(len, groups)):
        raise ValueError("Empty group")
    if not report and not p.exists():
        save(p, dict(tag=tag, **ap.measured(k, groups)))
    d = read(p)
    if (
        d["tag"] != tag
        or d["uid"] != ap.j.matching.train_rows()[k]["uid"]
        or d["counts"] != [len(x) for x in groups]
    ):
        raise ValueError("Stale reader aperture")
    clean()
    return d


def run(tag, report=False, workers=1):
    rows = []
    total = len(ap.j.matching.train_rows())
    for z in stream(partial(one, tag=tag, report=report), range(total), workers):
        print(z["uid"], z["counts"], flush=True)
        rows.append(z)
    extra = [
        (a, "base", key)
        for key in rows[0]["scores"]["base"]
        for a in ("pin", "wide")
        if (a, "base", key) not in PRIMARY
    ]
    d = stats.describe(rows, PRIMARY, extra)
    d.update(
        version=tag,
        counts=[sum(x["counts"][i] for x in rows) for i in range(2)],
        pcm={x["uid"]: x["pcm"] for x in rows},
    )
    stats.export(NAME, rows, d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.task == "report", a.workers)
