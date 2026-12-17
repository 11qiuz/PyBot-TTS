"""W40b. Trace the heard tian across the actual pipeline and compare text minimal pairs."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.control import clean, stream
from ..c0_dynamics.public import pcm_hash
from . import corpus, stats, dental_words as dw, dental_fit, dental_cache as dc, stop_meter as sm
from .freeze import lock

NAME = "dental_test"
ROOT = corpus.CACHE / NAME
CASE = corpus.DOCS / "tian.json"
METHODS = ("r52", "w3", "plan")
TESTS = ("full", "timing", "level", "air", "delay", "power", "alt_full")
PRIMARY = tuple(
    (a, b, k)
    for a, b in (
        ("r52_t", "r52_d"),
        ("plan_t", "plan_d"),
        ("plan_gap", "r52_gap"),
        ("plan_gap", "w3_gap"),
    )
    for k in TESTS
)


def verify(record=False):
    return lock(
        NAME,
        {"a": dc.verify()},
        ("stop_meter", "dental_words", "dental_test"),
        record=record,
        observed=ROOT.exists() or CASE.exists(),
        extras=(
            dental_fit.MODEL,
            dental_fit.TABLE,
            dw.INDEX,
            corpus.DOCS / "feedback.md",
            *(dw.path(r) for r in dw.cases()),
        ),
    )


def pair(rows, tag, versions=sm.versions):
    out = {}
    pcm = {}
    detail = {}
    for r in rows:
        c, w, b = dw.load(r)
        j = r["index"]
        for k, y, t in versions(c, r["seed"], w, b):
            code = k + "_" + r["onset"]
            m = sm.marks(y, t[j - 1 : j + 1])
            out[code] = sm.flatten(m)
            detail[code] = m["standard"]["window"]
            pcm[code] = pcm_hash(y)
    for k in [a.removesuffix("_t") for a in out if a.endswith("_t")]:
        left = out[k + "_t"]
        right = out[k + "_d"]
        out[k + "_gap"] = {name: value - right[name] for name, value in left.items()}
    return dc.native(
        dict(
            version=tag,
            uid=rows[0]["uid"],
            part=str(rows[0]["pair"]),
            frame=rows[0]["frame"],
            sp="welt",
            scores=out,
            pcm=pcm,
            positions=detail,
        )
    )


def one(job):
    rows, tag, report = job
    p = ROOT / (rows[0]["uid"] + ".json")
    if not report and not p.exists():
        save(p, pair(rows, tag))
    d = read(p)
    if d["version"] != tag or d["uid"] != rows[0]["uid"]:
        raise ValueError("Stale utterance")
    clean()
    return d


def summary(rows, methods=METHODS):
    report = {}
    for k in methods:
        a = {
            x: np.array([[r["scores"][k + "_" + x][m] for m in TESTS] for r in rows])
            for x in ("t", "d", "gap")
        }
        report[k] = dict(
            balanced=float(((a["t"][:, 0] > 0).mean() + (a["d"][:, 0] <= 0).mean()) * 0.5),
            positive=int(sum(a["gap"][:, 0] > 0)),
            n=len(rows),
            mean={x: dict(zip(TESTS, val.mean(0).tolist(), strict=True)) for x, val in a.items()},
        )
    return report


def paired():
    rows = list(dw.cases())
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if a["seed"] != b["seed"] or (a["onset"], b["onset"]) != ("d", "t"):
            raise ValueError("Bad contrast")
        yield a, b


def average(rows):
    items = []
    for frame in range(len(dw.FORMS)):
        batch = [r for r in rows if r["frame"] == frame]
        if len(batch) != len(dw.WORDS):
            raise ValueError("Unbalanced frame")
        s = batch[0]["scores"]
        means = {
            k: {key: float(np.mean([r["scores"][k][key] for r in batch])) for key in value}
            for k, value in s.items()
        }
        items.append(dict(uid=str(frame), part="carrier", sp="welt", scores=means))
    return items


def run(tag, workers, report):
    if not report and not CASE.exists():
        save(CASE, dc.native(dict(version=tag, **sm.heard())))
    if read(CASE)["version"] != tag:
        raise ValueError("Stale tian report")
    jobs = [(pair, tag, report) for pair in paired()]
    rows = []
    for r in stream(one, jobs, workers):
        rows.append(r)
        print(r["uid"], flush=True)
    cases = average(rows)
    d = stats.describe(cases, PRIMARY)
    d.update(
        version=tag,
        summary=summary(rows),
        by_pair=[summary([r for r in rows if int(r["part"]) == k]) for k in range(len(dw.WORDS))],
        pcm={r["uid"]: r["pcm"] for r in rows},
    )
    stats.export(NAME, rows, d)
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
