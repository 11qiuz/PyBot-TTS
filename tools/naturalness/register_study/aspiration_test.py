"""W40c. Change only the unvoiced onset. Measure loudness and timing on two timebases."""

from __future__ import annotations
import argparse
from dataclasses import asdict
import numpy as np
from ..c0_dynamics.control import clean, HOP, stream
from ..c0_dynamics.corpus import save, read
from ..c0_dynamics.public import pcm_hash, FIELDS
from . import (
    corpus,
    stats,
    dental_words as dw,
    dental_test as before,
    stop_meter as sm,
    dental_cache as dc,
    aspirate as asp,
    extended,
    pulse_text,
)
from .freeze import lock

NAME = "aspiration_test"
ROOT = corpus.CACHE / NAME
INDEX = corpus.DOCS / (NAME + ".json")
CASES = corpus.DOCS / "stops.json"
MAIN = tuple(
    (a, b, m)
    for a, b in (
        ("time", "base"),
        ("time", "wait"),
        ("press", "base"),
        ("full", "base"),
        ("full", "time"),
        ("short", "base"),
    )
    for m in ("delay", "alt_delay", "air", "peak", "power", "depth")
)


def verify(record=False):
    return lock(
        NAME,
        {"a": before.verify()},
        ("aspirate", "aspiration_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(before.CASE, corpus.DOCS / "dental_test.json"),
    )


def jobs(part):
    if part == "pairs":
        return [(r, r["index"]) for r in dw.cases() if r["onset"] == "t"]
    data = []
    for r in corpus.rows(part, "welt"):
        w, _ = extended.plan(r)
        data.extend((r, j) for j, x in enumerate(w) if j and x["onset"] == "t")
    return data


def commands(r, j):
    if "frame" in r:
        c, w, b = dw.load(r)
    else:
        c, w, b = corpus.load(r, True), *extended.plan(r)
    a, q = pulse_text.build(c, r["seed"], w, b)
    return w, q.src, a.t, asp.locate(q.src, w, a.t, j)


def render(src, t, g, k):
    p = asp.proposal(g, k)
    out, spans = asp.apply(src, t, g, p)
    delta = (out.control.n_samples - src.control.n_samples) // HOP
    if g:
        low, high = g.first, g.last
        for a, b in [(getattr(src.control, x), getattr(out.control, x)) for x in FIELDS] + [
            (src.magnitude_h, out.magnitude_h),
            (src.magnitude_n, out.magnitude_n),
        ]:
            if not np.array_equal(a[:low], b[:low]) or not np.array_equal(
                a[high:], b[high + delta :]
            ):
                raise ValueError("A command outside the onset changed")
        if not np.array_equal(src.magnitude_h[low:high], np.zeros_like(src.magnitude_h[low:high])):
            raise ValueError("Overwriting periodic source")
        if not np.array_equal(
            np.diff(t[g.letter :, 1:], axis=1), np.diff(spans[g.letter :, 1:], axis=1)
        ):
            raise ValueError("Vowel duration changed")
    return asp.budget_test.render(out, "bands"), spans, int(delta)


def case(r, j, tag):
    w, src, t, g = commands(r, j)
    scores = {}
    hashes = {}
    local = {}
    for k in asp.TRIALS:
        y, v, n = render(src, t, g, k)
        record = sm.marks(y, v[j - 1 : j + 1])
        scores[k] = {**sm.flatten(record), "extra": n * 5}
        hashes[k] = pcm_hash(y)
        local[k] = record["standard"]["window"]
    if len({scores[k]["extra"] for k in ("full", "power", "time", "wait", "backward")}) != 1:
        raise ValueError("Unmatched time allocation")
    return dc.native(
        dict(
            uid=r["uid"],
            version=tag,
            index=j,
            sp="welt",
            part=str(r.get("pair", r.get("part"))),
            pinyin=w[j]["pinyin"],
            frame=int(r.get("frame", -1)),
            note=asdict(g) if g else None,
            spans=t[j - 1 : j + 2].tolist(),
            scores=scores,
            pcm=hashes,
            positions=local,
        )
    )


def one(job):
    r, j, tag, report = job
    path = ROOT / f"{r['uid']}_{j}.json"
    if not report and not path.exists():
        save(path, case(r, j, tag))
    item = read(path)
    if item["version"] != tag or item["uid"] != r["uid"] or item["index"] != j:
        raise ValueError("Different case")
    clean()
    return item


def run(tag, workers, report):
    pool = [(*job, tag, report) for job in jobs("pairs") + jobs("probe")]
    rows = []
    reports = []
    old = read(corpus.DOCS / "dental_test.json")
    probes = read(corpus.DOCS / "articulation_test.json")
    for item in stream(one, pool, workers):
        if item["frame"] == -1:
            reports.append(item)
            expected = probes["pcm"][item["uid"]]["plan"]
        else:
            expected = old["pcm"][item["uid"][:-1] + "0"]["plan_t"]
            rows.append(item)
        if item["pcm"]["base"] != expected:
            raise ValueError("Wrong start")
        print(item["uid"], item["index"], item["pinyin"], flush=True)
    if not report and not CASES.exists():
        save(CASES, reports)
    if read(CASES) != reports:
        raise ValueError("Case values changed")
    out = stats.describe(before.average(rows), MAIN)
    out.update(
        version=tag,
        n=len(rows),
        used=sum(bool(z["note"]) for z in rows),
        pcm={r["uid"]: r["pcm"] for r in rows},
    )
    stats.export(NAME, rows, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
