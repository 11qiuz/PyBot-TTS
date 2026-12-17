"""W26. Exchange words within a carrier, separate position change from token change."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.public import pcm_hash
from . import register_map as rm, scripts, corpus, performance_test, performance_audio, stats, heard
from .freeze import lock

NAME = "order_test"
ROOT = corpus.CACHE / NAME
FOCUS = dict(
    uid="question", pair=-1, carrier=-1, swap=False, chunks=[[0, 7], [7, 10], [0, 3], [3, 7]]
)
LABELS = ("r52", "w1", "linked", "stage")
CONTROL = ("w1", "stage")


def verify(record=False):
    return lock(
        NAME,
        {"a": performance_test.verify()},
        ("scripts", "register_map", "order_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(scripts.INDEX, heard.INDEX),
    )


def panel(r):
    focal = r == FOCUS
    if focal:
        e, c, w, b = heard.question()
        s = e.seed
        digest = [
            a["input_sha256"]
            for q in [heard.heard(1)[0], read(performance_audio.INDEX)[-1]]
            for a in q["takes"]
        ]
    else:
        c, w, b = scripts.load(r)
        s = r["seed"]
    out = {}
    hashes = {}
    for label, src, t in rm.base(c, s, w, b):
        data = {}
        for code in rm.FLAGS if label in CONTROL or focal else (rm.ALL,):
            q = rm.intervene(src, code)
            y = rm.render(label, q)
            if y.shape != (q.control.n_samples,) or abs(y).max() >= 1:
                raise ValueError("Invalid synthesis")
            h = pcm_hash(y)
            if focal and code == rm.ALL and h != digest[LABELS.index(label)]:
                raise ValueError("Feedback track changed")
            hashes[label + code] = h
            a = rm.strength(y, q.control, t)
            data[code] = [rm.segment(a, j, k) for j, k in r["chunks"]]
        out[label] = data
    clean()
    return dict(values=out, pcm=hashes)


def one(job):
    r, tag, report = job
    path = ROOT / (r["uid"] + ".json")
    if not path.exists() and not report:
        save(path, dict(row=r, version=tag, **panel(r)))
    z = read(path)
    if z["row"] != r or z["version"] != tag:
        raise ValueError("Stale observation")
    return z


def split(x, y):
    """x=second B minus first A; y=second A minus first B."""
    return {
        "token": {k: (d - y[k]) / 2 for k, d in x.items()},
        "position": {k: (d + y[k]) / 2 for k, d in x.items()},
    }


def combine(entries):
    out = []
    for x, y in zip(entries[::2], entries[1::2], strict=True):
        a, b = x["row"], y["row"]
        if (a["pair"], a["carrier"], a["swap"], a["phrases"]) != (
            b["pair"],
            b["carrier"],
            not b["swap"],
            b["phrases"][::-1],
        ):
            raise ValueError("Missing opposite order")
        left = x["values"]
        right = y["values"]
        scores = {}
        for label in LABELS:
            d = {k: split(rm.gap(*v), rm.gap(*right[label][k])) for k, v in left[label].items()}
            for action in ("token", "position"):
                view = {k: v[action] for k, v in d.items()}
                parts = rm.allocation(view) if len(view) > 1 else {"observed": view[rm.ALL]}
                for mode, q in parts.items():
                    scores["_".join((label, action, mode))] = q
        out.append(dict(uid=a["uid"], part=str(a["pair"]), sp="welt", scores=scores))
    return out


def average(rows):
    return {
        k: {m: float(np.mean([r["scores"][k][m] for r in rows])) for m in vals}
        for k, vals in rows[0]["scores"].items()
    }


def run(tag, workers, report):
    entries = []
    for z in stream(one, [(r, tag, report) for r in [FOCUS, *scripts.cases()]], workers):
        entries.append(z)
        print(z["row"]["uid"], flush=True)
    question = entries.pop(0)
    rows = combine(entries)
    focal = {
        k: rm.allocation({code: rm.gap(vals[0], vals[1]) for code, vals in d.items()})
        for k, d in question["values"].items()
    }
    by_pair = [average([r for r in rows if r["part"] == str(i)]) for i in range(len(scripts.PAIRS))]
    summary = dict(
        version=tag,
        count=len(rows),
        means=average(rows),
        pairs=by_pair,
        question=question,
        contributions=focal,
        hashes={q["row"]["uid"]: q["pcm"] for q in entries},
    )
    stats.export(NAME, rows, summary)
    for label, d in focal.items():
        for k, v in d.items():
            print(
                label,
                k,
                *[round(v[n], 3) for n in ("dark", "r_dark", "r_low", "r_cut", "r_h12", "r_h1")],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
