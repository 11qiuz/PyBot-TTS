"""W20b. Does fading out explain rime-final loss of pulse repetition? Training diagnosis only."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.public import pcm_hash
from . import (
    coherent as co,
    corpus,
    hum_test,
    coupling_fit,
    matching,
    extended,
    path_fit,
    body,
    realign,
    stats,
    source,
)
from .freeze import lock

NAME = "coherent_test"
ROOT = corpus.CACHE / NAME
COLUMNS = ("level", "core", "bass", "air", "repeat", "stable")
PRIMARY = tuple(
    (a, b, k)
    for a, b, features in (
        ("w3", "ref", ("end_repeat", "end_stable", "end_level", "inside_repeat")),
        ("pressure", "w3", ("end_abs_repeat", "end_abs_level")),
        (
            "both",
            "pressure",
            ("end_abs_repeat", "end_abs_stable", "all_abs_repeat", "end_abs_level"),
        ),
        ("both", "shift", ("end_abs_repeat", "all_abs_repeat")),
        ("both", "constant", ("end_abs_repeat", "all_abs_repeat")),
        (
            "both",
            "w8",
            ("end_abs_repeat", "near_abs_repeat", "inside_abs_repeat", "all_abs_repeat"),
        ),
        ("open", "w3", ("end_abs_repeat", "end_level")),
    )
    for k in features
)
STRONG = (
    ("w3", "ref", "firm_repeat"),
    ("pressure", "ref", "firm_repeat"),
    ("both", "pressure", "firm_abs_repeat"),
    ("both", "w8", "firm_abs_repeat"),
)


def verify(record=False):
    return lock(
        NAME,
        {"a": hum_test.verify()},
        ("coherent", "coherent_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(hum_test.FILE,),
    )


def score(target, obs, masks):
    out = {}
    for name, v in masks.items():
        if v.sum() < 1:
            raise ValueError("No observations: " + name)
        for j, k in enumerate(COLUMNS):
            x = obs[v, j]
            out[name + "_" + k] = float(np.mean(x))
            out[name + "_abs_" + k] = float(np.mean(abs(x - target[v, j])))
    return out


def measure(r, tag):
    if r not in matching.train_rows():
        raise ValueError("Not training")
    u, w, t = coupling_fit.inputs(r)
    y = extended.labels(r)
    p = path_fit.load(r).ref_at
    mask = co.membership(w, t, len(u.voiced))
    x = co.measurements(corpus.reference(r), y, True)
    target = realign.sample(x, p)
    d = co.diagnostic(u, w, t, body.excitation(u, r["seed"], "welt"), y, p)
    obs = {"ref": target}
    hashes = {}
    for k, s in d.items():
        a = source.render(s).normalized
        hashes[k] = pcm_hash(a)
        obs[k] = co.measurements(a, u)
    # Select the same high-energy sites independently of the candidate results.
    firm = mask["end"] & (target[:, 0] >= -20.0) & (obs["w3"][:, 0] >= -20.0)
    info = {}
    for name, v in mask.items():
        info[name] = dict(
            n=int(v.sum()),
            w3=float(u.voiced[v].mean()),
            ref=float(realign.sample(y.voiced.astype(float), p)[v].mean()),
        )
    clean()
    return dict(
        uid=r["uid"],
        part=r["part"],
        sp="welt",
        version=tag,
        source=r["source"],
        hashes=hashes,
        info=info,
        sites=int(firm.sum()),
        firm=(
            {k: score(target, a, {"firm": firm}) for k, a in obs.items()} if firm.sum() >= 4 else {}
        ),
        scores={k: score(target, a, mask) for k, a in obs.items()},
    )


def one(job):
    r, tag, report = job
    p = ROOT / (r["uid"] + ".json")
    if not p.exists() and not report:
        save(p, measure(r, tag))
    z = read(p)
    if (r["uid"], r["part"], r["source"], tag) != tuple(
        z[k] for k in ("uid", "part", "source", "version")
    ):
        raise ValueError("Stale diagnosis")
    return z


def run(tag, workers, report):
    rows = []
    for r in stream(one, [(r, tag, report) for r in matching.train_rows()], workers):
        rows.append(r)
        print(r["uid"], flush=True)
    for label, records, main in (
        (NAME, rows, PRIMARY),
        (NAME + "_firm", [dict(r, scores=r["firm"]) for r in rows if r["firm"]], STRONG),
    ):
        z = stats.describe(records, main)
        z.update(
            version=tag,
            sites={r["uid"]: r["sites"] for r in rows},
            detail={r["uid"]: r["info"] for r in records},
            pcm={r["uid"]: r["hashes"] for r in records},
        )
        stats.export(label, records, z)
        for a, b, k in main:
            d = z["contrasts"][a + "-" + b][k]
            print(label, a, b, k, *[round(d[j], 5) for j in ("mean", "lo", "hi", "negative")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
