"""W22a. Compare vocal-register and loudness dynamics on the enrollment set."""

from __future__ import annotations
from dataclasses import replace
import argparse
from ..c0_dynamics.control import clean, stream
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from . import (
    body,
    corpus,
    covariation as cv,
    rhythm_test,
    stats,
    spoken,
    matching,
    coupling_fit,
    extended,
    delivery,
    budget_test,
)
from .freeze import lock

NAME = "covariation_test"
ROOT = corpus.CACHE / NAME
ARMS = dict(
    db=delivery.TRIALS["db"],
    glide=delivery.TRIALS["glide"],
    drive=delivery.TRIALS["drive"],
    pitch=replace(delivery.TRIALS["glide"], strength=0.0),
    linked=delivery.TRIALS["linked"],
    flat=replace(delivery.TRIALS["linked"], strength=0.0),
    still=replace(delivery.TRIALS["linked"], glide=0.0),
)
PRIMARY = tuple(
    (a, b, kind + "_" + str(w) + "_" + k)
    for a, b, metrics in [
        ("c0", "ref", ("f_level", "f_low")),
        ("w3", "ref", ("f_level", "f_low", "f_air")),
        ("linked", "ref", ("f_level", "f_low", "f_air", "sd_f", "sd_level")),
        ("linked", "flat", ("f_level",)),
        ("linked", "still", ("f_level",)),
    ]
    for kind in ("ac", "fixed")
    for w in (120, 550)
    for k in metrics
)
EXTRA = tuple(
    (a, b, kind + "_" + str(w) + "_" + k)
    for a, b in [
        ("c0", "ref"),
        ("w3", "ref"),
        ("w19", "ref"),
        ("linked", "ref"),
        ("linked", "flat"),
        ("linked", "still"),
        ("db", "w3"),
        ("pitch", "w3"),
        ("drive", "glide"),
    ]
    for kind in cv.CLOCKS
    for w in cv.WINDOWS
    for k in ("f_level", "f_low", "f_fund", "f_air", "sd_f", "sd_level", "cov_f_level", "cov_f_low")
    if (a, b, kind + "_" + str(w) + "_" + k) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": rhythm_test.verify()},
        ("covariation", "covariation_test"),
        record=record,
        observed=ROOT.exists(),
    )


def trials(r, u, w, t):
    f = spoken.acoustic_path.source(u, w, t)
    seed = r["seed"]
    for k in ("w3", "full"):
        c = spoken.control(u, f, spoken.TRIALS[k])
        yield k if k == "w3" else "w19", body.excitation(c, seed, "welt"), spoken.TRIALS[k].engine
    for k, opt in ARMS.items():
        yield k, delivery.signals(u, f, w, t, seed, opt), opt.engine


def measure(r, tag):
    if r not in matching.train_rows():
        raise ValueError("Enrollment only")
    target = extended.labels(r)
    x = corpus.reference(r)
    y = speech(target, r["seed"])
    obs = dict(
        ref=cv.describe(cv.feature(x, target, target, True)),
        c0=cv.describe(cv.feature(y, target, target)),
    )
    hashes = dict(c0=pcm_hash(y))
    u, w, t = coupling_fit.inputs(r)
    for k, src, engine in trials(r, u, w, t):
        y = budget_test.render(src, engine)
        hashes[k] = pcm_hash(y)
        obs[k] = cv.describe(cv.feature(y, u, src.control))
        if obs[k]["fixed_frames"] != obs["w3"]["fixed_frames"]:
            raise ValueError("Different controls at fixed sites")
    clean()
    return dict(
        uid=r["uid"],
        sp="welt",
        part=r["part"],
        version=tag,
        source=r["source"],
        scores=obs,
        hashes=hashes,
    )


def one(job):
    r, tag, report = job
    p = ROOT / (r["uid"] + ".json")
    if not report and not p.exists():
        save(p, measure(r, tag))
    z = read(p)
    if (r["uid"], r["part"], r["source"], tag) != tuple(
        z[k] for k in ("uid", "part", "source", "version")
    ):
        raise ValueError("Stale results")
    return z


def run(tag, workers, report):
    records = []
    for z in stream(one, [(r, tag, report) for r in matching.train_rows()], workers):
        print(z["uid"], flush=True)
        records.append(z)
    summary = stats.describe(records, PRIMARY, EXTRA)
    summary.update(version=tag, pcm={z["uid"]: z["hashes"] for z in records})
    stats.export(NAME, records, summary)
    for k, v in summary["means"].items():
        print(k, *[round(v[p + "_550_f_level"], 3) for p in cv.CLOCKS])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
