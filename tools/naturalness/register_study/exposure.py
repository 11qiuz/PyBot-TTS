"""Open, state-dependent evidence for duration and spectral imbalances."""

from __future__ import annotations
import argparse
import json
from ..c0_dynamics.corpus import read, save, digest, fingerprint
from ..c0_dynamics.control import clean, analyse, stream
from ..c0_dynamics.render import speech
from . import corpus, states, cadence, stats, register, calibrate, allocation


def inputs():
    names = (
        "corpus",
        "exposure",
        "states",
        "cadence",
        "register",
        "allocation",
        "readout",
        "meter",
        "channels",
        "source",
        "stats",
    )
    files = (
        [corpus.HERE / (k + ".py") for k in names]
        + [cadence.path(s) for s in cadence.VOICES]
        + [calibrate.path(s) for s in calibrate.SPEAKERS]
    )
    return digest(json.dumps([fingerprint(p) for p in files]))


def one(job):
    r, tag, extra = job
    if r["part"] == "eval":
        raise ValueError("Unreleased material")
    sp = r["sp"]
    file = (
        corpus.CACHE
        / "exposure"
        / tag
        / (r["uid"] + ("_fit" if extra is None else "_all") + ".json")
    )
    if file.exists():
        rec = read(file)
        if rec["source"] != r["source"] or rec["version"] != tag or rec["bonus"] != extra:
            raise ValueError("Stale exposure")
        return rec
    c = corpus.load(r, True)
    seed = r["seed"]
    y = speech(c, seed)
    ref = corpus.reference(r)
    obs = dict(ref=states.summarize(ref), base=states.summarize(y))
    if extra is not None:
        pace = cadence.load(sp)
        u = cadence.transform(c, pace)
        v = allocation.warp(c, pace, extra)
        obs["c0"] = states.summarize(speech(analyse(ref), seed))
        obs["timed"] = states.summarize(speech(u, seed))
        obs["protected"] = states.summarize(speech(v, seed))
        if sp in calibrate.SPEAKERS:
            p = calibrate.load(sp)
            obs["w1"] = states.summarize(register.infer(c, seed, p))
            obs["w2"] = states.summarize(register.infer(u, seed, p))
            obs["local"] = states.summarize(register.infer(v, seed, p))
    rec = dict(
        uid=r["uid"],
        part=r["part"],
        sp=sp,
        source=r["source"],
        version=tag,
        bonus=extra,
        scores={k: states.compare(obs["ref"], d) for k, d in obs.items()},
    )
    clean()
    save(file, rec)
    return rec


def bonus(data, sp):
    return allocation.learn(
        [r["scores"] for r in data if r["sp"] == sp and r["part"] == "enroll"], cadence.load(sp)
    )


def run(workers):
    tag = inputs()
    rows = [r for r in corpus.rows() if r["part"] != "eval" and r["sp"] in cadence.VOICES]
    init = list(stream(one, [(r, tag, None) for r in rows if r["part"] == "enroll"], workers))
    adjust = {s: bonus(init, s) for s in cadence.VOICES}
    print(adjust, flush=True)
    out = {}
    data = []
    for r in stream(one, [(r, tag, adjust[r["sp"]]) for r in rows], workers):
        print(r["uid"], flush=True)
        data.append(r)
    for s in cadence.VOICES:
        group = [r for r in data if r["sp"] == s]
        out[s] = {}
        for part in ("enroll", "probe"):
            sub = [r for r in group if r["part"] == part]
            summary = stats.describe(sub, ())
            out[s][part] = summary
        stats.export(
            "exposure_" + s, group, dict(speaker=s, bonus=adjust[s], version=tag, summary=out[s])
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    run(p.parse_args().workers)
